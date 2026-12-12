#!/usr/bin/env python3
"""3-DOF Holonomic Mecanum Trajectory Follower with Odometry Memory & Inflated A* Avoidance."""

import heapq
import math
import time

from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry, Path
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
import tf2_ros


def clamp(val: float, low: float, high: float) -> float:
    """Clamp value into [low, high]."""
    return max(low, min(high, val))


def slew_limit(
    target: float, prev: float, max_acc: float, max_dec: float, dt: float
) -> float:
    """Limit velocity step with exact zero-crossing split (decel to 0, then accel from 0)."""
    if dt <= 0.0:
        return prev
    if prev != 0.0 and (target * prev) < 0.0:
        t_zero = abs(prev) / max(1e-4, max_dec)
        if t_zero >= dt:
            return prev + (-max_dec * dt if prev > 0.0 else max_dec * dt)
        step_acc = max_acc * (dt - t_zero)
        return clamp(target, -step_acc, step_acc)
    rate = max_acc if abs(target) > abs(prev) else max_dec
    max_step = max(0.0, rate * dt)
    return prev + clamp(target - prev, -max_step, max_step)


def slew_limit_breakaway(
    target: float,
    prev: float,
    max_acc: float,
    max_dec: float,
    dt: float,
    v_break: float,
) -> float:
    """Jump past static-friction deadband on initial start while keeping smooth deceleration."""
    if dt <= 0.0:
        return prev
    if abs(target) < 0.65 * v_break:
        return slew_limit(target, prev, max_acc, max_dec, dt)
    if prev != 0.0 and (target * prev) < 0.0:
        dec_out = slew_limit(0.0, prev, max_acc, max_dec, dt)
        if abs(dec_out) > 1e-5:
            return dec_out
        return math.copysign(min(abs(target), v_break), target)
    if abs(prev) < v_break and abs(target) > abs(prev):
        return math.copysign(min(abs(target), v_break), target)
    return slew_limit(target, prev, max_acc, max_dec, dt)


def extract_scan_obstacles_and_bumpers(
    ranges,
    angle_min: float,
    angle_increment: float,
    stop_dist_m: float = 0.30,
    half_width_m: float = 0.21,
    laser_x_offset_m: float = -0.01,
    laser_yaw_rad: float = math.pi,
    min_points: int = 1,
) -> tuple[list[tuple[float, float]], bool, bool, bool, bool]:
    """Transform 360-deg LaserScan into base_link points and evaluate directional bumpers."""
    pts: list[tuple[float, float]] = []
    f_cnt = r_cnt = l_cnt = ri_cnt = 0
    angle = float(angle_min)
    inc = float(angle_increment)
    req = max(1, int(min_points))

    for r in ranges:
        if 0.14 < r < 3.60 and math.isfinite(r):
            a_base = angle + laser_yaw_rad
            xb = laser_x_offset_m + r * math.cos(a_base)
            yb = r * math.sin(a_base)
            # Loại bỏ phản xạ tự thân trên khung xe & cột/cáp Camera sau đuôi [-0.195..0.195]
            if -0.195 <= xb <= 0.195 and abs(yb) <= 0.190:
                angle += inc
                continue
            pts.append((xb, yb))
            if 0.14 < xb < stop_dist_m and abs(yb) < half_width_m:
                f_cnt += 1
            elif -stop_dist_m < xb < -0.14 and abs(yb) < half_width_m:
                r_cnt += 1
            if 0.14 < yb < stop_dist_m and abs(xb) < half_width_m:
                l_cnt += 1
            elif -stop_dist_m < yb < -0.14 and abs(xb) < half_width_m:
                ri_cnt += 1
        angle += inc

    return pts, (f_cnt >= req), (r_cnt >= req), (l_cnt >= req), (ri_cnt >= req)


def apply_emergency_bumpers(
    raw_vx: float,
    raw_vy: float,
    gy: float,
    block_front: bool,
    block_rear: bool,
    block_left: bool,
    block_right: bool,
) -> tuple[float, float, bool]:
    """Enforce symmetric directional safety stops and lateral escape when blocked ahead."""
    emerg_decel = False
    if raw_vx > 0.0 and block_front:
        raw_vx = 0.0
        emerg_decel = True
        if abs(raw_vy) < 0.09 and not (block_left and block_right):
            if block_right and not block_left:
                raw_vy = 0.13
            elif block_left and not block_right:
                raw_vy = -0.13
            else:
                raw_vy = 0.13 if gy >= 0.0 else -0.13
    elif raw_vx < 0.0 and block_rear:
        raw_vx = 0.0
        emerg_decel = True

    if raw_vy > 0.0 and block_left:
        raw_vy = 0.0
        emerg_decel = True
    elif raw_vy < 0.0 and block_right:
        raw_vy = 0.0
        emerg_decel = True

    return raw_vx, raw_vy, emerg_decel


def scale_holonomic_wheel_cap(
    vx: float, vy: float, wz: float, max_wheel_v: float, lx_ly: float = 0.275
) -> tuple[float, float, float]:
    """Scale (vx, vy, wz) proportionally so no individual Mecanum wheel exceeds max_wheel_v."""
    peak_wheel = abs(vx) + abs(vy) + lx_ly * abs(wz)
    if peak_wheel > max_wheel_v and peak_wheel > 1e-6:
        scale = max_wheel_v / peak_wheel
        return vx * scale, vy * scale, wz * scale
    return vx, vy, wz


def filter_target_box_obstacles(
    obs_xy: list[tuple[float, float]],
    target_xy: tuple[float, float],
    clear_r: float = 0.13,
) -> list[tuple[float, float]]:
    """Exclude hits on the target box itself (4..16cm) while keeping obstacles in front of it."""
    if not obs_xy:
        return []
    tx, ty = float(target_xy[0]), float(target_xy[1])
    box_d = math.hypot(tx, ty)
    min_front_r2 = max(0.0, box_d - 0.11) ** 2
    r2 = clear_r * clear_r
    out: list[tuple[float, float]] = []
    for ox, oy in obs_xy:
        if (ox * ox + oy * oy) < min_front_r2 or ((ox - tx) ** 2 + (oy - ty) ** 2) > r2:
            out.append((ox, oy))
    return out


def wrap_angle(angle: float) -> float:
    """Normalize angle in radians into [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Extract planar yaw (radians) from quaternion."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


class RollingGridAStarPlanner:
    """Fast local rolling-grid inflated A* planner in robot base_link frame."""

    def __init__(
        self,
        res_m: float = 0.05,
        x_min_m: float = -1.60,
        x_max_m: float = 3.60,
        y_half_m: float = 2.60,
        hard_radius_m: float = 0.23,
        soft_radius_m: float = 0.46,
    ) -> None:
        """Precompute disk inflation kernels for sub-millisecond grid updates."""
        self.res = float(res_m)
        self.x_min = float(x_min_m)
        self.x_max = float(x_max_m)
        self.y_min = -float(y_half_m)
        self.y_max = float(y_half_m)

        self.nx = int(round((self.x_max - self.x_min) / self.res))
        self.ny = int(round((self.y_max - self.y_min) / self.res))
        self.ix0, self.iy0 = self.world_to_grid(0.0, 0.0)

        self.hard_r = float(hard_radius_m)
        self.soft_r = float(soft_radius_m)

        hard_cells = int(math.ceil(self.hard_r / self.res))
        soft_cells = int(math.ceil(self.soft_r / self.res))

        self.hard_offsets: list[tuple[int, int]] = []
        self.soft_offsets: list[tuple[int, int, float]] = []
        for dx in range(-soft_cells, soft_cells + 1):
            for dy in range(-soft_cells, soft_cells + 1):
                dist = math.hypot(dx * self.res, dy * self.res)
                if dist <= self.hard_r + 1e-6 and abs(dx) <= hard_cells and abs(dy) <= hard_cells:
                    self.hard_offsets.append((dx, dy))
                elif dist <= self.soft_r + 1e-6:
                    ratio = (self.soft_r - dist) / max(1e-3, self.soft_r - self.hard_r)
                    self.soft_offsets.append((dx, dy, 3.6 * ratio * ratio))

        self.blocked = np.zeros((self.nx, self.ny), dtype=bool)
        self.penalty = np.zeros((self.nx, self.ny), dtype=np.float32)

    def in_bounds(self, ix: int, iy: int) -> bool:
        """Return True if grid cell lies inside rolling window."""
        return 0 <= ix < self.nx and 0 <= iy < self.ny

    def world_to_grid(self, x_m: float, y_m: float) -> tuple[int, int]:
        """Convert base_link meters (x, y) into clamped grid indices (ix, iy)."""
        ix = int(round((x_m - self.x_min) / self.res))
        iy = int(round((y_m - self.y_min) / self.res))
        return (
            max(0, min(self.nx - 1, ix)),
            max(0, min(self.ny - 1, iy)),
        )

    def grid_to_world(self, ix: int, iy: int) -> tuple[float, float]:
        """Convert grid indices (ix, iy) back into base_link meters (x, y)."""
        return (
            self.x_min + ix * self.res,
            self.y_min + iy * self.res,
        )

    def update_from_points(
        self,
        obs_xy: list[tuple[float, float]],
        target_xy: tuple[float, float],
        clear_target_r: float = 0.19,
    ) -> None:
        """Populate hard obstacle mask and smooth repulsive skirt from LiDAR points."""
        self.blocked.fill(False)
        self.penalty.fill(0.0)
        if not obs_xy:
            return

        tx, ty = target_xy
        box_d = math.hypot(tx, ty)
        min_front_r2 = max(0.0, box_d - 0.08) ** 2
        clear_r2 = clear_target_r * clear_target_r
        raw_idx: list[tuple[int, int]] = []
        for ox, oy in obs_xy:
            if (
                (ox * ox + oy * oy) >= min_front_r2
                and ((ox - tx) * (ox - tx) + (oy - ty) * (oy - ty)) <= clear_r2
            ):
                continue
            if self.x_min <= ox <= self.x_max and self.y_min <= oy <= self.y_max:
                ix = int(round((ox - self.x_min) / self.res))
                iy = int(round((oy - self.y_min) / self.res))
                if 0 <= ix < self.nx and 0 <= iy < self.ny:
                    raw_idx.append((ix, iy))

        if not raw_idx:
            return

        pts = np.unique(np.array(raw_idx, dtype=np.int32), axis=0)
        px = pts[:, 0]
        py = pts[:, 1]

        for dx, dy in self.hard_offsets:
            gx = px + dx
            gy = py + dy
            valid = (gx >= 0) & (gx < self.nx) & (gy >= 0) & (gy < self.ny)
            self.blocked[gx[valid], gy[valid]] = True

        for dx, dy, pen in self.soft_offsets:
            gx = px + dx
            gy = py + dy
            valid = (gx >= 0) & (gx < self.nx) & (gy >= 0) & (gy < self.ny)
            cur = self.penalty[gx[valid], gy[valid]]
            self.penalty[gx[valid], gy[valid]] = np.maximum(cur, pen)

        for sx in range(-1, 2):
            for sy in range(-1, 2):
                cx, cy = self.ix0 + sx, self.iy0 + sy
                if self.in_bounds(cx, cy):
                    self.blocked[cx, cy] = False

    def line_free(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        check_soft: bool = False,
    ) -> bool:
        """Check whether straight segment (x0, y0) -> (x1, y1) is collision-free."""
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(2, int(math.ceil(dist / (0.5 * self.res))))
        for i in range(1, steps + 1):
            t = i / steps
            px = x0 + t * (x1 - x0)
            py = y0 + t * (y1 - y0)
            if not (self.x_min <= px <= self.x_max and self.y_min <= py <= self.y_max):
                continue
            ix, iy = self.world_to_grid(px, py)
            if self.blocked[ix, iy]:
                return False
            if check_soft and self.penalty[ix, iy] > 0.65:
                return False
        return True

    def raw_sightline_clear(
        self,
        sx: float,
        sy: float,
        gx: float,
        gy: float,
        obs_xy: list[tuple[float, float]],
        clearance_m: float = 0.16,
    ) -> bool:
        """Verify camera line-of-sight from standoff (sx, sy) to target box (gx, gy)."""
        seg_dx = gx - sx
        seg_dy = gy - sy
        seg_len2 = seg_dx * seg_dx + seg_dy * seg_dy
        if seg_len2 < 1e-4:
            return True
        c2 = clearance_m * clearance_m
        for ox, oy in obs_xy:
            t = ((ox - sx) * seg_dx + (oy - sy) * seg_dy) / seg_len2
            if 0.08 < t < 0.88:
                proj_x = sx + t * seg_dx
                proj_y = sy + t * seg_dy
                if (ox - proj_x) ** 2 + (oy - proj_y) ** 2 < c2:
                    return False
        return True

    def select_standoff_goal(
        self,
        gx: float,
        gy: float,
        standoff_m: float,
        obs_xy: list[tuple[float, float]],
        prefer_side: int = 0,
    ) -> tuple[float, float]:
        """Choose best collision-free standoff point around (gx, gy) with clear view of box."""
        base_ang = math.atan2(-gy, -gx)
        best_pt: tuple[float, float] | None = None
        best_cost = 1e9

        angle_steps = [0]
        for k in range(1, 9):
            angle_steps.append(k)
            angle_steps.append(-k)

        g_norm = max(1e-3, math.hypot(gx, gy))
        ux_g, uy_g = gx / g_norm, gy / g_norm

        for r_scale in (1.0, 0.88, 1.15):
            rad = max(0.18, standoff_m * r_scale)
            for step in angle_steps:
                ang = base_ang + step * (math.pi / 8.0)
                cx = clamp(gx + rad * math.cos(ang), self.x_min + 0.15, self.x_max - 0.15)
                cy = clamp(gy + rad * math.sin(ang), self.y_min + 0.15, self.y_max - 0.15)
                ix, iy = self.world_to_grid(cx, cy)
                if self.blocked[ix, iy]:
                    continue
                has_los = self.raw_sightline_clear(cx, cy, gx, gy, obs_xy)
                los_pen = 0.0 if has_los else 8.5
                s_perp = ux_g * cy - uy_g * cx
                side_pen = (
                    1.35 if (prefer_side != 0 and prefer_side * s_perp < -0.04) else 0.0
                )
                ang_pen = 0.16 * abs(step)
                dist_cost = math.hypot(cx, cy)
                soft_pen = 0.45 * float(self.penalty[ix, iy])
                score = dist_cost + ang_pen + soft_pen + los_pen + side_pen
                if score < best_cost:
                    best_cost = score
                    best_pt = (cx, cy)
            if best_pt is not None and best_cost < 3.8:
                break

        if best_pt is not None:
            return best_pt

        dist = max(1e-3, math.hypot(gx, gy))
        des = max(0.0, dist - standoff_m)
        ux, uy = gx / dist, gy / dist
        return (
            clamp(ux * des, self.x_min + 0.15, self.x_max - 0.15),
            clamp(uy * des, self.y_min + 0.15, self.y_max - 0.15),
        )

    def plan(
        self,
        goal_x: float,
        goal_y: float,
        prefer_side: int = 0,
        ref_xy: tuple[float, float] | None = None,
    ) -> list[tuple[float, float]]:
        """Run 8-connected A* with rotation-invariant side hysteresis and string-pulling."""
        rx_ref, ry_ref = ref_xy if ref_xy is not None else (goal_x, goal_y)
        r_norm = max(1e-3, math.hypot(rx_ref, ry_ref))
        ux_r, uy_r = rx_ref / r_norm, ry_ref / r_norm
        g_ix, g_iy = self.world_to_grid(goal_x, goal_y)
        if (g_ix, g_iy) == (self.ix0, self.iy0):
            return [(0.0, 0.0), (goal_x, goal_y)]

        if self.blocked[g_ix, g_iy]:
            found = None
            for rad in range(1, 14):
                for dx in range(-rad, rad + 1):
                    for dy in range(-rad, rad + 1):
                        nx_i, ny_i = g_ix + dx, g_iy + dy
                        if self.in_bounds(nx_i, ny_i) and not self.blocked[nx_i, ny_i]:
                            found = (nx_i, ny_i)
                            break
                    if found is not None:
                        break
                if found is not None:
                    break
            if found is None:
                return [(0.0, 0.0)]
            g_ix, g_iy = found

        neighbors = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
        )

        g_cost = np.full((self.nx, self.ny), np.inf, dtype=np.float32)
        parent_x = np.full((self.nx, self.ny), -1, dtype=np.int16)
        parent_y = np.full((self.nx, self.ny), -1, dtype=np.int16)
        closed = np.zeros((self.nx, self.ny), dtype=bool)

        g_cost[self.ix0, self.iy0] = 0.0
        h0 = math.hypot(g_ix - self.ix0, g_iy - self.iy0)
        pq: list[tuple[float, int, int]] = [(h0, self.ix0, self.iy0)]

        best_ix, best_iy = self.ix0, self.iy0
        best_h = h0

        while pq:
            _f, cx, cy = heapq.heappop(pq)
            if closed[cx, cy]:
                continue
            closed[cx, cy] = True

            cur_h = math.hypot(g_ix - cx, g_iy - cy)
            if cur_h < best_h:
                best_h = cur_h
                best_ix, best_iy = cx, cy

            if cx == g_ix and cy == g_iy:
                best_ix, best_iy = cx, cy
                break

            base_g = float(g_cost[cx, cy])
            for dx, dy, step_len in neighbors:
                nx_i, ny_i = cx + dx, cy + dy
                if not (0 <= nx_i < self.nx and 0 <= ny_i < self.ny):
                    continue
                if closed[nx_i, ny_i] or self.blocked[nx_i, ny_i]:
                    continue
                if dx != 0 and dy != 0:
                    if self.blocked[cx + dx, cy] or self.blocked[cx, cy + dy]:
                        continue
                side_bias = 0.0
                if prefer_side != 0:
                    wx_c = self.x_min + nx_i * self.res
                    wy_c = self.y_min + ny_i * self.res
                    s_perp = ux_r * wy_c - uy_r * wx_c
                    if prefer_side * s_perp < -0.04:
                        side_bias = 0.85
                cand_g = base_g + step_len * (
                    1.0 + float(self.penalty[nx_i, ny_i]) + side_bias
                )
                if cand_g < float(g_cost[nx_i, ny_i]):
                    g_cost[nx_i, ny_i] = cand_g
                    parent_x[nx_i, ny_i] = cx
                    parent_y[nx_i, ny_i] = cy
                    h_val = math.hypot(g_ix - nx_i, g_iy - ny_i)
                    heapq.heappush(pq, (cand_g + h_val, nx_i, ny_i))

        cells: list[tuple[int, int]] = []
        tx_i, ty_i = best_ix, best_iy
        while tx_i >= 0 and ty_i >= 0:
            cells.append((tx_i, ty_i))
            if tx_i == self.ix0 and ty_i == self.iy0:
                break
            px_i = int(parent_x[tx_i, ty_i])
            py_i = int(parent_y[tx_i, ty_i])
            tx_i, ty_i = px_i, py_i
        cells.reverse()

        raw_pts = [self.grid_to_world(ix, iy) for ix, iy in cells]
        if not raw_pts:
            return [(0.0, 0.0)]
        raw_pts[0] = (0.0, 0.0)
        if best_ix == g_ix and best_iy == g_iy:
            raw_pts[-1] = (goal_x, goal_y)

        if len(raw_pts) <= 2:
            return raw_pts
        smooth: list[tuple[float, float]] = [raw_pts[0]]
        anchor = 0
        while anchor < len(raw_pts) - 1:
            furthest = anchor + 1
            for cand in range(len(raw_pts) - 1, anchor + 1, -1):
                if self.line_free(
                    raw_pts[anchor][0],
                    raw_pts[anchor][1],
                    raw_pts[cand][0],
                    raw_pts[cand][1],
                    check_soft=True,
                ):
                    furthest = cand
                    break
            smooth.append(raw_pts[furthest])
            anchor = furthest
        return smooth

    @staticmethod
    def lookahead_point(
        path: list[tuple[float, float]], lookahead_m: float
    ) -> tuple[float, float]:
        """Extract Pure-Pursuit target point at arc-length lookahead_m along polyline."""
        if not path:
            return (0.0, 0.0)
        if len(path) == 1:
            return path[0]
        acc = 0.0
        for i in range(len(path) - 1):
            x0, y0 = path[i]
            x1, y1 = path[i + 1]
            seg = math.hypot(x1 - x0, y1 - y0)
            if acc + seg >= lookahead_m and seg > 1e-5:
                ratio = (lookahead_m - acc) / seg
                return (x0 + ratio * (x1 - x0), y0 + ratio * (y1 - y0))
            acc += seg
        return path[-1]


class HolonomicDWBController:
    """Vectorized 3-DOF Holonomic Dynamic Window Approach (DWB) local planner for Mecanum."""

    def __init__(
        self,
        sim_time: float = 1.40,
        sim_steps: int = 14,
        window_dt: float = 0.25,
        vx_samples: int = 9,
        vy_samples: int = 7,
        wz_samples: int = 9,
        acc_lim_x: float = 0.85,
        acc_lim_y: float = 0.70,
        acc_lim_theta: float = 1.40,
        d_safe: float = 0.035,
        d_inflate: float = 0.25,
        w_goal: float = 24.0,
        w_path: float = 22.0,
        w_obs: float = 18.0,
        w_gaze: float = 14.5,
        w_twirl: float = 0.25,
        w_smooth: float = 1.4,
        x_rear: float = -0.195,
        x_front: float = 0.195,
        y_right: float = -0.195,
        y_left: float = 0.195,
    ) -> None:
        """Configure DWB rollout horizon, velocity sampling, armless footprint, and critics."""
        self.sim_time = max(0.4, float(sim_time))
        self.sim_steps = max(4, int(sim_steps))
        self.dt_sim = self.sim_time / float(self.sim_steps)
        self.window_dt = max(0.05, float(window_dt))
        self.vx_samples = max(3, int(vx_samples))
        self.vy_samples = max(3, int(vy_samples))
        self.wz_samples = max(3, int(wz_samples))
        self.acc_lim_x = max(0.1, float(acc_lim_x))
        self.acc_lim_y = max(0.1, float(acc_lim_y))
        self.acc_lim_theta = max(0.1, float(acc_lim_theta))
        self.d_safe = float(d_safe)
        self.d_inflate = max(self.d_safe + 0.05, float(d_inflate))
        self.w_goal = float(w_goal)
        self.w_path = float(w_path)
        self.w_obs = float(w_obs)
        self.w_gaze = float(w_gaze)
        self.w_twirl = float(w_twirl)
        self.w_smooth = float(w_smooth)
        self.x_rear = float(x_rear)
        self.x_front = float(x_front)
        self.y_right = float(y_right)
        self.y_left = float(y_left)

        self._t_mid = (np.arange(self.sim_steps, dtype=np.float64) + 0.5) * self.dt_sim
        self._t_end = (np.arange(self.sim_steps, dtype=np.float64) + 1.0) * self.dt_sim
        stride = max(1, self.sim_steps // 7)
        obs_idx = list(range(stride - 1, self.sim_steps, stride))
        if (self.sim_steps - 1) not in obs_idx:
            obs_idx.append(self.sim_steps - 1)
        self._obs_idx = np.array(obs_idx, dtype=np.int32)
        p_idx = sorted({
            max(0, self.sim_steps // 3),
            max(0, (2 * self.sim_steps) // 3),
            self.sim_steps - 1,
        })
        self._path_idx = np.array(p_idx, dtype=np.int32)

    @staticmethod
    def _sample_axis(
        v_cur: float, v_min: float, v_max: float, dv: float, n_samples: int
    ) -> np.ndarray:
        """Build 1D Dynamic Window samples guaranteeing 0.0 when inside [lo, hi]."""
        lo = max(v_min, v_cur - dv)
        hi = min(v_max, v_cur + dv)
        if hi < lo:
            lo = hi = clamp(v_cur, v_min, v_max)
        grid = np.linspace(lo, hi, n_samples, dtype=np.float64)
        if lo <= 0.0 <= hi and float(np.min(np.abs(grid))) > 1e-4:
            nearest = int(np.argmin(np.abs(grid)))
            grid[nearest] = 0.0
        return grid

    @staticmethod
    def _densify_path(
        path: list[tuple[float, float]], step_m: float = 0.07
    ) -> np.ndarray:
        """Densify A* polyline for accurate DWB PathDistCritic evaluation."""
        if not path:
            return np.zeros((1, 2), dtype=np.float64)
        pts: list[tuple[float, float]] = [path[0]]
        for i in range(len(path) - 1):
            x0, y0 = path[i]
            x1, y1 = path[i + 1]
            seg = math.hypot(x1 - x0, y1 - y0)
            n_sub = max(1, int(math.ceil(seg / max(0.02, step_m))))
            for k in range(1, n_sub + 1):
                frac = k / float(n_sub)
                pts.append((x0 + frac * (x1 - x0), y0 + frac * (y1 - y0)))
        return np.array(pts, dtype=np.float64)

    @staticmethod
    def _compact_obstacles(
        obs_xy: list[tuple[float, float]], max_r: float = 1.25, voxel_m: float = 0.04
    ) -> np.ndarray:
        """Filter near LiDAR obstacles and voxel-deduplicate for fast vectorized SDF."""
        if not obs_xy:
            return np.empty((0, 2), dtype=np.float64)
        r2_max = max_r * max_r
        seen: dict[tuple[int, int], tuple[float, float]] = {}
        inv = 1.0 / voxel_m
        for ox, oy in obs_xy:
            if (ox * ox + oy * oy) <= r2_max:
                key = (int(round(ox * inv)), int(round(oy * inv)))
                if key not in seen:
                    seen[key] = (ox, oy)
        if not seen:
            return np.empty((0, 2), dtype=np.float64)
        return np.array(list(seen.values()), dtype=np.float64)

    def compute_velocity(
        self,
        prev_vx: float,
        prev_vy: float,
        prev_wz: float,
        subgoal_xy: tuple[float, float],
        box_xy: tuple[float, float],
        ref_path: list[tuple[float, float]],
        obs_xy: list[tuple[float, float]],
        max_vx: float,
        max_vy: float,
        max_wz: float,
        max_rev: float = 0.11,
        max_wheel_v: float = 0.24,
        direct_clear: bool = True,
    ) -> tuple[float, float, float, list[tuple[float, float]]]:
        """Score 3-DOF Dynamic Window trajectories and return optimal (vx, vy, wz, local_plan)."""
        vx_g = self._sample_axis(
            prev_vx, -max_rev, max_vx, self.acc_lim_x * self.window_dt, self.vx_samples
        )
        vy_g = self._sample_axis(
            prev_vy, -max_vy, max_vy, self.acc_lim_y * self.window_dt, self.vy_samples
        )
        wz_g = self._sample_axis(
            prev_wz, -max_wz, max_wz, self.acc_lim_theta * self.window_dt, self.wz_samples
        )

        mvx, mvy, mwz = np.meshgrid(vx_g, vy_g, wz_g, indexing='ij')
        vx_all = mvx.ravel()
        vy_all = mvy.ravel()
        wz_all = mwz.ravel()

        # Project (vx, vy, wz) onto wheel-speed polytope instead of dropping wz!=0 candidates!
        peak_w = np.abs(vx_all) + np.abs(vy_all) + 0.275 * np.abs(wz_all)
        scale_w = np.where(
            peak_w > max_wheel_v, max_wheel_v / np.maximum(peak_w, 1e-6), 1.0
        )
        vx_f = vx_all * scale_w
        vy_f = vy_all * scale_w
        wz_f = wz_all * scale_w
        if not np.any(
            (np.abs(vx_f) < 1e-4) & (np.abs(vy_f) < 1e-4) & (np.abs(wz_f) < 1e-4)
        ):
            vx_f = np.append(vx_f, 0.0)
            vy_f = np.append(vy_f, 0.0)
            wz_f = np.append(wz_f, 0.0)

        vx_col = vx_f[:, None]
        vy_col = vy_f[:, None]
        wz_col = wz_f[:, None]
        th_mid = wz_col * self._t_mid[None, :]
        c_m = np.cos(th_mid)
        s_m = np.sin(th_mid)
        xs = np.cumsum((vx_col * c_m - vy_col * s_m) * self.dt_sim, axis=1)
        ys = np.cumsum((vx_col * s_m + vy_col * c_m) * self.dt_sim, axis=1)
        ths = wz_col * self._t_end[None, :]

        n_cand = vx_f.size
        lethal = np.zeros(n_cand, dtype=bool)
        cost_obs = np.zeros(n_cand, dtype=np.float64)

        obs_arr = self._compact_obstacles(obs_xy)
        if obs_arr.shape[0] > 0:
            ox = obs_arr[:, 0]
            oy = obs_arr[:, 1]
            ex0 = np.maximum(np.maximum(self.x_rear - ox, 0.0), ox - self.x_front)
            ey0 = np.maximum(np.maximum(self.y_right - oy, 0.0), oy - self.y_left)
            d0_vec = np.where(
                (ex0 > 0.0) | (ey0 > 0.0),
                np.hypot(ex0, ey0),
                np.maximum(
                    np.maximum(self.x_rear - ox, ox - self.x_front),
                    np.maximum(self.y_right - oy, oy - self.y_left),
                ),
            )
            d0 = float(np.min(d0_vec))

            xs_c = xs[:, self._obs_idx]
            ys_c = ys[:, self._obs_idx]
            ths_c = ths[:, self._obs_idx]
            dx_o = ox[None, None, :] - xs_c[:, :, None]
            dy_o = oy[None, None, :] - ys_c[:, :, None]
            cp = np.cos(ths_c)[:, :, None]
            sp = np.sin(ths_c)[:, :, None]
            rx_o = dx_o * cp + dy_o * sp
            ry_o = -dx_o * sp + dy_o * cp

            ex = np.maximum(np.maximum(self.x_rear - rx_o, 0.0), rx_o - self.x_front)
            ey = np.maximum(np.maximum(self.y_right - ry_o, 0.0), ry_o - self.y_left)
            sdf = np.where(
                (ex > 0.0) | (ey > 0.0),
                np.hypot(ex, ey),
                np.maximum(
                    np.maximum(self.x_rear - rx_o, rx_o - self.x_front),
                    np.maximum(self.y_right - ry_o, ry_o - self.y_left),
                ),
            )
            min_per_step = np.min(sdf, axis=2)
            min_sdf = np.min(min_per_step, axis=1)
            if d0 >= self.d_safe:
                lethal = min_sdf < self.d_safe
            else:
                lethal = (min_sdf < (d0 - 0.004)) | (min_per_step[:, -1] < (d0 + 0.002))
            pen = np.clip(
                (self.d_inflate - min_sdf) / max(1e-3, self.d_inflate - self.d_safe),
                0.0,
                1.0,
            )
            cost_obs = self.w_obs * (pen * pen)

        sx, sy = float(subgoal_xy[0]), float(subgoal_xy[1])
        cost_goal = self.w_goal * np.hypot(xs[:, -1] - sx, ys[:, -1] - sy)

        path_arr = self._densify_path(ref_path)
        px_c = xs[:, self._path_idx]
        py_c = ys[:, self._path_idx]
        dp_x = px_c[:, :, None] - path_arr[None, None, :, 0]
        dp_y = py_c[:, :, None] - path_arr[None, None, :, 1]
        min_pdist = np.min(np.hypot(dp_x, dp_y), axis=2)
        path_w = 0.45 * self.w_path if direct_clear else self.w_path
        cost_path = path_w * np.mean(min_pdist, axis=1)

        gx, gy = float(box_xy[0]), float(box_xy[1])
        # Chân trời xoay 0.85s bám nhạy hướng mục tiêu mà không lắc đầu
        gaze_idx = min(
            self.sim_steps - 1, max(1, int(round(0.85 / max(1e-3, self.dt_sim))) - 1)
        )
        aim_x, aim_y = (gx, gy) if direct_clear else (sx, sy)
        des_yaw = np.arctan2(aim_y - ys[:, gaze_idx], aim_x - xs[:, gaze_idx])
        err_yaw = np.abs(
            np.arctan2(np.sin(ths[:, gaze_idx] - des_yaw), np.cos(ths[:, gaze_idx] - des_yaw))
        )
        gaze_w = self.w_gaze if direct_clear else (0.80 * self.w_gaze)
        cost_gaze = gaze_w * err_yaw

        cost_twirl = self.w_twirl * np.abs(wz_f)
        cost_smooth = self.w_smooth * (
            (vx_f - prev_vx) ** 2
            + (vy_f - prev_vy) ** 2
            + 0.5 * (wz_f - prev_wz) ** 2
        )

        total = cost_goal + cost_path + cost_obs + cost_gaze + cost_twirl + cost_smooth
        total[lethal] = np.inf
        if not np.any(np.isfinite(total)):
            return 0.0, 0.0, 0.0, [(0.0, 0.0)]

        best_i = int(np.argmin(total))
        local_plan = [(0.0, 0.0)] + [
            (float(xs[best_i, k]), float(ys[best_i, k])) for k in range(self.sim_steps)
        ]
        return float(vx_f[best_i]), float(vy_f[best_i]), float(wz_f[best_i]), local_plan


class AstraMecanumFollower(Node):
    """Control vx, vy, wz with Odom memory + A* + Holonomic DWB or Nav2 C++ DWB bridge."""

    def __init__(self) -> None:
        """Initialize parameters, DWB / Nav2-DWB controllers, subscribers, and outputs."""
        super().__init__('astra_object_follower')

        self.declare_parameter('controller_mode', 'dwb')
        self.declare_parameter('target_dist_m', 0.85)
        self.declare_parameter('dist_deadband_m', 0.05)
        self.declare_parameter('lat_deadband_m', 0.035)
        self.declare_parameter('yaw_deadband_rad', 0.05)
        self.declare_parameter('kp_vx', 0.75)
        self.declare_parameter('kp_vy', 0.65)
        self.declare_parameter('kp_wz', 1.60)
        # Giới hạn tốc độ & gia tốc êm chống trượt bánh Mecanum và chống nhòe ảnh (motion blur)
        self.declare_parameter('max_vx', 0.18)
        self.declare_parameter('max_vy', 0.15)
        self.declare_parameter('max_wz', 0.54)
        self.declare_parameter('max_wheel_speed_m_s', 0.24)
        self.declare_parameter('max_accel_x', 0.42)
        self.declare_parameter('max_accel_y', 0.34)
        self.declare_parameter('max_decel_xy', 0.56)
        self.declare_parameter('max_alpha_z', 1.55)
        self.declare_parameter('enable_breakaway_kick', True)
        self.declare_parameter('cardinal_only', False)
        self.declare_parameter('pp_lookahead_sec', 0.48)
        self.declare_parameter('safety_stop_dist_m', 0.32)
        self.declare_parameter('safety_half_width_m', 0.20)
        self.declare_parameter('safety_min_points', 1)
        self.declare_parameter('laser_x_offset_m', -0.01)
        self.declare_parameter('laser_yaw_rad', math.pi)
        self.declare_parameter('robot_radius_m', 0.25)
        self.declare_parameter('soft_clearance_m', 0.46)
        self.declare_parameter('lookahead_dist_m', 0.44)
        self.declare_parameter('target_memory_sec', 18.0)
        self.declare_parameter('target_timeout_sec', 18.0)
        # Đề tài 2 / PA2: Cột 30cm ốp mặt sau Tầng 2 + đế 6cm + Astra Pro song song mặt đất (0°)
        self.declare_parameter('cam_x_offset_m', -0.113)
        self.declare_parameter('cam_y_offset_m', 0.0125)
        self.declare_parameter('cam_pitch_deg', 0.0)
        self.declare_parameter('dwb_sim_time', 1.40)
        self.declare_parameter('dwb_sim_steps', 14)
        self.declare_parameter('dwb_vx_samples', 9)
        self.declare_parameter('dwb_vy_samples', 7)
        self.declare_parameter('dwb_wz_samples', 9)
        self.declare_parameter('nav2_global_frame', 'map')
        self.declare_parameter('nav2_goal_replan_sec', 0.65)
        self.declare_parameter('nav2_goal_min_shift_m', 0.14)
        self.declare_parameter('nav2_goal_min_yaw_rad', 0.18)

        raw_mode = str(self.get_parameter('controller_mode').value).strip().lower()
        self.controller_mode = raw_mode if raw_mode in ('dwb', 'nav2_dwb', 'astar_pid') else 'dwb'

        self.planner = RollingGridAStarPlanner(
            res_m=0.05,
            hard_radius_m=float(self.get_parameter('robot_radius_m').value),
            soft_radius_m=float(self.get_parameter('soft_clearance_m').value),
        )
        self.dwb = HolonomicDWBController(
            sim_time=float(self.get_parameter('dwb_sim_time').value),
            sim_steps=int(self.get_parameter('dwb_sim_steps').value),
            vx_samples=int(self.get_parameter('dwb_vx_samples').value),
            vy_samples=int(self.get_parameter('dwb_vy_samples').value),
            wz_samples=int(self.get_parameter('dwb_wz_samples').value),
        )

        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_yaw = 0.0
        self.last_ekf_odom_t = 0.0
        self.last_wheel_odom_t = 0.0
        self.last_ctrl_t = time.monotonic()

        self.has_world_target = False
        self.target_world_x = 0.0
        self.target_world_y = 0.0
        self.prev_raw_xw = 0.0
        self.prev_raw_yw = 0.0
        self.target_vel_wx = 0.0
        self.target_vel_wy = 0.0
        self.last_target_time = 0.0
        self.target_x_opt = 0.0
        self.target_z_opt = 0.85
        self.obs_xb = 0.85
        self.obs_yb = 0.0
        self.obs_odom_x = 0.0
        self.obs_odom_y = 0.0
        self.obs_odom_yaw = 0.0
        self.prev_yaw_cam = 0.0
        self.cam_yaw_vel = 0.0
        self.edge_exit_sign = 0
        self.edge_exit_start_yaw = 0.0
        self.edge_exit_dist = 0.55
        self.last_seen_yaw_sign = 0

        self.scan_obs_base: list[tuple[float, float]] = []
        self.block_front = False
        self.block_rear = False
        self.block_left = False
        self.block_right = False

        self.prev_vx = 0.0
        self.prev_vy = 0.0
        self.prev_wz = 0.0
        self.detour_side = 0
        self.was_moving = False
        self.nav2_busy_until = 0.0
        self.manual_goal_active = False

        self.nav2_client: ActionClient | None = None
        self.tf_buffer: tf2_ros.Buffer | None = None
        self.tf_listener: tf2_ros.TransformListener | None = None
        self.nav2_goal_handle = None
        self.last_nav2_goal_t = 0.0
        self.last_nav2_goal_xy: tuple[float, float, float] | None = None
        if self.controller_mode == 'nav2_dwb':
            self.nav2_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.pose_sub = self.create_subscription(
            PoseStamped, '/target_object_pose', self.target_pose_cb, 10
        )
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_cb, qos_profile_sensor_data
        )
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.ekf_odom_cb, 20
        )
        self.wheel_odom_sub = self.create_subscription(
            Odometry, '/wheel/odom', self.wheel_odom_cb, 20
        )
        self.goal_pose_sub = self.create_subscription(
            PoseStamped, '/goal_pose', self.goal_pose_cb, 10
        )
        self.nav_vel_sub = self.create_subscription(
            Twist, '/cmd_vel_smoothed', self.nav_vel_cb, 10
        )

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, '/box_follower/planned_path', 10)
        self.dwb_plan_pub = self.create_publisher(Path, '/box_follower/dwb_local_plan', 10)
        self.nav2_goal_pub = self.create_publisher(
            PoseStamped, '/box_follower/nav2_target_pose', 10
        )
        self.ctrl_timer = self.create_timer(0.05, self.control_loop)

        self.get_logger().info(
            f'AstraMecanumFollower ready [mode={self.controller_mode}]: '
            'Odom Target Memory (18s) + Inflated A* + Holonomic DWB / Nav2-DWB'
        )

    def ekf_odom_cb(self, msg: Odometry) -> None:
        """Update robot pose in world frame from EKF /odom (rejecting diverged yaw cov)."""
        if float(msg.pose.covariance[35]) > 1.5:
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.odom_x = float(p.x)
        self.odom_y = float(p.y)
        self.odom_yaw = quat_to_yaw(float(q.x), float(q.y), float(q.z), float(q.w))
        self.last_ekf_odom_t = time.monotonic()

    def wheel_odom_cb(self, msg: Odometry) -> None:
        """Fallback to /wheel/odom when EKF /odom is not running."""
        now = time.monotonic()
        if (now - self.last_ekf_odom_t) < 0.45:
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.odom_x = float(p.x)
        self.odom_y = float(p.y)
        self.odom_yaw = quat_to_yaw(float(q.x), float(q.y), float(q.z), float(q.w))
        self.last_wheel_odom_t = now

    def goal_pose_cb(self, _msg: PoseStamped) -> None:
        """Yield /cmd_vel immediately when user clicks 2D Goal Pose on RViz2."""
        self.manual_goal_active = True
        self.nav2_busy_until = time.monotonic() + 3.0
        self.was_moving = False
        self.prev_vx = self.prev_vy = self.prev_wz = 0.0
        if self.controller_mode == 'nav2_dwb':
            self.last_nav2_goal_xy = None

    def nav_vel_cb(self, msg: Twist) -> None:
        """Keep yielding while Nav2 drives toward manual 2D Goal Pose."""
        moving = (
            abs(float(msg.linear.x)) > 0.006
            or abs(float(msg.linear.y)) > 0.006
            or abs(float(msg.angular.z)) > 0.012
        )
        if moving and (self.controller_mode != 'nav2_dwb' or self.manual_goal_active):
            self.nav2_busy_until = max(self.nav2_busy_until, time.monotonic() + 1.1)
            self.was_moving = False
            self.prev_vx = self.prev_vy = self.prev_wz = 0.0
        elif self.manual_goal_active and time.monotonic() >= self.nav2_busy_until:
            self.manual_goal_active = False

    def target_pose_cb(self, msg: PoseStamped) -> None:
        """Convert camera optical (X right, Y down, Z forward) into persistent world Odom pose."""
        z_opt = float(msg.pose.position.z)
        x_opt = float(msg.pose.position.x)
        y_opt = float(msg.pose.position.y)
        if z_opt < 0.0:
            self.has_world_target = False
            self.target_vel_wx = 0.0
            self.target_vel_wy = 0.0
            self.edge_exit_sign = 0
            self.cam_yaw_vel = 0.0
            if self.controller_mode == 'nav2_dwb':
                self._cancel_nav2_goal()
            return
        if z_opt <= 0.10 or not (
            math.isfinite(x_opt) and math.isfinite(y_opt) and math.isfinite(z_opt)
        ):
            return

        now = time.monotonic()
        self.target_x_opt = x_opt
        self.target_z_opt = z_opt

        cam_dx = float(self.get_parameter('cam_x_offset_m').value)
        cam_dy = float(self.get_parameter('cam_y_offset_m').value)
        pitch = math.radians(float(self.get_parameter('cam_pitch_deg').value))
        xb = z_opt * math.cos(pitch) - y_opt * math.sin(pitch) + cam_dx
        yb = -x_opt + cam_dy

        cy = math.cos(self.odom_yaw)
        sy = math.sin(self.odom_yaw)
        xw_obs = self.odom_x + xb * cy - yb * sy
        yw_obs = self.odom_y + xb * sy + yb * cy

        if not self.has_world_target or (now - self.last_target_time) > 2.0:
            self.obs_xb = xb
            self.obs_yb = yb
            self.target_world_x = xw_obs
            self.target_world_y = yw_obs
            self.prev_raw_xw = xw_obs
            self.prev_raw_yw = yw_obs
            self.target_vel_wx = 0.0
            self.target_vel_wy = 0.0
        else:
            dt = now - self.last_target_time
            if dt < 0.45:
                dxb = clamp(xb - self.obs_xb, -0.22, 0.22)
                self.obs_xb = 0.35 * self.obs_xb + 0.65 * (self.obs_xb + dxb)
                self.obs_yb = 0.20 * self.obs_yb + 0.80 * yb
            else:
                self.obs_xb = xb
                self.obs_yb = yb
            if 0.02 <= dt <= 0.80:
                vx_inst = clamp((xw_obs - self.prev_raw_xw) / dt, -0.55, 0.55)
                vy_inst = clamp((yw_obs - self.prev_raw_yw) / dt, -0.55, 0.55)
                self.target_vel_wx = 0.62 * self.target_vel_wx + 0.38 * vx_inst
                self.target_vel_wy = 0.62 * self.target_vel_wy + 0.38 * vy_inst
            else:
                self.target_vel_wx *= 0.50
                self.target_vel_wy *= 0.50
            self.prev_raw_xw = xw_obs
            self.prev_raw_yw = yw_obs
            self.target_world_x = 0.35 * self.target_world_x + 0.65 * xw_obs
            self.target_world_y = 0.35 * self.target_world_y + 0.65 * yw_obs

        self.obs_odom_x = self.odom_x
        self.obs_odom_y = self.odom_y
        self.obs_odom_yaw = self.odom_yaw

        yaw_cam_now = math.atan2(yb - cam_dy, max(0.08, xb - cam_dx))
        dt_cam = now - self.last_target_time
        if not self.has_world_target or dt_cam > 0.80:
            self.cam_yaw_vel = 0.0
        elif dt_cam >= 0.02:
            raw_w_cam = clamp(wrap_angle(yaw_cam_now - self.prev_yaw_cam) / dt_cam, -1.5, 1.5)
            self.cam_yaw_vel = 0.55 * self.cam_yaw_vel + 0.45 * raw_w_cam
        self.prev_yaw_cam = yaw_cam_now

        if abs(yaw_cam_now) >= math.radians(11.5) or (
            abs(yaw_cam_now) >= math.radians(7.5)
            and (yaw_cam_now * self.cam_yaw_vel) > 0.02
        ):
            self.edge_exit_sign = 1 if yaw_cam_now > 0.0 else -1
            self.edge_exit_start_yaw = self.odom_yaw
            self.edge_exit_dist = xb
        elif abs(yaw_cam_now) < math.radians(7.5) and abs(self.cam_yaw_vel) <= 0.12:
            self.edge_exit_sign = 0
        if abs(yaw_cam_now) > math.radians(10.0):
            self.last_seen_yaw_sign = 1 if yaw_cam_now > 0.0 else -1
        self.has_world_target = True
        self.last_target_time = now

    def scan_cb(self, msg: LaserScan) -> None:
        """Extract 360-deg obstacle points in base_link & emergency directional bumpers."""
        (
            self.scan_obs_base,
            self.block_front,
            self.block_rear,
            self.block_left,
            self.block_right,
        ) = extract_scan_obstacles_and_bumpers(
            msg.ranges,
            msg.angle_min,
            msg.angle_increment,
            stop_dist_m=float(self.get_parameter('safety_stop_dist_m').value),
            half_width_m=float(self.get_parameter('safety_half_width_m').value),
            laser_x_offset_m=float(self.get_parameter('laser_x_offset_m').value),
            laser_yaw_rad=float(self.get_parameter('laser_yaw_rad').value),
            min_points=int(self.get_parameter('safety_min_points').value),
        )

    def _publish_path(self, pts_base: list[tuple[float, float]]) -> None:
        """Publish planned collision-free local trajectory on /box_follower/planned_path."""
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = 'base_link'
        for px, py in pts_base:
            ps = PoseStamped()
            ps.header = path_msg.header
            ps.pose.position.x = float(px)
            ps.pose.position.y = float(py)
            ps.pose.orientation.w = 1.0
            path_msg.poses.append(ps)
        self.path_pub.publish(path_msg)

    def _publish_dwb_plan(self, pts_base: list[tuple[float, float]]) -> None:
        """Publish winning DWB rollout trajectory on /box_follower/dwb_local_plan."""
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = 'base_link'
        for px, py in pts_base:
            ps = PoseStamped()
            ps.header = path_msg.header
            ps.pose.position.x = float(px)
            ps.pose.position.y = float(py)
            ps.pose.orientation.w = 1.0
            path_msg.poses.append(ps)
        self.dwb_plan_pub.publish(path_msg)

    def _cancel_nav2_goal(self) -> None:
        """Cancel any active NavigateToPose goal cleanly when box is unlocked or lost."""
        if self.nav2_goal_handle is not None:
            try:
                self.nav2_goal_handle.cancel_goal_async()
            except Exception:
                pass
            self.nav2_goal_handle = None
        self.last_nav2_goal_xy = None

    def _on_nav2_goal_response(self, fut) -> None:
        try:
            handle = fut.result()
            if handle is not None and handle.accepted:
                self.nav2_goal_handle = handle
        except Exception:
            pass

    def _send_nav2_dwb_goal(
        self, now: float, sx: float, sy_goal: float, gx: float, gy: float,
        goal_dist: float, yaw_box: float, d_dead: float, yaw_dead: float,
    ) -> None:
        yaw_face = math.atan2(gy - sy_goal, gx - sx)
        cy, sy = math.cos(self.odom_yaw), math.sin(self.odom_yaw)
        wx = self.odom_x + sx * cy - sy_goal * sy
        wy = self.odom_y + sx * sy + sy_goal * cy
        wyaw = wrap_angle(self.odom_yaw + yaw_face)
        used_frame = 'odom'
        target_frame = str(self.get_parameter('nav2_global_frame').value).strip() or 'map'
        if self.tf_buffer is not None:
            for cand in (target_frame, 'odom'):
                try:
                    tf_msg = self.tf_buffer.lookup_transform(cand, 'base_link', rclpy.time.Time())
                    tx = float(tf_msg.transform.translation.x)
                    ty = float(tf_msg.transform.translation.y)
                    q = tf_msg.transform.rotation
                    tyaw = quat_to_yaw(float(q.x), float(q.y), float(q.z), float(q.w))
                    ct, st = math.cos(tyaw), math.sin(tyaw)
                    wx = tx + sx * ct - sy_goal * st
                    wy = ty + sx * st + sy_goal * ct
                    wyaw = wrap_angle(tyaw + yaw_face)
                    used_frame = cand
                    break
                except Exception:
                    continue

        pose_msg = PoseStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = used_frame
        pose_msg.pose.position.x = float(wx)
        pose_msg.pose.position.y = float(wy)
        pose_msg.pose.orientation.z = math.sin(0.5 * wyaw)
        pose_msg.pose.orientation.w = math.cos(0.5 * wyaw)
        self.nav2_goal_pub.publish(pose_msg)
        if self.nav2_client is None or not self.nav2_client.wait_for_server(timeout_sec=0.0):
            return
        if goal_dist <= d_dead and abs(yaw_box) <= yaw_dead:
            return
        replan_s = float(self.get_parameter('nav2_goal_replan_sec').value)
        min_sh = float(self.get_parameter('nav2_goal_min_shift_m').value)
        min_yw = float(self.get_parameter('nav2_goal_min_yaw_rad').value)
        if self.last_nav2_goal_xy is not None:
            lx, ly, lyaw = self.last_nav2_goal_xy
            if (now - self.last_nav2_goal_t) < replan_s:
                return
            if math.hypot(wx - lx, wy - ly) < min_sh and abs(wrap_angle(wyaw - lyaw)) < min_yw:
                return
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = pose_msg
        fut = self.nav2_client.send_goal_async(goal_msg)
        fut.add_done_callback(self._on_nav2_goal_response)
        self.last_nav2_goal_t = now
        self.last_nav2_goal_xy = (wx, wy, wyaw)

    def _brake_to_stop(self, dt: float) -> None:
        """Ramp Mecanum chassis smoothly to zero without skidding rollers."""
        if not self.was_moving:
            return
        dec_xy = float(self.get_parameter('max_decel_xy').value)
        alp_z = float(self.get_parameter('max_alpha_z').value)
        vx = slew_limit(0.0, self.prev_vx, dec_xy, dec_xy, dt)
        vy = slew_limit(0.0, self.prev_vy, dec_xy, dec_xy, dt)
        wz = slew_limit(0.0, self.prev_wz, alp_z, alp_z, dt)
        if abs(vx) < 0.008:
            vx = 0.0
        if abs(vy) < 0.008:
            vy = 0.0
        if abs(wz) < 0.008:
            wz = 0.0
        self.prev_vx, self.prev_vy, self.prev_wz = vx, vy, wz
        cmd = Twist()
        cmd.linear.x = vx
        cmd.linear.y = vy
        cmd.angular.z = wz
        self.cmd_pub.publish(cmd)
        self.was_moving = (vx != 0.0 or vy != 0.0 or wz != 0.0)

    def control_loop(self) -> None:
        """Plan obstacle-avoiding trajectory & compute 3-DOF (vx, vy, wz) Twist at 20 Hz."""
        now = time.monotonic()
        dt_ctrl = clamp(now - self.last_ctrl_t, 0.01, 0.20)
        self.last_ctrl_t = now

        if (now - max(self.last_ekf_odom_t, self.last_wheel_odom_t)) > 0.30:
            cy = math.cos(self.odom_yaw)
            sy = math.sin(self.odom_yaw)
            self.odom_x += (self.prev_vx * cy - self.prev_vy * sy) * dt_ctrl
            self.odom_y += (self.prev_vx * sy + self.prev_vy * cy) * dt_ctrl
            self.odom_yaw = wrap_angle(self.odom_yaw + self.prev_wz * dt_ctrl)

        if now < self.nav2_busy_until:
            return
        if self.manual_goal_active and now >= self.nav2_busy_until:
            self.manual_goal_active = False

        mem_sec = min(
            float(self.get_parameter('target_memory_sec').value),
            float(self.get_parameter('target_timeout_sec').value),
        )
        dt_unseen = now - self.last_target_time
        if not self.has_world_target or dt_unseen > mem_sec:
            if self.controller_mode == 'nav2_dwb':
                self._cancel_nav2_goal()
            else:
                self._brake_to_stop(dt_ctrl)
            return

        cy = math.cos(self.odom_yaw)
        sy = math.sin(self.odom_yaw)
        if dt_unseen < 0.35:
            # Khi đang thấy trực tiếp hộp: neo thẳng theo ảnh camera bù dịch chuyển ngắn,
            # triệt tiêu hoàn toàn sai số tích lũy /odom và không bị vọt vận tốc ảo!
            c0 = math.cos(self.obs_odom_yaw)
            s0 = math.sin(self.obs_odom_yaw)
            xw_live = self.obs_odom_x + self.obs_xb * c0 - self.obs_yb * s0
            yw_live = self.obs_odom_y + self.obs_xb * s0 + self.obs_yb * c0
            dx_w = xw_live - self.odom_x
            dy_w = yw_live - self.odom_y
        else:
            tau = 0.65
            decay_disp = tau * (1.0 - math.exp(-max(0.0, dt_unseen - 0.35) / tau))
            xw_pred = self.target_world_x + clamp(self.target_vel_wx * decay_disp, -0.32, 0.32)
            yw_pred = self.target_world_y + clamp(self.target_vel_wy * decay_disp, -0.32, 0.32)
            dx_w = xw_pred - self.odom_x
            dy_w = yw_pred - self.odom_y
        gx = dx_w * cy + dy_w * sy
        gy = -dx_w * sy + dy_w * cy

        # Điểm ngắm đón đầu Pure-Pursuit (Lookahead Aim Point) khi mục tiêu đang di chuyển/vào cua
        pp_sec = float(self.get_parameter('pp_lookahead_sec').value)
        tvx_b = self.target_vel_wx * cy + self.target_vel_wy * sy
        tvy_b = -self.target_vel_wx * sy + self.target_vel_wy * cy
        if dt_unseen < 0.35 and math.hypot(tvx_b, tvy_b) >= 0.045:
            gx_aim = max(0.18, gx + clamp(tvx_b * pp_sec, -0.14, 0.28))
            gy_aim = gy + clamp(tvy_b * pp_sec, -0.32, 0.32)
        else:
            gx_aim, gy_aim = gx, gy

        cam_dx = float(self.get_parameter('cam_x_offset_m').value)
        d_des = max(0.32, float(self.get_parameter('target_dist_m').value) + cam_dx)
        d_dead = float(self.get_parameter('dist_deadband_m').value)
        lat_dead = float(self.get_parameter('lat_deadband_m').value)
        yaw_dead = float(self.get_parameter('yaw_deadband_rad').value)

        kp_vx = float(self.get_parameter('kp_vx').value)
        kp_vy = float(self.get_parameter('kp_vy').value)
        kp_wz = float(self.get_parameter('kp_wz').value)
        max_vx = float(self.get_parameter('max_vx').value)
        max_vy = float(self.get_parameter('max_vy').value)
        max_wz = float(self.get_parameter('max_wz').value)
        lookahead = float(self.get_parameter('lookahead_dist_m').value)

        cam_dy = float(self.get_parameter('cam_y_offset_m').value)
        box_dist = math.hypot(gx, gy)
        yaw_box = math.atan2(gy, gx)
        yaw_cam = math.atan2(gy - cam_dy, max(0.08, gx - cam_dx))
        yaw_aim = math.atan2(gy_aim - cam_dy, max(0.12, gx_aim - cam_dx))
        clear_box_r = 0.13
        dwb_obs = filter_target_box_obstacles(self.scan_obs_base, (gx, gy), clear_r=clear_box_r)
        self.planner.update_from_points(
            self.scan_obs_base, (gx, gy), clear_target_r=clear_box_r
        )
        sx, sy_goal = self.planner.select_standoff_goal(
            gx, gy, d_des, dwb_obs, prefer_side=self.detour_side
        )
        goal_dist = math.hypot(sx, sy_goal)

        sightline_clear = self.planner.raw_sightline_clear(
            0.0, 0.0, gx, gy, dwb_obs, clearance_m=0.14
        )
        direct_clear = (
            self.planner.line_free(0.0, 0.0, sx, sy_goal, check_soft=True)
            and sightline_clear
        )
        max_wheel_v = float(self.get_parameter('max_wheel_speed_m_s').value)

        if self.controller_mode == 'nav2_dwb':
            planned = (
                [(0.0, 0.0), (sx, sy_goal)]
                if direct_clear
                else self.planner.plan(sx, sy_goal, prefer_side=self.detour_side)
            )
            self._publish_path(planned)
            self._send_nav2_dwb_goal(
                now, sx, sy_goal, gx, gy, goal_dist, yaw_box, d_dead, yaw_dead
            )
            return

        corner_pursuit_expired = False
        dwb_local_plan: list[tuple[float, float]] = [(0.0, 0.0)]
        if self.controller_mode == 'dwb':
            if direct_clear and dt_unseen < 0.35:
                self.detour_side = 0
                ref_path = [(0.0, 0.0), (sx, sy_goal)]
                self._publish_path(ref_path)
                err_d = box_dist - d_des
                if abs(err_d) < d_dead and abs(gy) < lat_dead and abs(yaw_box) < yaw_dead:
                    raw_vx, raw_vy, raw_wz = 0.0, 0.0, 0.0
                else:
                    raw_vx, raw_vy, raw_wz, dwb_local_plan = self.dwb.compute_velocity(
                        self.prev_vx, self.prev_vy, self.prev_wz,
                        subgoal_xy=(sx, sy_goal), box_xy=(gx_aim, gy_aim), ref_path=ref_path,
                        obs_xy=dwb_obs, max_vx=max_vx, max_vy=max_vy, max_wz=max_wz,
                        max_rev=0.11, max_wheel_v=max_wheel_v, direct_clear=True,
                    )
                    # Pure-Pursuit Curvature + Lookahead Gaze: đón đầu mượt mà không nhòe camera
                    if (
                        abs(yaw_aim) >= yaw_dead
                        or abs(yaw_cam) >= yaw_dead
                        or abs(yaw_box) >= yaw_dead
                    ):
                        l_aim_sq = max(0.22, gx_aim * gx_aim + gy_aim * gy_aim)
                        v_arc = max(0.08, raw_vx)
                        kappa_pp = (2.0 * gy_aim) / l_aim_sq
                        lead = (
                            0.25 * self.cam_yaw_vel
                            if (yaw_aim * self.cam_yaw_vel) > 0.0
                            else 0.0
                        )
                        pp_wz = clamp(
                            v_arc * kappa_pp + kp_wz * yaw_aim + lead, -max_wz, max_wz
                        )
                        if (pp_wz * raw_wz) < 0.0 or abs(pp_wz) > abs(raw_wz):
                            raw_wz = pp_wz
                    # Khi góc lệch lớn (|yaw_aim| > 12°): ưu tiên cung tròn mượt thay vì lùi xe
                    if abs(yaw_aim) > math.radians(12.0):
                        if raw_vx < 0.0 and box_dist > 0.26:
                            raw_vx = 0.0
                        taper = max(0.35, 1.0 - abs(yaw_aim) / math.radians(28.0))
                        raw_vy *= taper
            elif dt_unseen >= 0.35 and self.edge_exit_sign != 0 and direct_clear:
                # Hộp vừa khuất qua mép khung hình ±29° -> chạy cung tròn êm (wz<=0.50 chống nhòe)
                turned_rad = abs(wrap_angle(self.odom_yaw - self.edge_exit_start_yaw))
                if dt_unseen <= 3.5 and turned_rad < math.radians(105.0):
                    self._publish_path(
                        [(0.0, 0.0), (0.28, 0.28 * float(self.edge_exit_sign))]
                    )
                    raw_vx = (
                        0.06
                        if (not self.block_front and self.edge_exit_dist > d_des)
                        else 0.0
                    )
                    raw_vy = 0.0
                    raw_wz = min(max_wz, 0.50) * float(self.edge_exit_sign)
                else:
                    self.edge_exit_sign = 0
                    corner_pursuit_expired = True
                    raw_vx = raw_vy = raw_wz = 0.0
            else:
                planned = self.planner.plan(
                    sx, sy_goal, prefer_side=self.detour_side, ref_xy=(gx, gy)
                )
                self._publish_path(planned)
                sub_la = max(0.55, lookahead)
                wx, wy = self.planner.lookahead_point(planned, sub_la)
                g_nrm = max(1e-3, box_dist)
                wy_perp = (gx * wy - gy * wx) / g_nrm
                if self.detour_side == 0 and abs(wy_perp) > 0.06:
                    self.detour_side = 1 if wy_perp > 0.0 else -1
                if goal_dist <= d_dead:
                    raw_vx = raw_vy = 0.0
                    turned_rad = abs(wrap_angle(self.odom_yaw - self.edge_exit_start_yaw))
                    if (
                        dt_unseen >= 0.35
                        and self.edge_exit_sign != 0
                        and dt_unseen <= 3.5
                        and turned_rad < math.radians(100.0)
                    ):
                        raw_wz = min(max_wz, 0.48) * float(self.edge_exit_sign)
                    else:
                        raw_wz = (
                            0.0
                            if abs(yaw_box) < yaw_dead
                            else clamp(kp_wz * yaw_box, -max_wz, max_wz)
                        )
                else:
                    subgoal = (sx, sy_goal) if goal_dist <= sub_la else (wx, wy)
                    raw_vx, raw_vy, raw_wz, dwb_local_plan = self.dwb.compute_velocity(
                        self.prev_vx, self.prev_vy, self.prev_wz,
                        subgoal_xy=subgoal, box_xy=(gx, gy), ref_path=planned,
                        obs_xy=dwb_obs, max_vx=max_vx, max_vy=max_vy, max_wz=max_wz,
                        max_rev=0.11, max_wheel_v=max_wheel_v, direct_clear=False,
                    )
            self._publish_dwb_plan(dwb_local_plan)
        elif direct_clear and dt_unseen < 0.45:
            self.detour_side = 0
            self._publish_path([(0.0, 0.0), (sx, sy_goal)])
            err_d = box_dist - d_des
            raw_vx = 0.0 if abs(err_d) < d_dead else clamp(kp_vx * err_d, -max_vx, max_vx)
            raw_vy = 0.0 if abs(gy) < lat_dead else clamp(kp_vy * gy, -max_vy, max_vy)
            raw_wz = 0.0 if abs(yaw_box) < yaw_dead else clamp(kp_wz * yaw_box, -max_wz, max_wz)
        else:
            planned = self.planner.plan(
                sx, sy_goal, prefer_side=self.detour_side, ref_xy=(gx, gy)
            )
            self._publish_path(planned)
            wx, wy = self.planner.lookahead_point(planned, lookahead)
            g_nrm = max(1e-3, box_dist)
            wy_perp = (gx * wy - gy * wx) / g_nrm
            if self.detour_side == 0 and abs(wy_perp) > 0.06:
                self.detour_side = 1 if wy_perp > 0.0 else -1
            wp_dist = math.hypot(wx, wy)

            if goal_dist <= d_dead:
                raw_vx = 0.0
                raw_vy = 0.0
                raw_wz = (
                    0.0
                    if abs(yaw_box) < yaw_dead
                    else clamp(kp_wz * yaw_box, -max_wz, max_wz)
                )
            elif wp_dist > 1e-3:
                speed_des = clamp(0.75 * goal_dist, 0.055, max_vx)
                dir_x = wx / wp_dist
                dir_y = wy / wp_dist
                raw_vx = clamp(dir_x * speed_des, -max_vx, max_vx)
                raw_vy = clamp(dir_y * speed_des, -max_vy, max_vy)
                raw_wz = (
                    0.0
                    if abs(yaw_box) < yaw_dead
                    else clamp(kp_wz * yaw_box, -max_wz, max_wz)
                )
            else:
                raw_vx, raw_vy = 0.0, 0.0
                raw_wz = clamp(kp_wz * yaw_box, -max_wz, max_wz)

        if corner_pursuit_expired:
            self._brake_to_stop(dt_ctrl)
            return

        # Đảm bảo đủ mô-men thắng ma sát con lăn Mecanum khi xoay tại chỗ bám hộp lệch góc
        if (
            abs(yaw_box) > max(yaw_dead, 0.14)
            and math.hypot(raw_vx, raw_vy) < 0.05
            and abs(raw_wz) < 0.24
        ):
            raw_wz = math.copysign(min(max_wz, 0.24), yaw_box)

        raw_vx, raw_vy, emerg_decel = apply_emergency_bumpers(
            raw_vx,
            raw_vy,
            gy,
            self.block_front,
            self.block_rear,
            self.block_left,
            self.block_right,
        )

        max_wheel_v = float(self.get_parameter('max_wheel_speed_m_s').value)
        raw_vx = clamp(raw_vx, -max_vx, max_vx)
        raw_vy = clamp(raw_vy, -max_vy, max_vy)
        raw_wz = clamp(raw_wz, -max_wz, max_wz)

        if bool(self.get_parameter('cardinal_only').value):
            ex, ey, ez = abs(raw_vx), abs(raw_vy), 0.275 * abs(raw_wz)
            if ez >= ex and ez >= ey and abs(raw_wz) >= 1e-4:
                raw_vx, raw_vy = 0.0, 0.0
            elif ey >= ex and abs(raw_vy) >= 1e-4:
                raw_vx, raw_wz = 0.0, 0.0
            else:
                raw_vy, raw_wz = 0.0, 0.0

        acc_x = float(self.get_parameter('max_accel_x').value)
        acc_y = float(self.get_parameter('max_accel_y').value)
        dec_x = 0.72 if emerg_decel else float(self.get_parameter('max_decel_xy').value)
        dec_y = 0.46 if emerg_decel else min(0.36, dec_x)
        alp_z = float(self.get_parameter('max_alpha_z').value)

        prev_wheel_peak = abs(self.prev_vx) + abs(self.prev_vy) + 0.275 * abs(self.prev_wz)
        if bool(self.get_parameter('enable_breakaway_kick').value) and prev_wheel_peak < 0.055:
            vx = slew_limit_breakaway(raw_vx, self.prev_vx, acc_x, dec_x, dt_ctrl, 0.062)
            vy = slew_limit_breakaway(raw_vy, self.prev_vy, acc_y, dec_y, dt_ctrl, 0.068)
            wz = slew_limit_breakaway(raw_wz, self.prev_wz, alp_z, 1.3 * alp_z, dt_ctrl, 0.16)
        else:
            vx = slew_limit(raw_vx, self.prev_vx, acc_x, dec_x, dt_ctrl)
            vy = slew_limit(raw_vy, self.prev_vy, acc_y, dec_y, dt_ctrl)
            wz = slew_limit(raw_wz, self.prev_wz, alp_z, 1.3 * alp_z, dt_ctrl)
        if abs(vx) < 0.008 and abs(raw_vx) < 1e-4:
            vx = 0.0
        if abs(vy) < 0.008 and abs(raw_vy) < 1e-4:
            vy = 0.0
        if abs(wz) < 0.008 and abs(raw_wz) < 1e-4:
            wz = 0.0
        vx, vy, wz = scale_holonomic_wheel_cap(vx, vy, wz, max_wheel_v)

        self.prev_vx, self.prev_vy, self.prev_wz = vx, vy, wz

        cmd = Twist()
        cmd.linear.x = vx
        cmd.linear.y = vy
        cmd.angular.z = wz
        self.cmd_pub.publish(cmd)
        self.was_moving = (vx != 0.0 or vy != 0.0 or wz != 0.0)


def main(args=None) -> None:
    """Run the 3-DOF Mecanum trajectory-planning object follower node."""
    rclpy.init(args=args)
    node = AstraMecanumFollower()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        if rclpy.ok():
            try:
                node.cmd_pub.publish(Twist())
            except Exception:
                pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
