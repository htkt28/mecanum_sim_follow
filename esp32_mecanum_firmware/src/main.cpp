#include <Arduino.h>
#include <ESP32Encoder.h>
#include <Wire.h>
#include <MPU6050_light.h>
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

extern "C" void initVariant() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);
}

// ============================================================================
// FIRMWARE ESP32 ROBOT TỰ HÀNH 4 BÁNH MECANUM + IMU MPU6050 (40 Hz - ĐỀ TÀI 2)
// - Đọc 4 kênh Encoder Full-Quadrature bằng phần cứng PCNT (1320 xung/vòng bánh)
// - Điều khiển vòng kín 4 bộ PID + Feedforward Stribeck + Anti-Windup (PWM 20kHz)
// - Bù xung đề-pa Breakaway 25ms đầu tiên & phanh dứt khoát không trôi quán tính
// - Tự động ngắt an toàn 16 kênh xung PCA9685 (0x40) nếu phần cứng tay máy còn cắm
// ============================================================================

MPU6050 mpu(Wire);

#define NUM_WHEELS 4

enum WheelIndex {
  IDX_FL = 0, // Bánh 1: Trái Trước (MOTOR_DIR = +1, enc 32/33, pwm 2/15)
  IDX_FR = 1, // Bánh 2: Phải Trước (MOTOR_DIR = -1, enc 26/25, pwm 13/14)
  IDX_RL = 2, // Bánh 3: Trái Sau   (MOTOR_DIR = +1, enc 16/17, pwm 22/23)
  IDX_RR = 3  // Bánh 4: Phải Sau   (MOTOR_DIR = -1, enc 19/18, pwm 4/5)
};

const int encPinA[NUM_WHEELS] = {32, 26, 16, 19};
const int encPinB[NUM_WHEELS] = {33, 25, 17, 18};

const int rpwmPin[NUM_WHEELS] = {2, 13, 22, 4};
const int lpwmPin[NUM_WHEELS] = {15, 14, 23, 5};

const int MOTOR_DIR[NUM_WHEELS] = {1, -1, 1, -1};

const int I2C_SDA_PIN = 21;
const int I2C_SCL_PIN = 27;
const uint8_t PCA9685_I2C_ADDR = 0x40;

const int PWM_FREQ = 20000;
const int PWM_RESOLUTION = 8;

ESP32Encoder encoders[NUM_WHEELS];

const float GEAR_RATIO = 30.0f;
const float PULSES_PER_REV = 11.0f * 4.0f * GEAR_RATIO; // 1320 xung/vòng bánh
const float WHEEL_RADIUS = 0.0485f;
const float WHEEL_DIAMETER = 2.0f * WHEEL_RADIUS;
const float WHEEL_CIRCUMFERENCE = WHEEL_DIAMETER * PI;
const float LX_PLUS_LY = 0.125f + 0.150f;
const float GRAVITY_MSS = 9.80665f;

// PID + Feedforward Stribeck chống stick-slip: phá ma sát tĩnh ngay khi đề-pa & tắt boost khi bánh đã lăn
float Kp = 220.0f, Ki = 680.0f, Kd = 4.5f;
float Kf = 280.0f;                    // Feedforward tuyến tính PWM / (m/s)
float PWM_STICTION = 28.0f;           // Bù ma sát động ở PWM 20kHz giúp bánh lăn êm ở tốc độ thấp
float PWM_BREAKAWAY_BOOST = 18.0f;    // Xung phá ma sát tĩnh tự tắt ngay khi |v| >= 0.005 m/s
const float PID_INT_PWM_MAX = 125.0f; // Khóa trần tích phân chống vọt lố khi đổi tải sàn

// Giới hạn tốc độ bánh & độ dốc gia tốc đề-pa dứt khoát chống trượt con lăn Mecanum 45°
const float MAX_WHEEL_VEL   = 0.28f; // m/s
const float MAX_WHEEL_ACCEL = 1.15f; // m/s^2
const float MAX_WHEEL_DECEL = 1.60f; // m/s^2

int64_t prev_count[NUM_WHEELS]  = {0, 0, 0, 0};
float velocity[NUM_WHEELS]      = {0.0f, 0.0f, 0.0f, 0.0f};
float target_vel[NUM_WHEELS]    = {0.0f, 0.0f, 0.0f, 0.0f};
float ramped_vel[NUM_WHEELS]    = {0.0f, 0.0f, 0.0f, 0.0f};

float integral[NUM_WHEELS]      = {0.0f, 0.0f, 0.0f, 0.0f};
float prev_measured[NUM_WHEELS] = {0.0f, 0.0f, 0.0f, 0.0f};
float filt_deriv[NUM_WHEELS]    = {0.0f, 0.0f, 0.0f, 0.0f};

bool cardinal_only_mode = false; // Mặc định false cho Đề tài 2 (bám quỹ đạo cong đa hướng 3-DOF DWB)
uint8_t active_cardinal_axis = 0;

bool mpu_ok = false;
bool pca_present = false;
unsigned long prev_pid_time = 0;
unsigned long last_cmd_time = 0;
bool ros_cmd_active = false;

const unsigned long PID_INTERVAL_MS = 25;
const unsigned long CMD_WATCHDOG_MS = 500;

char serial_buf[128];
uint8_t serial_idx = 0;

void quietDisablePca9685IfPresent() {
  Wire.beginTransmission(PCA9685_I2C_ADDR);
  if (Wire.endTransmission() == 0) {
    pca_present = true;
    // Ghi bit 4 (ALL_LED_FULL_OFF = 0x10) vào thanh ghi ALL_LED_OFF_H (0xFD) để ngắt 16 kênh PWM
    Wire.beginTransmission(PCA9685_I2C_ADDR);
    Wire.write(0xFD);
    Wire.write(0x10);
    Wire.endTransmission();
  }
}

void writePWM(int wheel_idx, int r_val, int l_val) {
  #if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcWrite(rpwmPin[wheel_idx], r_val);
    ledcWrite(lpwmPin[wheel_idx], l_val);
  #else
    ledcWrite(wheel_idx * 2, r_val);
    ledcWrite(wheel_idx * 2 + 1, l_val);
  #endif
}

void setMotorPWM(int wheel_idx, int speed_pwm) {
  speed_pwm = constrain(speed_pwm * MOTOR_DIR[wheel_idx], -255, 255);
  if (speed_pwm > 0) writePWM(wheel_idx, speed_pwm, 0);
  else if (speed_pwm < 0) writePWM(wheel_idx, 0, -speed_pwm);
  else writePWM(wheel_idx, 0, 0);
}

int computePID(int i, float setpoint, float measured, float dt_sec) {
  if (fabsf(setpoint) < 0.003f) {
    integral[i] = 0.0f;
    filt_deriv[i] = 0.0f;
    prev_measured[i] = measured;
    return 0;
  }
  if ((setpoint > 0.0f && integral[i] < 0.0f) || (setpoint < 0.0f && integral[i] > 0.0f)) {
    integral[i] = 0.0f;
  }
  float error = setpoint - measured;

  // 1. Feedforward tuyến tính + bù ma sát Stribeck (tự tắt boost ngay khi bánh bắt đầu lăn)
  float sp_abs = fabsf(setpoint);
  float stic_frac = constrain((sp_abs - 0.003f) / 0.010f, 0.0f, 1.0f);
  float static_boost = (fabsf(measured) < 0.005f) ? PWM_BREAKAWAY_BOOST : 0.0f;
  float ff_pwm = Kf * setpoint
               + ((setpoint > 0.0f) ? 1.0f : -1.0f) * ((PWM_STICTION + static_boost) * stic_frac);

  // 2. Derivative-on-Measurement có lọc thông thấp (triệt Derivative Kick & nhiễu 1 xung encoder)
  float safe_dt = (dt_sec > 0.005f) ? dt_sec : 0.005f;
  float raw_deriv = -(measured - prev_measured[i]) / safe_dt;
  prev_measured[i] = measured;
  filt_deriv[i] = 0.45f * raw_deriv + 0.55f * filt_deriv[i];

  // 3. Tích phân chống bão hòa có điều kiện (Conditional Anti-Windup)
  float p_term = Kp * error;
  float d_term = Kd * filt_deriv[i];
  float i_lim = (Ki > 1e-3f) ? (PID_INT_PWM_MAX / Ki) : 0.0f;
  float pre_out = ff_pwm + p_term + (Ki * integral[i]) + d_term;
  bool sat_hi = (pre_out >= 255.0f && error > 0.0f);
  bool sat_lo = (pre_out <= -255.0f && error < 0.0f);
  if (!sat_hi && !sat_lo) {
    integral[i] = constrain(integral[i] + error * dt_sec, -i_lim, i_lim);
  }

  float out = ff_pwm + p_term + (Ki * integral[i]) + d_term;
  return constrain((int)roundf(out), -255, 255);
}

void stopRobot() {
  active_cardinal_axis = 0;
  for (int i = 0; i < NUM_WHEELS; i++) {
    target_vel[i] = 0.0f;
    ramped_vel[i] = 0.0f;
    integral[i] = 0.0f;
    prev_measured[i] = 0.0f;
    filt_deriv[i] = 0.0f;
    setMotorPWM(i, 0);
  }
}

void applyBodyTwist(float vx, float vy, float wz) {
  if (fabsf(vx) < 0.001f && fabsf(vy) < 0.001f && fabsf(wz) < 0.001f) {
    active_cardinal_axis = 0;
    for (int i = 0; i < NUM_WHEELS; i++) {
      target_vel[i] = 0.0f;
    }
    return;
  }

  if (cardinal_only_mode) {
    float ex = fabsf(vx);
    float ey = fabsf(vy);
    float ez = LX_PLUS_LY * fabsf(wz);
    float sx = ex * ((active_cardinal_axis == 1) ? 1.16f : 1.0f);
    float sy = ey * ((active_cardinal_axis == 2) ? 1.16f : 1.0f);
    float sz = ez * ((active_cardinal_axis == 3) ? 1.22f : ((fabsf(wz) >= 0.058f) ? 1.35f : 1.0f));
    uint8_t new_axis = 1;
    if (sz >= sx && sz >= sy && fabsf(wz) >= 0.001f) {
      new_axis = 3;
      vx = 0.0f;
      vy = 0.0f;
    } else if (sy >= sx && fabsf(vy) >= 0.001f) {
      new_axis = 2;
      vx = 0.0f;
      wz = 0.0f;
    } else {
      new_axis = 1;
      vy = 0.0f;
      wz = 0.0f;
    }
    if (active_cardinal_axis != 0 && active_cardinal_axis != new_axis) {
      for (int i = 0; i < NUM_WHEELS; i++) {
        ramped_vel[i] = 0.0f;
        integral[i] = 0.0f;
      }
    }
    active_cardinal_axis = new_axis;
  }

  float rot = LX_PLUS_LY * wz;
  float raw_w[NUM_WHEELS];
  raw_w[IDX_FL] = vx - vy - rot;
  raw_w[IDX_FR] = vx + vy + rot;
  raw_w[IDX_RL] = vx + vy - rot;
  raw_w[IDX_RR] = vx - vy + rot;

  float peak = 0.0f;
  for (int i = 0; i < NUM_WHEELS; i++) {
    float av = fabsf(raw_w[i]);
    if (av > peak) peak = av;
  }
  float scale = (peak > MAX_WHEEL_VEL && peak > 1e-5f) ? (MAX_WHEEL_VEL / peak) : 1.0f;
  for (int i = 0; i < NUM_WHEELS; i++) {
    target_vel[i] = raw_w[i] * scale;
  }
}

bool isSingleCharCmd(const char *line, char c) {
  return (line[0] == c) && (line[1] == '\0' || line[1] == '\r' || line[1] == '\n');
}

void processSerialLine(char *line) {
  if (line[0] == 'V' && line[1] == ',') {
    float vx = 0.0f, vy = 0.0f, wz = 0.0f;
    if (sscanf(line + 2, "%f,%f,%f", &vx, &vy, &wz) == 3 &&
        isfinite(vx) && isfinite(vy) && isfinite(wz)) {
      applyBodyTwist(vx, vy, wz);
      last_cmd_time = millis();
      ros_cmd_active = true;
    }
  } else if (line[0] == 'C' && line[1] == ',') {
    int cm = 0;
    if (sscanf(line + 2, "%d", &cm) == 1) {
      cardinal_only_mode = (cm != 0);
      Serial.printf("#INFO,CARDINAL_MODE,%d\n", cardinal_only_mode ? 1 : 0);
    }
  } else if (line[0] == 'P' && line[1] == ',') {
    float nkp = Kp, nki = Ki, nkd = Kd, nkf = Kf, nst = PWM_STICTION, nbo = PWM_BREAKAWAY_BOOST;
    int cnt = sscanf(line + 2, "%f,%f,%f,%f,%f,%f", &nkp, &nki, &nkd, &nkf, &nst, &nbo);
    if (cnt >= 3 && isfinite(nkp) && isfinite(nki) && isfinite(nkd) &&
        isfinite(nkf) && isfinite(nst) && isfinite(nbo)) {
      Kp = constrain(nkp, 0.0f, 900.0f);
      Ki = constrain(nki, 0.0f, 2000.0f);
      Kd = constrain(nkd, 0.0f, 80.0f);
      if (cnt >= 4) Kf = constrain(nkf, 0.0f, 700.0f);
      if (cnt >= 5) PWM_STICTION = constrain(nst, 0.0f, 110.0f);
      if (cnt >= 6) PWM_BREAKAWAY_BOOST = constrain(nbo, 0.0f, 80.0f);
      for (int i = 0; i < NUM_WHEELS; i++) integral[i] = 0.0f;
      Serial.printf("#INFO,PID_SET,Kp=%.1f,Ki=%.1f,Kd=%.2f,Kf=%.1f,Stic=%.1f,Boost=%.1f\n",
                    Kp, Ki, Kd, Kf, PWM_STICTION, PWM_BREAKAWAY_BOOST);
    }
  } else if (isSingleCharCmd(line, 'P')) {
    Serial.printf("#INFO,PID_CUR,Kp=%.1f,Ki=%.1f,Kd=%.2f,Kf=%.1f,Stic=%.1f,Boost=%.1f\n",
                  Kp, Ki, Kd, Kf, PWM_STICTION, PWM_BREAKAWAY_BOOST);
  } else if (isSingleCharCmd(line, 'D') || isSingleCharCmd(line, 'X') ||
             isSingleCharCmd(line, 'S')) {
    quietDisablePca9685IfPresent();
    Serial.println("#INFO,ARM_POWER_OFF");
  } else if (isSingleCharCmd(line, '?')) {
    Serial.printf("#INFO,ARM_STATUS,PWR=OFF,PCA=%d,RELAX=1,STAGE=0,FOLLOWER_FW=1\n",
                  pca_present ? 1 : 0);
  } else if (isSingleCharCmd(line, 'R')) {
    stopRobot();
    for (int i = 0; i < NUM_WHEELS; i++) {
      encoders[i].clearCount();
      prev_count[i] = 0;
      velocity[i] = 0.0f;
    }
    ros_cmd_active = false;
  }
}

void readSerialCommands() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (serial_idx > 0) {
        serial_buf[serial_idx] = '\0';
        processSerialLine(serial_buf);
        serial_idx = 0;
      }
    } else if (serial_idx < sizeof(serial_buf) - 1) {
      serial_buf[serial_idx++] = c;
    } else {
      serial_idx = 0;
    }
  }
}

void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);
  btStop();

  Serial.begin(115200);

  ESP32Encoder::useInternalWeakPullResistors = puType::up;
  for (int i = 0; i < NUM_WHEELS; i++) {
    encoders[i].attachFullQuad(encPinA[i], encPinB[i]);
    encoders[i].clearCount();
    #if ESP_ARDUINO_VERSION_MAJOR >= 3
      ledcAttach(rpwmPin[i], PWM_FREQ, PWM_RESOLUTION);
      ledcAttach(lpwmPin[i], PWM_FREQ, PWM_RESOLUTION);
    #else
      ledcSetup(i * 2, PWM_FREQ, PWM_RESOLUTION);
      ledcAttachPin(rpwmPin[i], i * 2);
      ledcSetup(i * 2 + 1, PWM_FREQ, PWM_RESOLUTION);
      ledcAttachPin(lpwmPin[i], i * 2 + 1);
    #endif
  }
  stopRobot();
  delay(1200);

  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(400000);
  Wire.setTimeOut(20);

  // Bảo vệ servo: nếu xe vẫn cắm mạch PCA9685 (0x40), ngắt toàn bộ 16 kênh PWM ngay khi khởi động
  quietDisablePca9685IfPresent();

  if (mpu.begin() == 0) {
    mpu.calcOffsets(true, true);
    mpu_ok = true;
    Serial.println("#INFO,MPU6050_READY");
  } else {
    mpu_ok = false;
    Serial.println("#WARN,MPU6050_FAIL");
  }

  for (int i = 0; i < NUM_WHEELS; i++) {
    encoders[i].clearCount();
    prev_count[i] = 0;
  }
  prev_pid_time = millis();
  last_cmd_time = millis();
}

void loop() {
  if (mpu_ok) {
    mpu.update();
  }

  readSerialCommands();

  unsigned long now = millis();

  if (ros_cmd_active && (now - last_cmd_time > CMD_WATCHDOG_MS)) {
    stopRobot();
    ros_cmd_active = false;
  }

  unsigned long dt = now - prev_pid_time;
  if (dt >= PID_INTERVAL_MS) {
    float dt_sec = (float)dt / 1000.0f;
    prev_pid_time = now;

    float wheel_pos_rad[NUM_WHEELS];

    for (int i = 0; i < NUM_WHEELS; i++) {
      int64_t current_count = encoders[i].getCount();
      int64_t delta_count = current_count - prev_count[i];
      prev_count[i] = current_count;

      float raw_vel = (((float)delta_count / PULSES_PER_REV) * WHEEL_CIRCUMFERENCE) / dt_sec;
      velocity[i] = 0.55f * raw_vel + 0.45f * velocity[i];

      if (fabsf(target_vel[i]) < 0.001f && fabsf(ramped_vel[i]) <= 0.105f) {
        // Phanh dừng dứt điểm ở dải tốc độ thấp (chống trôi quán tính qua mốc standoff)
        ramped_vel[i] = 0.0f;
      } else if (fabsf(target_vel[i]) >= 0.015f &&
                 fabsf(ramped_vel[i]) < 0.060f &&
                 (target_vel[i] * ramped_vel[i] >= -1e-5f)) {
        // Vượt qua dải chết ma sát ngay chu kỳ 25ms đầu tiên khi đề-pa từ trạng thái nghỉ
        float kick_v = min(fabsf(target_vel[i]), 0.065f);
        ramped_vel[i] = (target_vel[i] > 0.0f) ? max(ramped_vel[i], kick_v)
                                               : min(ramped_vel[i], -kick_v);
      } else {
        bool is_acc = (fabsf(target_vel[i]) > fabsf(ramped_vel[i])) &&
                      (target_vel[i] * ramped_vel[i] >= -1e-5f);
        float max_dv = (is_acc ? MAX_WHEEL_ACCEL : MAX_WHEEL_DECEL) * dt_sec;
        ramped_vel[i] += constrain(target_vel[i] - ramped_vel[i], -max_dv, max_dv);
        if (fabsf(target_vel[i]) < 0.001f && fabsf(ramped_vel[i]) < 0.006f) {
          ramped_vel[i] = 0.0f;
        }
      }

      int pwm = computePID(i, ramped_vel[i], velocity[i], dt_sec);
      setMotorPWM(i, pwm);

      wheel_pos_rad[i] = ((float)current_count / PULSES_PER_REV) * TWO_PI;
    }

    float v_fl = velocity[IDX_FL];
    float v_fr = velocity[IDX_FR];
    float v_rl = velocity[IDX_RL];
    float v_rr = velocity[IDX_RR];

    float vx_meas = 0.25f * (v_fl + v_fr + v_rl + v_rr);
    float vy_meas = 0.25f * (-v_fl + v_fr + v_rl - v_rr);
    float wz_meas = (-v_fl + v_fr - v_rl + v_rr) / (4.0f * LX_PLUS_LY);

    float yaw_rad = 0.0f, gz_rad_s = 0.0f;
    float ax_ms2 = 0.0f, ay_ms2 = 0.0f, az_ms2 = GRAVITY_MSS;
    if (mpu_ok) {
      yaw_rad  = mpu.getAngleZ() * DEG_TO_RAD;
      gz_rad_s = mpu.getGyroZ() * DEG_TO_RAD;
      ax_ms2   = mpu.getAccX() * GRAVITY_MSS;
      ay_ms2   = mpu.getAccY() * GRAVITY_MSS;
      az_ms2   = mpu.getAccZ() * GRAVITY_MSS;
    }

    char out_buf[192];
    snprintf(
      out_buf, sizeof(out_buf),
      "D,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
      vx_meas, vy_meas, wz_meas,
      yaw_rad, gz_rad_s,
      ax_ms2, ay_ms2, az_ms2,
      wheel_pos_rad[IDX_FL], wheel_pos_rad[IDX_FR], wheel_pos_rad[IDX_RL], wheel_pos_rad[IDX_RR]
    );
    Serial.print(out_buf);
  }
}
