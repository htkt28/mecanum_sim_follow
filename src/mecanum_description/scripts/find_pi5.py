#!/usr/bin/env python3
"""Auto-discover Raspberry Pi 5 IP address on any Wi-Fi or Hotspot subnet by MAC/SSH."""

from concurrent.futures import ThreadPoolExecutor
import re
import socket
import subprocess
import sys


PI5_MAC = '2c:cf:67:bb:d6:5a'


def tcp_port_open(ip: str, port: int = 22, timeout: float = 0.85) -> bool:
    """Return True if TCP port is open on target IP."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        return sock.connect_ex((ip, port)) == 0
    except OSError:
        return False
    finally:
        sock.close()


def get_active_subnet() -> tuple[str, int] | None:
    """Detect active non-loopback IPv4 /24 prefix and host octet."""
    try:
        out = subprocess.check_output(['ip', '-4', '-o', 'addr', 'show'], text=True)
    except Exception:
        return None

    for line in out.splitlines():
        if ' lo ' in line or 'docker' in line or 'br-' in line:
            continue
        match = re.search(r'inet (\d+\.\d+\.\d+)\.(\d+)/\d+', line)
        if match:
            return match.group(1), int(match.group(2))
    return None


def check_arp_for_mac(prefix: str, target_mac: str) -> str | None:
    """Look up target MAC address in kernel neighbor table within current subnet."""
    try:
        neigh = subprocess.check_output(['ip', 'neigh', 'show'], text=True)
    except Exception:
        return None

    mac_low = target_mac.lower()
    for line in neigh.splitlines():
        if mac_low in line.lower():
            ip = line.split()[0]
            if ip.startswith(f'{prefix}.') and tcp_port_open(ip, 22, 0.45):
                return ip
    return None


def find_pi5_ip() -> str | None:
    """Find Raspberry Pi 5 IP in <1.5s via fast ARP check + parallel port-22 sweep."""
    sub = get_active_subnet()
    if sub is None:
        return None
    prefix, self_octet = sub

    # 1. Kiểm tra tức thời trong bảng ARP cache (~0.01s nếu vừa giao tiếp gần đây)
    cached_ip = check_arp_for_mac(prefix, PI5_MAC)
    if cached_ip:
        return cached_ip

    # 2. Quét song song cổng SSH 22 trên toàn dải mạng hiện tại (~0.8s)
    candidates = [f'{prefix}.{i}' for i in range(1, 255) if i != self_octet]
    with ThreadPoolExecutor(max_workers=64) as pool:
        open_flags = list(pool.map(tcp_port_open, candidates))

    ssh_ips = [ip for ip, ok in zip(candidates, open_flags) if ok]

    # Đối chiếu lại bảng ARP sau khi quét để khớp đúng địa chỉ MAC phần cứng Pi 5
    verified_ip = check_arp_for_mac(prefix, PI5_MAC)
    if verified_ip:
        return verified_ip

    if len(ssh_ips) == 1:
        return ssh_ips[0]
    return ssh_ips[0] if ssh_ips else None


def main() -> None:
    """Print discovered Pi 5 IP to stdout (exit 0 if found, exit 1 otherwise)."""
    ip = find_pi5_ip()
    if ip:
        print(ip)
        sys.exit(0)
    sys.exit(1)


if __name__ == '__main__':
    main()
