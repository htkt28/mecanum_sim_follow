#!/usr/bin/env python3
"""Auto-discover Raspberry Pi 5 IP address on any Wi-Fi or Hotspot subnet (VirtualBox-safe)."""

from concurrent.futures import ThreadPoolExecutor
import os
import re
import socket
import subprocess
import sys


PI5_MAC = os.environ.get('PI5_MAC', '2c:cf:67:bb:d6:5a')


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


def get_active_subnets() -> list[tuple[str, int]]:
    """Return all LAN IPv4 /24 subnets, skipping loopback, Docker, and VirtualBox NAT 10.0.2.x."""
    try:
        out = subprocess.check_output(['ip', '-4', '-o', 'addr', 'show'], text=True)
    except Exception:
        return []

    subnets: list[tuple[str, int]] = []
    for line in out.splitlines():
        if any(tag in line for tag in (' lo ', 'docker', 'br-', 'virbr', 'vboxnet')):
            continue
        match = re.search(r'inet (\d+\.\d+\.\d+)\.(\d+)/\d+', line)
        if not match:
            continue
        prefix, octet = match.group(1), int(match.group(2))
        # Skip VirtualBox SLIRP NAT subnets (10.0.2.x / 10.0.3.x) where Pi 5 can never reside
        if prefix in ('10.0.2', '10.0.3'):
            continue
        if (prefix, octet) not in subnets:
            subnets.append((prefix, octet))
    return subnets


def get_active_subnet() -> tuple[str, int] | None:
    """Detect primary active LAN IPv4 /24 prefix and host octet."""
    subs = get_active_subnets()
    return subs[0] if subs else None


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
    """Find Raspberry Pi 5 IP across all active Bridged/LAN interfaces."""
    subnets = get_active_subnets()
    if not subnets:
        return None

    # 1. Fast ARP cache check across all active LAN subnets (~0.01s)
    for prefix, _self_octet in subnets:
        cached_ip = check_arp_for_mac(prefix, PI5_MAC)
        if cached_ip:
            return cached_ip

    # 2. Parallel SSH port-22 sweep on each Bridged/Wi-Fi subnet
    fallback_hits: list[str] = []
    for prefix, self_octet in subnets:
        candidates = [f'{prefix}.{i}' for i in range(1, 255) if i != self_octet]
        with ThreadPoolExecutor(max_workers=64) as pool:
            open_flags = list(pool.map(tcp_port_open, candidates))
        ssh_ips = [ip for ip, ok in zip(candidates, open_flags) if ok]
        verified_ip = check_arp_for_mac(prefix, PI5_MAC)
        if verified_ip:
            return verified_ip
        if len(ssh_ips) == 1:
            return ssh_ips[0]
        fallback_hits.extend(ssh_ips)

    return fallback_hits[0] if fallback_hits else None


def main() -> None:
    """Print discovered Pi 5 IP to stdout (exit 0 if found, exit 1 otherwise)."""
    ip = find_pi5_ip()
    if ip:
        print(ip)
        sys.exit(0)
    sys.exit(1)


if __name__ == '__main__':
    main()
