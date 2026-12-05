"""Automatic 26-port FastDDS Unicast Discovery helper for Wi-Fi / Hotspot routers."""

import os
import subprocess

from ament_index_python.packages import get_package_prefix
from launch.actions import LogInfo, SetEnvironmentVariable


def _get_local_ipv4s() -> set[str]:
    """Return all local IPv4 addresses on this machine so we never target ourselves as peer."""
    ips = {'127.0.0.1'}
    try:
        res = subprocess.run(
            ['hostname', '-I'], capture_output=True, text=True, timeout=1.5, check=False
        )
        for tok in res.stdout.split():
            if tok.count('.') == 3:
                ips.add(tok.strip())
    except Exception:
        pass
    return ips


def _detect_ssh_remote_ipv4(local_ips: set[str]) -> str:
    """Detect active incoming SSH client IPv4 (useful on Pi 5 even inside tmux/VSCode)."""
    for env_key in ('SSH_CLIENT', 'SSH_CONNECTION'):
        val = os.environ.get(env_key, '').strip()
        if val:
            cand = val.split()[0].strip()
            if cand.count('.') == 3 and cand not in local_ips:
                return cand
    try:
        res = subprocess.run(
            ['ss', '-Htn', 'state', 'established', '( sport = :22 )'],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        for line in res.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 4:
                remote = parts[3].rsplit(':', 1)[0].strip('[]')
                if remote.startswith('::ffff:'):
                    remote = remote[7:]
                if remote.count('.') == 3 and remote not in local_ips:
                    return remote
    except Exception:
        pass
    return ''


def setup_fastdds_wifi_unicast() -> list:
    """Configure ROS_STATIC_PEERS + 26-port FastDDS XML so >4 nodes discover across Wi-Fi."""
    if os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE', '').strip().upper() == 'LOCALHOST':
        return []

    try:
        domain_id = int(os.environ.get('ROS_DOMAIN_ID', '10'))
    except ValueError:
        domain_id = 10

    local_ips = _get_local_ipv4s()
    peer_ip = _detect_ssh_remote_ipv4(local_ips)

    if not peer_ip:
        existing_peers = os.environ.get('ROS_STATIC_PEERS', '')
        for tok in existing_peers.replace(',', ';').split(';'):
            tok = tok.strip()
            if tok.count('.') == 3 and tok not in local_ips and not tok.startswith('127.'):
                peer_ip = tok
                break

    if not peer_ip:
        candidates = []
        try:
            pkg_prefix = get_package_prefix('mecanum_description')
            candidates.append(
                os.path.join(pkg_prefix, 'lib', 'mecanum_description', 'find_pi5.py')
            )
        except Exception:
            pass
        here = os.path.dirname(os.path.abspath(__file__))
        candidates.append(os.path.normpath(os.path.join(here, '..', 'scripts', 'find_pi5.py')))
        for script in candidates:
            if os.path.isfile(script):
                try:
                    res = subprocess.run(
                        ['python3', script],
                        capture_output=True,
                        text=True,
                        timeout=2.5,
                        check=False,
                    )
                    out_ip = res.stdout.strip().splitlines()
                    if out_ip:
                        cand = out_ip[-1].strip()
                        if cand.count('.') == 3 and cand not in local_ips:
                            peer_ip = cand
                            break
                except Exception:
                    pass

    if not peer_ip:
        return []

    base_port = 7400 + 250 * domain_id + 10
    locators = []
    for addr in (peer_ip, '127.0.0.1'):
        for pid in range(26):
            port = base_port + 2 * pid
            locators.append(
                f'            <locator><udpv4><address>{addr}</address>'
                f'<port>{port}</port></udpv4></locator>'
            )
    locators_str = '\n'.join(locators)
    xml_content = (
        '<?xml version="1.0" encoding="UTF-8" ?>\n'
        '<dds xmlns="http://www.eprosima.com">\n'
        '  <profiles>\n'
        '    <participant profile_name="wifi_unicast_26" is_default_profile="true">\n'
        '      <rtps>\n'
        '        <builtin>\n'
        '          <initialPeersList>\n'
        f'{locators_str}\n'
        '          </initialPeersList>\n'
        '        </builtin>\n'
        '      </rtps>\n'
        '    </participant>\n'
        '  </profiles>\n'
        '</dds>\n'
    )

    safe_ip = peer_ip.replace('.', '_')
    xml_path = f'/tmp/fastdds_wifi_d{domain_id}_{safe_ip}.xml'
    try:
        with open(xml_path, 'w', encoding='utf-8') as f:
            f.write(xml_content)
    except OSError:
        return []

    static_peers = f'127.0.0.1;{peer_ip}'
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'SUBNET'
    os.environ['ROS_STATIC_PEERS'] = static_peers
    os.environ['FASTRTPS_DEFAULT_PROFILES_FILE'] = xml_path

    return [
        SetEnvironmentVariable('ROS_AUTOMATIC_DISCOVERY_RANGE', 'SUBNET'),
        SetEnvironmentVariable('ROS_STATIC_PEERS', static_peers),
        SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', xml_path),
        LogInfo(
            msg=(
                f'[Auto-WiFi-DDS] Connected 26-port Unicast <-> {peer_ip} '
                f'(ROS_DOMAIN_ID={domain_id})'
            )
        ),
    ]
