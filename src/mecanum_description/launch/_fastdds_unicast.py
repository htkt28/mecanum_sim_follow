"""Automatic 26-port FastDDS Unicast Discovery & VirtualBox GUI/Network helper."""

import os
import subprocess

from ament_index_python.packages import get_package_prefix
from launch.actions import LogInfo, SetEnvironmentVariable


def is_virtualbox() -> bool:
    """Return True when running inside an Oracle VirtualBox guest VM."""
    for dmi_path in (
        '/sys/devices/virtual/dmi/id/product_name',
        '/sys/devices/virtual/dmi/id/sys_vendor',
        '/sys/devices/virtual/dmi/id/board_name',
    ):
        try:
            with open(dmi_path, 'r', encoding='utf-8') as f:
                txt = f.read().lower()
                if 'virtualbox' in txt or 'innotek' in txt:
                    return True
        except OSError:
            continue
    return False


def setup_virtualbox_gui_env() -> list:
    """Apply X11 + software OpenGL fallbacks in VirtualBox so RViz2/Gazebo/OpenCV run cleanly."""
    if not is_virtualbox():
        return []

    actions = []
    if not os.environ.get('QT_QPA_PLATFORM'):
        os.environ['QT_QPA_PLATFORM'] = 'xcb'
        actions.append(SetEnvironmentVariable('QT_QPA_PLATFORM', 'xcb'))
    if os.environ.get('VBOX_HW_GL', '0') != '1' and not os.environ.get('LIBGL_ALWAYS_SOFTWARE'):
        os.environ['LIBGL_ALWAYS_SOFTWARE'] = '1'
        actions.append(SetEnvironmentVariable('LIBGL_ALWAYS_SOFTWARE', '1'))
    actions.append(
        LogInfo(
            msg='[VirtualBox-GUI] Auto-enabled QT_QPA_PLATFORM=xcb & LIBGL_ALWAYS_SOFTWARE=1 '
            'to prevent RViz2/OpenCV VMSVGA black-screen crashes.'
        )
    )
    return actions


def _get_local_ipv4s() -> list[str]:
    """Return all non-loopback IPv4 addresses on this machine in interface order."""
    ips: list[str] = []
    try:
        res = subprocess.run(
            ['hostname', '-I'], capture_output=True, text=True, timeout=1.5, check=False
        )
        for tok in res.stdout.split():
            addr = tok.strip()
            if addr.count('.') == 3 and not addr.startswith('127.') and addr not in ips:
                ips.append(addr)
    except Exception:
        pass
    return ips


def _detect_ssh_remote_ipv4(local_ips: set[str]) -> str:
    """Detect active incoming SSH client IPv4 (useful on Pi 5 even inside tmux/VSCode)."""
    for env_key in ('SSH_CLIENT', 'SSH_CONNECTION'):
        val = os.environ.get(env_key, '').strip()
        if val:
            cand = val.split()[0].strip()
            if cand.count('.') == 3 and cand not in local_ips and not cand.startswith('10.0.2.'):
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
                if (
                    remote.count('.') == 3
                    and remote not in local_ips
                    and not remote.startswith('10.0.2.')
                ):
                    return remote
    except Exception:
        pass
    return ''


def _find_matching_local_ip(peer_ip: str, non_loop_ips: list[str]) -> str:
    """Find the local Bridged/Wi-Fi IPv4 on the same /24 as peer_ip (avoids VirtualBox NAT)."""
    peer_prefix = peer_ip.rsplit('.', 1)[0] + '.'
    for ip in non_loop_ips:
        if ip.startswith(peer_prefix):
            return ip
    for ip in non_loop_ips:
        if not ip.startswith(('10.0.2.', '10.0.3.', '172.17.')):
            return ip
    return ''


def setup_fastdds_wifi_unicast(explicit_peer_ip: str = '') -> list:
    """Configure ROS_STATIC_PEERS + 26-port FastDDS XML + Bridged interface whitelist."""
    if os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE', '').strip().upper() == 'LOCALHOST':
        return []

    try:
        domain_id = int(os.environ.get('ROS_DOMAIN_ID', '10'))
    except ValueError:
        domain_id = 10

    non_loop_ips = _get_local_ipv4s()
    local_ips = set(non_loop_ips) | {'127.0.0.1'}
    vbox = is_virtualbox()
    out_actions: list = []

    # Warn immediately if VirtualBox VM only has NAT (10.0.2.x) and no Bridged LAN IP!
    lan_ips = [ip for ip in non_loop_ips if not ip.startswith(('10.0.2.', '10.0.3.'))]
    if vbox and non_loop_ips and not lan_ips:
        out_actions.append(
            LogInfo(
                msg=(
                    '[CANH BAO VIRTUALBOX] May ao dang o che do mang NAT ('
                    f"{', '.join(non_loop_ips)}) -> KHONG THE nhan topic tu Raspberry Pi 5! "
                    'Hay tat may ao -> Settings -> Network -> Adapter 1 -> Attached to: '
                    'Bridged Adapter (chon card Wi-Fi) -> Advanced -> Promiscuous Mode: Allow All!'
                )
            )
        )

    peer_ip = ''
    for cand_raw in (explicit_peer_ip, os.environ.get('PI5_IP', '')):
        cand = cand_raw.strip()
        if cand and cand.lower() != 'auto' and cand.count('.') == 3 and cand not in local_ips:
            peer_ip = cand
            break

    if not peer_ip:
        peer_ip = _detect_ssh_remote_ipv4(local_ips)

    if not peer_ip:
        existing_peers = os.environ.get('ROS_STATIC_PEERS', '')
        for tok in existing_peers.replace(',', ';').split(';'):
            tok = tok.strip()
            if (
                tok.count('.') == 3
                and tok not in local_ips
                and not tok.startswith(('127.', '10.0.2.'))
            ):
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

    cache_file = os.path.expanduser('~/.cache/mecanum_last_pi5_ip')
    if peer_ip:
        try:
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            with open(cache_file, 'w', encoding='utf-8') as f:
                f.write(f'{peer_ip}\n')
        except OSError:
            pass
    elif lan_ips and os.path.isfile(cache_file):
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                cached = f.read().strip()
            if cached.count('.') == 3 and cached not in local_ips:
                c_pref = cached.rsplit('.', 1)[0] + '.'
                if any(ip.startswith(c_pref) for ip in lan_ips):
                    peer_ip = cached
        except OSError:
            pass

    if not peer_ip:
        return out_actions

    matched_local_ip = _find_matching_local_ip(peer_ip, non_loop_ips)
    whitelist_addrs = ['127.0.0.1']
    if matched_local_ip and matched_local_ip not in whitelist_addrs:
        whitelist_addrs.append(matched_local_ip)
    wl_xml = '\n'.join(f'          <address>{a}</address>' for a in whitelist_addrs)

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

    # If we have a clean matched LAN IP (critical when VirtualBox has NAT 10.0.2.15 + Bridged!),
    # restrict FastDDS UDPv4 to 127.0.0.1 + Bridged LAN IP so 10.0.2.15 is never advertised!
    if matched_local_ip:
        xml_content = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<dds xmlns="http://www.eprosima.com">\n'
            '  <profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">\n'
            '    <transport_descriptors>\n'
            '      <transport_descriptor>\n'
            '        <transport_id>wifi_udpv4</transport_id>\n'
            '        <type>UDPv4</type>\n'
            '        <interfaceWhiteList>\n'
            f'{wl_xml}\n'
            '        </interfaceWhiteList>\n'
            '      </transport_descriptor>\n'
            '    </transport_descriptors>\n'
            '    <participant profile_name="wifi_unicast_26" is_default_profile="true">\n'
            '      <rtps>\n'
            '        <userTransports>\n'
            '          <transport_id>wifi_udpv4</transport_id>\n'
            '        </userTransports>\n'
            '        <useBuiltinTransports>false</useBuiltinTransports>\n'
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
    else:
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
        return out_actions

    static_peers = f'127.0.0.1;{peer_ip}'
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'SUBNET'
    os.environ['ROS_STATIC_PEERS'] = static_peers
    os.environ['FASTRTPS_DEFAULT_PROFILES_FILE'] = xml_path

    out_actions.extend([
        SetEnvironmentVariable('ROS_AUTOMATIC_DISCOVERY_RANGE', 'SUBNET'),
        SetEnvironmentVariable('ROS_STATIC_PEERS', static_peers),
        SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', xml_path),
        LogInfo(
            msg=(
                f'[Auto-WiFi-DDS] Connected 26-port Unicast ({matched_local_ip or "auto"} '
                f'<-> {peer_ip}, ROS_DOMAIN_ID={domain_id})'
            )
        ),
    ])
    return out_actions
