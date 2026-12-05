#!/usr/bin/env bash
# ==============================================================================
# CẤU HÌNH UDEV ESP32 (Laptop & Pi 5) + SỬA LỖI AMD xHCI (CHỈ DÀNH CHO LAPTOP)
# - Trên Raspberry Pi 5 hoặc máy Linux bất kỳ (chỉ cài luật udev /dev/esp32):
#     sudo bash /home/huyqn/mecanum_box_follower_ws/fix_usb_triet_de.sh --udev-only
# - Trên Laptop Lenovo IdeaPad Gaming 3 15ACH6 (Ubuntu 24.04 + AMD Renoir/Cezanne):
#     sudo bash /home/huyqn/mecanum_box_follower_ws/fix_usb_triet_de.sh
# ==============================================================================
set -euo pipefail

SCRIPT_PATH="$(readlink -f "$0")"
UDEV_ONLY=0
if [ "${1:-}" = "--udev-only" ]; then
    UDEV_ONLY=1
fi

if [ "$(id -u)" -ne 0 ]; then
    echo "❌ Vui lòng chạy bằng quyền sudo:"
    echo "   sudo bash ${SCRIPT_PATH} ${1:-}"
    exit 1
fi

install_esp32_udev() {
    echo "======================================================================"
    echo "🔧 Gỡ brltty & cấu hình udev chặn ModemManager chọc phá ESP32..."
    echo "======================================================================"
    if dpkg -l brltty 2>/dev/null | grep -q '^ii'; then
        DEBIAN_FRONTEND=noninteractive apt-get remove -y brltty >/dev/null 2>&1 || true
        echo "   ✔ Đã gỡ bỏ gói brltty gây xung đột CP2102."
    fi

    cat <<'EOF' > /etc/udev/rules.d/99-esp32-robot.rules
# Chặn ModemManager quét nhầm ESP32 / Arduino khi rút cắm nóng & tạo /dev/esp32
SUBSYSTEM=="usb", ATTRS{idVendor}=="10c4", ATTRS{idProduct}=="ea60", ENV{ID_MM_DEVICE_IGNORE}="1", ENV{ID_MM_PORT_IGNORE}="1", MODE="0666"
SUBSYSTEM=="tty", ATTRS{idVendor}=="10c4", ATTRS{idProduct}=="ea60", ENV{ID_MM_DEVICE_IGNORE}="1", ENV{ID_MM_PORT_IGNORE}="1", MODE="0666", SYMLINK+="esp32"
SUBSYSTEM=="usb", ATTRS{idVendor}=="1a86", ENV{ID_MM_DEVICE_IGNORE}="1", ENV{ID_MM_PORT_IGNORE}="1", MODE="0666"
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ENV{ID_MM_DEVICE_IGNORE}="1", ENV{ID_MM_PORT_IGNORE}="1", MODE="0666"
SUBSYSTEM=="usb", ATTRS{idVendor}=="303a", ENV{ID_MM_DEVICE_IGNORE}="1", ENV{ID_MM_PORT_IGNORE}="1", MODE="0666"
SUBSYSTEM=="tty", ATTRS{idVendor}=="303a", ENV{ID_MM_DEVICE_IGNORE}="1", ENV{ID_MM_PORT_IGNORE}="1", MODE="0666"
EOF

    udevadm control --reload-rules
    udevadm trigger --subsystem-match=usb --subsystem-match=tty || true
    echo "   ✔ Đã nạp luật udev /etc/udev/rules.d/99-esp32-robot.rules."
}

if [ "$UDEV_ONLY" -eq 1 ] || [ "$(uname -m)" != "x86_64" ] || [ ! -d /sys/bus/pci/devices/0000:05:00.3 ]; then
    if [ "$UDEV_ONLY" -eq 0 ]; then
        echo "ℹ️ Không phát hiện cấu hình AMD xHCI 0000:05:00.3 (ví dụ đang chạy trên Raspberry Pi 5)."
        echo "   -> Tự động chuyển sang chế độ an toàn --udev-only (KHÔNG đụng PCI/GRUB)!"
    fi
    install_esp32_udev
    ls -la /dev/ttyUSB* /dev/esp32 /dev/serial/by-id/* 2>/dev/null || echo "ℹ️ Hiện ESP32 chưa cắm hoặc hãy cắm lại dây USB ESP32."
    exit 0
fi

echo "======================================================================"
echo "🔧 [1/5] Bật chế độ nhận diện USB cổ điển chống treo AMD xHCI ngay lập tức..."
echo "======================================================================"
echo Y > /sys/module/usbcore/parameters/old_scheme_first
echo -1 > /sys/module/usbcore/parameters/autosuspend
for bdf in 0000:05:00.3 0000:05:00.4; do
    if [ -f "/sys/bus/pci/devices/$bdf/power/control" ]; then
        echo on > "/sys/bus/pci/devices/$bdf/power/control" || true
    fi
done
echo "   ✔ Đã bật old_scheme_first=Y và tắt autosuspend ngay trong nhân đang chạy."

echo "======================================================================"
echo "🔧 [2/5] Hồi sinh ngay lập tức chip USB 0000:05:00.3 (ESP32 + Bluetooth + Webcam)..."
echo "======================================================================"
if [ -e /sys/bus/pci/drivers/xhci_hcd/0000:05:00.3 ]; then
    echo -n "0000:05:00.3" > /sys/bus/pci/drivers/xhci_hcd/unbind || true
    sleep 0.7
fi
echo -n "0000:05:00.3" > /sys/bus/pci/drivers/xhci_hcd/bind
sleep 1.2
systemctl restart bluetooth.service || true
echo "   ✔ Đã khôi phục nhánh USB 0000:05:00.3 và khởi động lại Bluetooth!"

install_esp32_udev

echo "======================================================================"
echo "🔧 [4/5] Cài đặt dịch vụ Tự Động Hồi Sinh USB ngầm (amd-xhci-autoheal)..."
echo "======================================================================"
cat <<'EOF' > /usr/local/sbin/amd-xhci-autoheal.sh
#!/usr/bin/env bash
# Dịch vụ tự động phát hiện và hồi sinh tức thì trong 1.5 giây nếu chip USB AMD
# Renoir/Cezanne (0000:05:00.3 / 0000:05:00.4) bị treo 'HC died' do lỏng cáp / xung nguồn.
set -u

recover_xhci() {
    local bdf="$1"
    logger -t amd-xhci-autoheal "Phát hiện bộ điều khiển USB $bdf bị sập (HC died) -> Đang tự động hồi sinh..."
    sleep 0.5
    if [ -e "/sys/bus/pci/drivers/xhci_hcd/$bdf" ]; then
        echo -n "$bdf" > /sys/bus/pci/drivers/xhci_hcd/unbind 2>/dev/null || true
        sleep 0.6
    fi
    echo -n "$bdf" > /sys/bus/pci/drivers/xhci_hcd/bind 2>/dev/null || true
    if [ -f "/sys/bus/pci/devices/$bdf/power/control" ]; then
        echo on > "/sys/bus/pci/devices/$bdf/power/control" 2>/dev/null || true
    fi
    sleep 1.0
    if [ "$bdf" = "0000:05:00.3" ]; then
        systemctl restart bluetooth.service 2>/dev/null || true
    fi
    logger -t amd-xhci-autoheal "Đã hồi sinh thành công bộ điều khiển USB $bdf!"
}

# Kiểm tra ngay lúc mới khởi động dịch vụ xem nhánh 0000:05:00.3 có đang chết sẵn không
if ! lsusb | grep -qE "0489:e0cd|13d3:56ff"; then
    recover_xhci "0000:05:00.3"
fi

declare -A last_recover_ts
while IFS= read -r line; do
    if [[ "$line" =~ xhci_hcd[[:space:]]+(0000:[0-9a-fA-F:\.]+):[[:space:]]+HC[[:space:]]+died ]]; then
        bdf="${BASH_REMATCH[1]}"
        now="$(date +%s)"
        prev="${last_recover_ts[$bdf]:-0}"
        if (( now - prev >= 8 )); then
            last_recover_ts["$bdf"]="$now"
            recover_xhci "$bdf"
        fi
    fi
done < <(journalctl -k -f -n 0 --no-pager)
EOF

chmod 755 /usr/local/sbin/amd-xhci-autoheal.sh

cat <<'EOF' > /etc/systemd/system/amd-xhci-autoheal.service
[Unit]
Description=Auto-recover AMD Renoir/Cezanne xHCI USB Controller on HC died
After=systemd-journald.service

[Service]
Type=simple
ExecStart=/usr/local/sbin/amd-xhci-autoheal.sh
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now amd-xhci-autoheal.service
echo "   ✔ Dịch vụ amd-xhci-autoheal.service đang chạy ngầm bảo vệ 24/7!"

echo "======================================================================"
echo "🔧 [5/5] Lưu cấu hình chống treo USB vĩnh viễn vào GRUB cho mọi lần bật máy sau..."
echo "======================================================================"
cat <<'EOF' > /etc/modprobe.d/99-amd-usb-stability.conf
options btusb enable_autosuspend=0
EOF

GRUB_FILE="/etc/default/grub"
cp "$GRUB_FILE" "${GRUB_FILE}.bak_usb_fix"
python3 - <<'PYEOF'
with open("/etc/default/grub", "r", encoding="utf-8") as f:
    lines = f.readlines()

needed = [
    "usbcore.old_scheme_first=1",
    "usbcore.autosuspend=-1",
    "btusb.enable_autosuspend=0",
]

new_lines = []
for line in lines:
    if line.startswith("GRUB_CMDLINE_LINUX_DEFAULT="):
        quote = '"' if '"' in line else "'"
        val = line.split("=", 1)[1].strip().strip('"').strip("'")
        tokens = val.split()
        for param in needed:
            key = param.split("=")[0]
            tokens = [t for t in tokens if not t.startswith(key + "=")]
            tokens.append(param)
        line = f'GRUB_CMDLINE_LINUX_DEFAULT={quote}{" ".join(tokens)}{quote}\n'
    new_lines.append(line)

with open("/etc/default/grub", "w", encoding="utf-8") as f:
    f.writelines(new_lines)
PYEOF

update-grub >/dev/null 2>&1
echo "   ✔ Đã cập nhật GRUB: $(grep '^GRUB_CMDLINE_LINUX_DEFAULT=' /etc/default/grub)"

echo ""
echo "======================================================================"
echo "✅ HOÀN TẤT 100%! KIỂM TRA TRẠNG THÁI THIẾT BỊ HIỆN TẠI:"
echo "======================================================================"
lsusb
echo "----------------------------------------------------------------------"
ls -la /dev/ttyUSB* /dev/esp32 /dev/serial/by-id/* 2>/dev/null || echo "ℹ️ Hiện ESP32 chưa cắm hoặc hãy cắm lại dây USB ESP32."
echo "----------------------------------------------------------------------"
systemctl is-active amd-xhci-autoheal.service && echo "🛡️ Bảo vệ tự hồi sinh USB (amd-xhci-autoheal): ĐANG HOẠT ĐỘNG"
echo "======================================================================"
