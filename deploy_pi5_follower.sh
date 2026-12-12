#!/usr/bin/env bash
# ==============================================================================
# KỊCH BẢN TỰ ĐỘNG ĐỒNG BỘ & NẠP ĐỀ TÀI 2 (BÁM VẬT THỂ KHÔNG TAY MÁY) LÊN PI 5 + ESP32
# Cách chạy trên Laptop:
#   bash ~/mecanum_box_follower_ws/deploy_pi5_follower.sh [IP_PI5] [USER_PI5]
# ==============================================================================
set -eo pipefail

LOCAL_WS="$HOME/mecanum_box_follower_ws"
AUTO_IP=$(python3 "$LOCAL_WS/src/mecanum_description/scripts/find_pi5.py" 2>/dev/null || true)
PI_IP="${1:-${AUTO_IP:-192.168.1.9}}"
PI_USER="${2:-raspberrypi5}"
FW_BUILD_DIR="$LOCAL_WS/esp32_mecanum_firmware/.pio/build/esp32dev"

echo "=================================================================="
echo " [1/4] BIÊN DỊCH FIRMWARE ESP32 ĐỀ TÀI 2 (4 BÁNH MECANUM + STRI-PID)"
echo "=================================================================="
~/.platformio/penv/bin/pio run -d "$LOCAL_WS/esp32_mecanum_firmware"

echo "=================================================================="
echo " [2/4] ĐỒNG BỘ CODE ROS 2 + MODEL YOLO11N (70/15/15) SANG PI 5 ($PI_USER@$PI_IP)"
echo "=================================================================="
ssh -o ConnectTimeout=8 "$PI_USER@$PI_IP" "mkdir -p ~/mecanum_box_follower_ws/src/mecanum_description ~/mecanum_box_follower_ws/esp32_mecanum_firmware ~/esp32_follower_fw"

rsync -avz --delete --exclude='__pycache__' \
  "$LOCAL_WS/src/mecanum_description/" \
  "$PI_USER@$PI_IP:~/mecanum_box_follower_ws/src/mecanum_description/"

rsync -avz --exclude='.pio' \
  "$LOCAL_WS/esp32_mecanum_firmware/" \
  "$PI_USER@$PI_IP:~/mecanum_box_follower_ws/esp32_mecanum_firmware/"

scp "$FW_BUILD_DIR/bootloader.bin" \
    "$FW_BUILD_DIR/partitions.bin" \
    "$FW_BUILD_DIR/firmware.bin" \
    "$HOME/.platformio/packages/framework-arduinoespressif32/tools/partitions/boot_app0.bin" \
    "$PI_USER@$PI_IP:~/esp32_follower_fw/"

echo "=================================================================="
echo " [3/4] BUILD GÓI ROS 2 TRÊN RASPBERRY PI 5"
echo "=================================================================="
ssh "$PI_USER@$PI_IP" "bash -c '
  set -e
  source /opt/ros/jazzy/setup.bash
  cd ~/mecanum_box_follower_ws
  colcon build --packages-select mecanum_description
'"

echo "=================================================================="
echo " [4/4] NẠP FIRMWARE ESP32 QUA USB TRÊN RASPBERRY PI 5"
echo "=================================================================="
ssh "$PI_USER@$PI_IP" 'bash -e -c '\''
  pkill -f "[e]sp32_bridge.py" || true
  pkill -f "[a]stra_box_arm_picker.py" || true
  sleep 0.4
  python3 - << "PYEOF"
import glob, os, subprocess, sys, termios, time, serial

cands = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
esp_port = None
for p in cands:
    try:
        s = serial.Serial()
        s.port = p
        s.baudrate = 115200
        s.timeout = 0.20
        s.dtr = False
        s.rts = False
        s.open()
        time.sleep(0.18)
        data = s.read(128)
        s.close()
        if b"\x54\x2c" in data:
            print(f"  -> Bo qua cong LiDAR LD14: {p}")
            continue
        esp_port = p
        break
    except Exception as e:
        print(f"  -> Thu {p}: {e}")

if not esp_port:
    print("[!] Chua thay ESP32 cam tren USB cua Pi 5!")
    sys.exit(1)

print(f"  -> Phat hien ESP32 tai {esp_port}! Dang nap Firmware De tai 2 (Stribeck 40Hz)...")
fw_dir = os.path.expanduser("~/esp32_follower_fw")
esptool_bin = os.path.expanduser("~/esp32_arm_fw/esptool")
if not os.path.isfile(esptool_bin):
    esptool_bin = "esptool"
cmd = [
    esptool_bin,
    "--chip", "esp32", "--port", esp_port, "--baud", "460800",
    "--before", "default_reset", "--after", "hard_reset", "write_flash", "-z",
    "--flash_mode", "dio", "--flash_freq", "40m", "--flash_size", "4MB",
    "0x1000", os.path.join(fw_dir, "bootloader.bin"),
    "0x8000", os.path.join(fw_dir, "partitions.bin"),
    "0xe000", os.path.join(fw_dir, "boot_app0.bin"),
    "0x10000", os.path.join(fw_dir, "firmware.bin"),
]
subprocess.run(cmd, check=True)
time.sleep(0.25)
wake = serial.Serial()
wake.port = esp_port
wake.baudrate = 115200
wake.timeout = 0.05
wake.dtr = False
wake.rts = False
wake._reset_input_buffer = lambda: None
wake.open()
_a = termios.tcgetattr(wake.fd)
_a[2] &= ~termios.HUPCL
termios.tcsetattr(wake.fd, termios.TCSANOW, _a)
wake.close()
print("  -> [OK] Da nap va khoi dong thanh cong ESP32 De tai 2 tren Pi 5!")
PYEOF
'\'''

echo "=================================================================="
echo " HOÀN TẤT ĐỒNG BỘ & NẠP ĐỀ TÀI 2 (PHƯƠNG ÁN BÁM VẬT THỂ)!"
echo "=================================================================="
