#!/usr/bin/env bash
# One-shot installer & builder for Orbbec Astra Pro 16-bit IR Depth on Raspberry Pi 5 (ROS 2 Jazzy)
set -euo pipefail

WS_DIR="${1:-$HOME/mecanum_box_follower_ws}"
RULES_SRC="$WS_DIR/src/ros2_astra_camera/astra_camera/scripts/56-orbbec-usb.rules"

echo "=== [1/4] Installing Astra Pro OpenNI2 & ROS 2 Jazzy dependencies ==="
sudo apt update
sudo apt install -y \
  libopenni2-dev \
  libuvc-dev \
  libgoogle-glog-dev \
  libgflags-dev \
  libusb-1.0-0-dev \
  libeigen3-dev \
  libmagic-enum-dev \
  v4l-utils \
  ros-jazzy-camera-info-manager \
  ros-jazzy-image-geometry \
  ros-jazzy-image-transport \
  ros-jazzy-image-publisher

echo "=== [2/4] Installing Orbbec USB udev rules (2bc5:0403 IR/Depth & 2bc5:0501 RGB) ==="
if [ -f "$RULES_SRC" ]; then
  sudo cp "$RULES_SRC" /etc/udev/rules.d/56-orbbec-usb.rules
  sudo usermod -aG video,plugdev "$USER" || true
  sudo udevadm control --reload-rules
  sudo udevadm trigger
  echo "Installed /etc/udev/rules.d/56-orbbec-usb.rules"
else
  echo "ERROR: Missing $RULES_SRC (please rsync src/ros2_astra_camera to Pi 5 first!)"
  exit 1
fi

echo "=== [3/4] Building astra_camera_msgs, astra_camera & mecanum_description ==="
set +u
source /opt/ros/jazzy/setup.bash
set -u
cd "$WS_DIR"
MAKEFLAGS="-j2" colcon build --executor sequential \
  --packages-select astra_camera_msgs astra_camera mecanum_description \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF

echo "=== [4/4] Verifying Orbbec Astra Pro USB & ROS 2 install ==="
lsusb | grep -i 2bc5 || echo "Note: Plug Astra Pro USB into Pi 5 USB port before launching."
ls -l "$WS_DIR/install/astra_camera/share/astra_camera/launch/astra_pro.launch.xml"
echo "SUCCESS! Astra Pro 16-bit IR Depth is ready. Run:"
echo "  source ~/mecanum_box_follower_ws/install/setup.bash"
echo "  ros2 launch mecanum_description pi5_astra_stream.launch.py"
