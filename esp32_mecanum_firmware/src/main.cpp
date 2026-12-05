#include <Arduino.h>
#include <Wire.h>
#include <MPU6050_light.h>
#include <driver/gpio.h>
#if __has_include(<driver/pulse_cnt.h>)
  #define USE_NEW_PCNT_API 1
  #include <driver/pulse_cnt.h>
#else
  #define USE_NEW_PCNT_API 0
  #include <ESP32Encoder.h>
#endif
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

#if USE_NEW_PCNT_API
// Trình đọc Encoder Full-Quadrature phần cứng PCNT chuẩn ESP-IDF 5/6 (Arduino-ESP32 3.x/4.x)
// Giữ nguyên chiều đếm +1/-1 và bộ lọc nhiễu 250 chu kỳ APB (~3.1us) giống hệt ESP32Encoder
class QuadPcntEncoder {
 public:
  void attachFullQuad(int pinA, int pinB) {
    pcnt_unit_config_t unit_cfg = {};
    unit_cfg.high_limit = 32766;
    unit_cfg.low_limit = -32766;
    unit_cfg.flags.accum_count = 1;
    if (pcnt_new_unit(&unit_cfg, &unit_) != ESP_OK) return;

    pcnt_glitch_filter_config_t flt_cfg = {};
    flt_cfg.max_glitch_ns = 3125;
    pcnt_unit_set_glitch_filter(unit_, &flt_cfg);

    pcnt_chan_config_t ch_a_cfg = {};
    ch_a_cfg.edge_gpio_num = pinA;
    ch_a_cfg.level_gpio_num = pinB;
    pcnt_new_channel(unit_, &ch_a_cfg, &chan_a_);

    pcnt_chan_config_t ch_b_cfg = {};
    ch_b_cfg.edge_gpio_num = pinB;
    ch_b_cfg.level_gpio_num = pinA;
    pcnt_new_channel(unit_, &ch_b_cfg, &chan_b_);

    pcnt_channel_set_edge_action(
      chan_a_, PCNT_CHANNEL_EDGE_ACTION_DECREASE, PCNT_CHANNEL_EDGE_ACTION_INCREASE);
    pcnt_channel_set_level_action(
      chan_a_, PCNT_CHANNEL_LEVEL_ACTION_INVERSE, PCNT_CHANNEL_LEVEL_ACTION_KEEP);

    pcnt_channel_set_edge_action(
      chan_b_, PCNT_CHANNEL_EDGE_ACTION_DECREASE, PCNT_CHANNEL_EDGE_ACTION_INCREASE);
    pcnt_channel_set_level_action(
      chan_b_, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_INVERSE);

    gpio_pullup_en((gpio_num_t)pinA);
    gpio_pullup_en((gpio_num_t)pinB);

    pcnt_unit_add_watch_point(unit_, 32766);
    pcnt_unit_add_watch_point(unit_, -32766);
    pcnt_unit_enable(unit_);
    pcnt_unit_clear_count(unit_);
    pcnt_unit_start(unit_);
  }

  void clearCount() {
    if (unit_) pcnt_unit_clear_count(unit_);
  }

  int64_t getCount() {
    if (!unit_) return 0;
    int val = 0;
    pcnt_unit_get_count(unit_, &val);
    return (int64_t)val;
  }

 private:
  pcnt_unit_handle_t unit_ = nullptr;
  pcnt_channel_handle_t chan_a_ = nullptr;
  pcnt_channel_handle_t chan_b_ = nullptr;
};
#endif

extern "C" void initVariant() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);
}

// ============================================================================
// FIRMWARE ESP32 ROBOT TỰ HÀNH 4 BÁNH MECANUM + IMU MPU6050 (40 Hz)
// - Đọc 4 kênh Encoder Full-Quadrature bằng phần cứng PCNT (1320 xung/vòng bánh)
// - Điều khiển vòng kín 4 bộ PID vận tốc độc lập qua 4 cầu H BTS7960 (PWM 20kHz)
// - Tích hợp phanh an toàn Watchdog 500ms & xuất dữ liệu Odometry + IMU sang ROS 2
// ============================================================================

MPU6050 mpu(Wire);

#define NUM_WHEELS 4

enum WheelIndex {
  IDX_FL = 0, // Bánh 1: Trái Trước
  IDX_FR = 1, // Bánh 2: Phải Trước
  IDX_RR = 2, // Bánh 3: Phải Sau
  IDX_RL = 3  // Bánh 4: Trái Sau
};

const int encPinA[NUM_WHEELS] = {32, 26, 16, 19};
const int encPinB[NUM_WHEELS] = {33, 25, 17, 18};

const int rpwmPin[NUM_WHEELS] = {2, 13, 22, 4};
const int lpwmPin[NUM_WHEELS] = {15, 14, 23, 5};

const int MOTOR_DIR[NUM_WHEELS] = {1, -1, 1, -1};

const int I2C_SDA_PIN = 21;
const int I2C_SCL_PIN = 27;

const int PWM_FREQ = 20000;
const int PWM_RESOLUTION = 8;

#if USE_NEW_PCNT_API
QuadPcntEncoder encoders[NUM_WHEELS];
#else
ESP32Encoder encoders[NUM_WHEELS];
#endif

const float GEAR_RATIO = 30.0f;
const float PULSES_PER_REV = 11.0f * 4.0f * GEAR_RATIO; // 1320 xung/vòng bánh
const float WHEEL_RADIUS = 0.0485f;
const float WHEEL_DIAMETER = 2.0f * WHEEL_RADIUS;
const float WHEEL_CIRCUMFERENCE = WHEEL_DIAMETER * PI;
const float LX_PLUS_LY = 0.125f + 0.150f;
const float GRAVITY_MSS = 9.80665f;

float Kp = 220.0f, Ki = 850.0f, Kd = 8.0f;

// Giới hạn tốc độ bánh & độ dốc gia tốc đề-pa êm chống trượt con lăn Mecanum 45°
const float MAX_WHEEL_VEL   = 0.28f; // m/s
const float MAX_WHEEL_ACCEL = 0.85f; // m/s^2
const float MAX_WHEEL_DECEL = 1.25f; // m/s^2

int64_t prev_count[NUM_WHEELS] = {0, 0, 0, 0};
float velocity[NUM_WHEELS]     = {0.0f, 0.0f, 0.0f, 0.0f};
float target_vel[NUM_WHEELS]   = {0.0f, 0.0f, 0.0f, 0.0f};
float ramped_vel[NUM_WHEELS]   = {0.0f, 0.0f, 0.0f, 0.0f};

float integral[NUM_WHEELS]     = {0.0f, 0.0f, 0.0f, 0.0f};
float prev_error[NUM_WHEELS]   = {0.0f, 0.0f, 0.0f, 0.0f};

bool mpu_ok = false;
unsigned long prev_pid_time = 0;
unsigned long last_cmd_time = 0;
bool ros_cmd_active = false;

const unsigned long PID_INTERVAL_MS = 25;
const unsigned long CMD_WATCHDOG_MS = 500;

char serial_buf[128];
uint8_t serial_idx = 0;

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
  if (fabsf(setpoint) < 0.001f) {
    integral[i] = 0.0f;
    prev_error[i] = 0.0f;
    return 0;
  }
  if ((setpoint > 0.0f && integral[i] < 0.0f) || (setpoint < 0.0f && integral[i] > 0.0f)) {
    integral[i] = 0.0f;
  }
  float error = setpoint - measured;
  integral[i] = constrain(integral[i] + error * dt_sec, -255.0f / Ki, 255.0f / Ki);
  float derivative = (error - prev_error[i]) / dt_sec;
  prev_error[i] = error;
  return constrain((int)roundf((Kp * error) + (Ki * integral[i]) + (Kd * derivative)), -255, 255);
}

void stopRobot() {
  for (int i = 0; i < NUM_WHEELS; i++) {
    target_vel[i] = 0.0f;
    ramped_vel[i] = 0.0f;
    integral[i] = 0.0f;
    prev_error[i] = 0.0f;
    setMotorPWM(i, 0);
  }
}

void applyBodyTwist(float vx, float vy, float wz) {
  if (fabsf(vx) < 0.001f && fabsf(vy) < 0.001f && fabsf(wz) < 0.001f) {
    for (int i = 0; i < NUM_WHEELS; i++) {
      target_vel[i] = 0.0f;
    }
    return;
  }
  float rot = LX_PLUS_LY * wz;
  float raw_w[NUM_WHEELS];
  raw_w[IDX_FL] = vx - vy - rot;
  raw_w[IDX_FR] = vx + vy + rot;
  raw_w[IDX_RR] = vx - vy + rot;
  raw_w[IDX_RL] = vx + vy - rot;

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

void processSerialLine(char *line) {
  if (line[0] == 'V' && line[1] == ',') {
    float vx = 0.0f, vy = 0.0f, wz = 0.0f;
    if (sscanf(line + 2, "%f,%f,%f", &vx, &vy, &wz) == 3 &&
        isfinite(vx) && isfinite(vy) && isfinite(wz)) {
      applyBodyTwist(vx, vy, wz);
      last_cmd_time = millis();
      ros_cmd_active = true;
    }
  } else if (line[0] == 'R') {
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

  // Khóa ngay lập tức toàn bộ chân PWM cầu H về 0 trước khi khởi tạo Serial/I2C
  // để ngăn xung nhiễu trên các chân strapping (GPIO 2, 5, 15) lúc mới cấp nguồn
#if !USE_NEW_PCNT_API
  ESP32Encoder::useInternalWeakPullResistors = puType::up;
#endif
  for (int i = 0; i < NUM_WHEELS; i++) {
    #if ESP_ARDUINO_VERSION_MAJOR >= 3
      ledcAttach(rpwmPin[i], PWM_FREQ, PWM_RESOLUTION);
      ledcAttach(lpwmPin[i], PWM_FREQ, PWM_RESOLUTION);
    #else
      ledcSetup(i * 2, PWM_FREQ, PWM_RESOLUTION);
      ledcAttachPin(rpwmPin[i], i * 2);
      ledcSetup(i * 2 + 1, PWM_FREQ, PWM_RESOLUTION);
      ledcAttachPin(lpwmPin[i], i * 2 + 1);
    #endif
    encoders[i].attachFullQuad(encPinA[i], encPinB[i]);
    encoders[i].clearCount();
  }
  stopRobot();

  Serial.begin(115200);
  delay(1200);

  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(400000);
  Wire.setTimeOut(20);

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
    float dv_req[NUM_WHEELS];
    float max_ratio = 1.0f;

    // Ramp đồng bộ theo tỷ lệ cả 4 bánh để giữ nguyên hướng tịnh tiến/trượt ngang Mecanum
    for (int i = 0; i < NUM_WHEELS; i++) {
      dv_req[i] = target_vel[i] - ramped_vel[i];
      bool is_acc = (fabsf(target_vel[i]) > fabsf(ramped_vel[i])) &&
                    (target_vel[i] * ramped_vel[i] >= -1e-5f);
      float max_dv = fmaxf(1e-5f, (is_acc ? MAX_WHEEL_ACCEL : MAX_WHEEL_DECEL) * dt_sec);
      float ratio = fabsf(dv_req[i]) / max_dv;
      if (ratio > max_ratio) max_ratio = ratio;
    }

    for (int i = 0; i < NUM_WHEELS; i++) {
      int64_t current_count = encoders[i].getCount();
      int64_t delta_count = current_count - prev_count[i];
      prev_count[i] = current_count;

      float raw_vel = (((float)delta_count / PULSES_PER_REV) * WHEEL_CIRCUMFERENCE) / dt_sec;
      velocity[i] = 0.7f * raw_vel + 0.3f * velocity[i];

      ramped_vel[i] += dv_req[i] / max_ratio;
      if (fabsf(target_vel[i]) < 0.001f && fabsf(ramped_vel[i]) < 0.004f) {
        ramped_vel[i] = 0.0f;
      }

      int pwm = computePID(i, ramped_vel[i], velocity[i], dt_sec);
      setMotorPWM(i, pwm);

      wheel_pos_rad[i] = ((float)current_count / PULSES_PER_REV) * TWO_PI;
    }

    float v_fl = velocity[IDX_FL];
    float v_fr = velocity[IDX_FR];
    float v_rr = velocity[IDX_RR];
    float v_rl = velocity[IDX_RL];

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
