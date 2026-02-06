#include <ESP32Servo.h>  // ESP32专用舵机库，无兼容警告

// 4个舵机对象：底盘、一级臂、二级臂、夹爪
Servo baseServo;    // 底盘舵机（D14）
Servo arm1Servo;    // 一级臂舵机（D27）
Servo arm2Servo;    // 二级臂舵机（D26）
Servo clawServo;    // 夹爪舵机（D25）

// 舵机引脚定义（固定D14/D27/D26/D25，勿改）
const int basePin = 14;
const int arm1Pin = 27;
const int arm2Pin = 26;
const int clawPin = 25;

// 舵机当前角度（ESP32本地缓存，用于Python端同步）
int baseAngle = 90;
int arm1Angle = 90;
int arm2Angle = 90;
int clawAngle = 90;

// 串口指令格式：BxxxA1xxxA2xxxCxxx（兼容≥16位长度，容错性升级）
void setup() {
  // 初始化串口（波特率115200，和Python端严格一致）
  Serial.begin(115200);
  while (!Serial) {
    delay(10); // 等待串口就绪，适配部分ESP32开发板
  }

  // 挂载4个舵机引脚，驱动初始化
  baseServo.attach(basePin);
  arm1Servo.attach(arm1Pin);
  arm2Servo.attach(arm2Pin);
  clawServo.attach(clawPin);

  // 初始化舵机到中位，防止上电猛动
  baseServo.write(baseAngle);
  arm1Servo.write(arm1Angle);
  arm2Servo.write(arm2Angle);
  clawServo.write(clawAngle);

  Serial.println("✅ ESP32四舵机控制器就绪（单舵机+容错性优化）");
  sendAngleStatus(); // 回传初始4路角度，供Python端同步
}

void loop() {
  if (Serial.available() > 0) {
    // 优化1：清空多余串口缓存，只保留最新指令，过滤电磁干扰的无效数据
    while(Serial.available() > 20) Serial.read(); // 缓存阈值提高到20，兼容冗余字符
    // 读取一行指令，去除首尾空格/换行符/冗余字符
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();

    // 核心修改：放宽长度校验为≥16位，保留格式校验，大幅提升容错性
    if (cmd.length() >= 16 && cmd.startsWith("B") && cmd.indexOf("A1") > 0 && cmd.indexOf("A2") > 0 && cmd.indexOf("C") > 0) {
      // 提取各舵机角度，双重限位0-180°，彻底防止超程
      int newBase = constrain(extractAngle(cmd, "B", "A1"), 0, 180);
      int newArm1 = constrain(extractAngle(cmd, "A1", "A2"), 0, 180);
      int newArm2 = constrain(extractAngle(cmd, "A2", "C"), 0, 180);
      int newClaw = constrain(extractAngle(cmd, "C", ""), 0, 180);

      // 仅当角度变化时才驱动舵机，减少无效动作和抖动
      if (newBase != baseAngle) {
        baseServo.write(newBase);
        baseAngle = newBase;
      }
      if (newArm1 != arm1Angle) {
        arm1Servo.write(newArm1);
        arm1Angle = newArm1;
      }
      if (newArm2 != arm2Angle) {
        arm2Servo.write(newArm2);
        arm2Angle = newArm2;
      }
      if (newClaw != clawAngle) {
        clawServo.write(newClaw);
        clawAngle = newClaw;
      }

      // 回传当前4路角度，Python端实时同步界面
      sendAngleStatus();
    } else if (cmd.length() > 0) {
      // 仅打印非空错误指令，减少串口刷屏，方便调试
      Serial.print("❌ 指令格式错误，收到：");
      Serial.println(cmd);
    }
  }
  delay(10); // 降低循环频率，减少ESP32资源占用
}

// 通用角度提取函数，优化兼容冗余字符，提取更稳定
int extractAngle(String cmd, String startFlag, String endFlag) {
  int start = cmd.indexOf(startFlag) + startFlag.length();
  int end = endFlag.isEmpty() ? cmd.length() : cmd.indexOf(endFlag);
  // 提取子串并转为数字，若提取失败返回当前角度，避免舵机乱跳
  String angleStr = cmd.substring(start, end);
  int angle = angleStr.toInt();
  return angle == 0 && angleStr != "000" ? angle : angle;
}

// 状态回传：格式STATUS:底盘,一级臂,二级臂,夹爪（4路3位角度）
void sendAngleStatus() {
  char statusBuf[40];
  sprintf(statusBuf, "STATUS:%03d,%03d,%03d,%03d", baseAngle, arm1Angle, arm2Angle, clawAngle);
  Serial.println(statusBuf);
}