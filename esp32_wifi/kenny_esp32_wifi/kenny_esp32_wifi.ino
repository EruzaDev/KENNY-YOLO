/*
 * KENNY Gesture Robot — ESP32 Wi-Fi HTTP API Firmware
 * Target: ESP32-WROOM-32 (Arduino-ESP32 3.x) + L298N Dual Motor Driver
 *
 * Gesture -> Command mapping (sent by KENNY-YOLO web app):
 *   thumbs_up   -> MOVE_FORWARD  (both motors forward)
 *   open_palm   -> STOP          (stop motors immediately)
 *   point_left  -> TURN_LEFT     (pivot left)
 *   point_right -> TURN_RIGHT    (pivot right)
 *   circle      -> TURN_AROUND   (spin 180 deg in place for TURN_AROUND_MS, then stop)
 *
 * HTTP Endpoints:
 *   GET  /health       -> JSON status & Wi-Fi RSSI
 *   POST /api/command  -> JSON body {"command":"MOVE_FORWARD","speed":180,"gesture":"thumbs_up","seq":1}
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>

// ---------------- Wi-Fi Configuration ----------------
// Default: ESP32 creates its own Wi-Fi network ("KENNY-ESP32" / "kenny1234")
// at http://192.168.4.1. Set USE_AP_MODE = false to join a router instead.
constexpr bool USE_AP_MODE = true;
const char* WIFI_SSID = "YOUR_WIFI_SSID";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";

const char* AP_SSID = "KENNY-ESP32";
const char* AP_PASS = "kenny1234";

// ---------------- L298N Motor Pinout (Verified Kenny Wiring) ----------------
// Left motor (Channel A)
constexpr uint8_t PIN_ENA = 32;
constexpr uint8_t PIN_IN1 = 23;
constexpr uint8_t PIN_IN2 = 13;

// Right motor (Channel B)
constexpr uint8_t PIN_ENB = 27;
constexpr uint8_t PIN_IN3 = 19;
constexpr uint8_t PIN_IN4 = 4;

// Set true if a motor spins backward when commanded forward
constexpr bool INVERT_LEFT_MOTOR  = false;
constexpr bool INVERT_RIGHT_MOTOR = false;

// ---------------- Tuning & Safety ----------------
constexpr uint32_t PWM_FREQ_HZ       = 20000;
constexpr uint8_t  PWM_RES_BITS      = 8;
constexpr float    TURN_OUTER_SCALE  = 0.55f; // Slow outer wheel speed during gentle left/right turn
constexpr int      TURN_OUTER_MIN    = 85;    // Minimum PWM so motors roll smoothly without stalling
constexpr int      TURN_OUTER_MAX    = 130;   // Cap turn speed so left/right steering stays slow
constexpr int      TURN_INNER_PWM    = 0;     // 0 = gentle forward arc; raise (e.g. 70) for a wider arc
constexpr uint32_t TURN_AROUND_MS    = 900;   // Tune for a 180-degree spin on your floor

WebServer server(80);

String currentCommand = "STOP";
int currentLeftSpeed = 0;
int currentRightSpeed = 0;
int currentLeftPwm = 0;
int currentRightPwm = 0;
uint32_t lastCommandMs = 0;
uint32_t turnAroundStopAtMs = 0;

void driveMotor(uint8_t pinEn, uint8_t pinInA, uint8_t pinInB, int pwm, bool invert) {
  if (pwm == 0) {
    ledcWrite(pinEn, 0);
    digitalWrite(pinInA, LOW);
    digitalWrite(pinInB, LOW);
    return;
  }
  bool forward = pwm > 0;
  if (invert) forward = !forward;
  int duty = constrain(abs(pwm), 0, 255);
  digitalWrite(pinInA, forward ? HIGH : LOW);
  digitalWrite(pinInB, forward ? LOW : HIGH);
  ledcWrite(pinEn, static_cast<uint32_t>(duty));
}

void setMotors(int leftPwm, int rightPwm) {
  currentLeftPwm = constrain(leftPwm, -255, 255);
  currentRightPwm = constrain(rightPwm, -255, 255);
  driveMotor(PIN_ENA, PIN_IN1, PIN_IN2, currentLeftPwm, INVERT_LEFT_MOTOR);
  driveMotor(PIN_ENB, PIN_IN3, PIN_IN4, currentRightPwm, INVERT_RIGHT_MOTOR);
}

void stopMotors() {
  currentCommand = "STOP";
  turnAroundStopAtMs = 0;
  setMotors(0, 0);
}

bool applyCommand(const String& cmd, int leftSpeed, int rightSpeed, int rawLeftPwm, int rawRightPwm) {
  currentLeftSpeed = constrain(leftSpeed, 0, 255);
  currentRightSpeed = constrain(rightSpeed, 0, 255);
  lastCommandMs = millis();
  turnAroundStopAtMs = 0;

  if (cmd == "STOP") {
    stopMotors();
    return true;
  }
  if (cmd == "SET_PWM") {
    currentCommand = cmd;
    setMotors(constrain(rawLeftPwm, -255, 255), constrain(rawRightPwm, -255, 255));
    return true;
  }
  if (cmd == "MOVE_FORWARD") {
    currentCommand = cmd;
    setMotors(currentLeftSpeed, currentRightSpeed);
    return true;
  }
  if (cmd == "TURN_LEFT") {
    currentCommand = cmd;
    int outer = currentRightSpeed == 0 ? 0 : constrain(static_cast<int>(currentRightSpeed * TURN_OUTER_SCALE), TURN_OUTER_MIN, TURN_OUTER_MAX);
    // Gentle slow car-like left turn: right wheel moves forward slowly, left wheel holds/slows
    setMotors(TURN_INNER_PWM, outer);
    return true;
  }
  if (cmd == "TURN_RIGHT") {
    currentCommand = cmd;
    int outer = currentLeftSpeed == 0 ? 0 : constrain(static_cast<int>(currentLeftSpeed * TURN_OUTER_SCALE), TURN_OUTER_MIN, TURN_OUTER_MAX);
    // Gentle slow car-like right turn: left wheel moves forward slowly, right wheel holds/slows
    setMotors(outer, TURN_INNER_PWM);
    return true;
  }
  if (cmd == "TURN_AROUND") {
    currentCommand = cmd;
    setMotors(currentLeftSpeed, -currentRightSpeed);
    turnAroundStopAtMs = millis() + TURN_AROUND_MS;
    return true;
  }
  return false;
}

// Lightweight JSON string/int extractors (no external JSON library required)
String extractJsonString(const String& body, const String& key) {
  String pattern = "\"" + key + "\"";
  int keyIdx = body.indexOf(pattern);
  if (keyIdx < 0) return "";
  int colonIdx = body.indexOf(':', keyIdx + pattern.length());
  if (colonIdx < 0) return "";
  int firstQuote = body.indexOf('"', colonIdx + 1);
  if (firstQuote < 0) return "";
  int secondQuote = body.indexOf('"', firstQuote + 1);
  if (secondQuote < 0) return "";
  return body.substring(firstQuote + 1, secondQuote);
}

int extractJsonInt(const String& body, const String& key, int fallback) {
  String pattern = "\"" + key + "\"";
  int keyIdx = body.indexOf(pattern);
  if (keyIdx < 0) return fallback;
  int colonIdx = body.indexOf(':', keyIdx + pattern.length());
  if (colonIdx < 0) return fallback;
  int i = colonIdx + 1;
  while (i < static_cast<int>(body.length()) && (body[i] == ' ' || body[i] == '\t')) i++;
  String digits;
  while (i < static_cast<int>(body.length()) && (isDigit(body[i]) || body[i] == '-')) {
    digits += body[i++];
  }
  return digits.length() > 0 ? digits.toInt() : fallback;
}

void sendCorsHeaders() {
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.sendHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  server.sendHeader("Access-Control-Allow-Headers", "Content-Type");
}

void handleHealth() {
  sendCorsHeaders();
  String json = "{\"ok\":true,\"device\":\"KENNY-ESP32\",\"command\":\"" + currentCommand +
                "\",\"left_pwm\":" + String(currentLeftPwm) +
                ",\"right_pwm\":" + String(currentRightPwm) +
                ",\"left_speed\":" + String(currentLeftSpeed) +
                ",\"right_speed\":" + String(currentRightSpeed) +
                ",\"rssi\":" + String(WiFi.RSSI()) +
                ",\"uptime_ms\":" + String(millis()) + "}";
  server.send(200, "application/json", json);
}

void handleCommand() {
  sendCorsHeaders();
  String body = server.arg("plain");
  String cmd = extractJsonString(body, "command");
  cmd.toUpperCase();
  int fallbackSpeed = extractJsonInt(body, "speed", -999);
  int leftSpeed = extractJsonInt(body, "left_pwm", fallbackSpeed != -999 ? fallbackSpeed : currentLeftSpeed);
  int rightSpeed = extractJsonInt(body, "right_pwm", fallbackSpeed != -999 ? fallbackSpeed : currentRightSpeed);
  int rawLeft = extractJsonInt(body, "left_pwm", 0);
  int rawRight = extractJsonInt(body, "right_pwm", 0);

  if (!applyCommand(cmd, leftSpeed, rightSpeed, rawLeft, rawRight)) {
    server.send(400, "application/json", "{\"ok\":false,\"error\":\"Unsupported command\"}");
    return;
  }

  Serial.printf("[CMD] %s (L=%d R=%d)\n", currentCommand.c_str(), currentLeftPwm, currentRightPwm);
  String ack = "{\"ok\":true,\"command\":\"" + currentCommand +
               "\",\"left_pwm\":" + String(currentLeftPwm) +
               ",\"right_pwm\":" + String(currentRightPwm) + "}";
  server.send(200, "application/json", ack);
}

void handleOptions() {
  sendCorsHeaders();
  server.send(204);
}

void setup() {
  // Force all L298N pins LOW / 0 PWM immediately on boot before Serial or Wi-Fi init
  const uint8_t motorPins[] = {PIN_ENA, PIN_ENB, PIN_IN1, PIN_IN2, PIN_IN3, PIN_IN4};
  for (uint8_t p : motorPins) {
    digitalWrite(p, LOW);
    pinMode(p, OUTPUT);
    digitalWrite(p, LOW);
  }
  ledcAttach(PIN_ENA, PWM_FREQ_HZ, PWM_RES_BITS);
  ledcAttach(PIN_ENB, PWM_FREQ_HZ, PWM_RES_BITS);
  ledcWrite(PIN_ENA, 0);
  ledcWrite(PIN_ENB, 0);
  stopMotors();

  Serial.begin(115200);

  if (USE_AP_MODE) {
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASS);
    Serial.printf("AP Mode ready. SSID=%s IP=%s\n", AP_SSID, WiFi.softAPIP().toString().c_str());
  } else {
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    Serial.printf("Connecting to %s", WIFI_SSID);
    while (WiFi.status() != WL_CONNECTED) {
      delay(400);
      Serial.print(".");
    }
    Serial.printf("\nConnected! ESP32 URL: http://%s\n", WiFi.localIP().toString().c_str());
  }

  server.on("/health", HTTP_GET, handleHealth);
  server.on("/api/command", HTTP_POST, handleCommand);
  server.on("/api/command", HTTP_OPTIONS, handleOptions);
  server.begin();
  Serial.println("KENNY ESP32 Wi-Fi API server started on port 80.");
}

void loop() {
  server.handleClient();

  // Only TURN_AROUND auto-stops after completing 180 degrees;
  // MOVE_FORWARD, TURN_LEFT, and TURN_RIGHT run continuously until STOP.
  uint32_t now = millis();
  if (turnAroundStopAtMs > 0 && now >= turnAroundStopAtMs) {
    Serial.println("[CMD] TURN_AROUND complete -> STOP");
    stopMotors();
  }
}
