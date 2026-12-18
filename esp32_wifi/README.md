# KENNY ESP32 Wi-Fi API Firmware

Flash `kenny_esp32_wifi.ino` to your ESP32 (Arduino IDE with **ESP32 by Espressif Systems 3.x** board package).

## 1. Configure Wi-Fi
Open `kenny_esp32_wifi.ino` and either:
- **Router Wi-Fi (default)**: Set `WIFI_SSID` and `WIFI_PASS`. Open Serial Monitor at `115200` baud to see the printed `http://<esp32-ip>` URL.
- **Direct Hotspot**: Set `USE_AP_MODE = true`, connect your PC to `KENNY-ESP32` (`kenny1234`), and use `http://192.168.4.1`.

## 2. Connect in Kenny Gesture Lab
1. Open `http://127.0.0.1:8000/`.
2. Enter your ESP32 URL in the **ESP32 Wi-Fi Link** card and click **Ping**.
3. Test the motors with the manual drive buttons, then click **Start camera**.

## Gesture Mapping
| Gesture | ESP32 Command | Robot Action |
| --- | --- | --- |
| `thumbs_up` | `MOVE_FORWARD` | Move forward |
| `open_palm` | `STOP` | Stop immediately |
| `point_left` | `TURN_LEFT` | Turn left |
| `point_right` | `TURN_RIGHT` | Turn right |
| `circle` | `TURN_AROUND` | Spin 180° (`TURN_AROUND_MS`) then stop |
