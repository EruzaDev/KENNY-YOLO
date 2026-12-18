# KENNY ESP32 Wi-Fi API Firmware

Flash `kenny_esp32_wifi.ino` to your ESP32 (Arduino IDE with **ESP32 by Espressif Systems 3.x** board package).

## 1. Wi-Fi Hotspot (Default — No Router Needed)
Out of the box (`USE_AP_MODE = true`), the ESP32 creates its own Wi-Fi network:
- **Wi-Fi SSID**: `KENNY-ESP32`
- **Password**: `kenny1234`
- **API URL**: `http://192.168.4.1`

Connect your phone to `KENNY-ESP32` (tap **"Keep Wi-Fi connected"** if Android warns that the network has no internet), open **Kenny Camera**, and tap **Ping**.
*(To join an existing Wi-Fi router instead, set `USE_AP_MODE = false` and fill in `WIFI_SSID` / `WIFI_PASS`.)*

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
