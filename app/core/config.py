"""Environment-controlled local deployment settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(os.getenv('GESTURE_MODEL', str(ROOT / 'models/gesture_captures_v4/best.pt')))
DEVICE = os.getenv('GESTURE_DEVICE', 'cpu')
MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 16_000_000
METRICS_PATH = ROOT / 'outputs/gesture_captures_v4/test_metrics.json'
CONFIDENCE = .8
SERVO_ENABLED = os.getenv('SERVO_ENABLED', '1').lower() not in {'0', 'false', 'no'}
SERVO_PORT = os.getenv('SERVO_PORT') or None
SERVO_BAUD = int(os.getenv('SERVO_BAUD', '9600'))
SERVO_OPEN_ANGLE = int(os.getenv('SERVO_OPEN_ANGLE', '60'))
SERVO_CLOSE_ANGLE = int(os.getenv('SERVO_CLOSE_ANGLE', '0'))
ESP32_URL = os.getenv('ESP32_URL', 'http://192.168.4.1').strip()
ESP32_TIMEOUT = float(os.getenv('ESP32_TIMEOUT', '1.5'))
ESP32_SPEED = int(os.getenv('ESP32_SPEED', '180'))
ESP32_AUTO_SEND = os.getenv('ESP32_AUTO_SEND', '1').lower() not in {'0', 'false', 'no'}
ESP32_STOP_ON_NO_HAND = os.getenv('ESP32_STOP_ON_NO_HAND', '0').lower() not in {'0', 'false', 'no'}
