"""Load and verify the actual trained checkpoint and optional Arduino servo for either ASGI entrypoint."""
import asyncio
import logging
from contextlib import asynccontextmanager
from app.core.config import (
    MODEL_PATH,
    DEVICE,
    SERVO_ENABLED,
    SERVO_PORT,
    SERVO_BAUD,
    SERVO_OPEN_ANGLE,
    SERVO_CLOSE_ANGLE,
    ESP32_URL,
    ESP32_TIMEOUT,
    ESP32_SPEED,
    ESP32_AUTO_SEND,
    ESP32_STOP_ON_NO_HAND,
)
from app.services.detector import Detector
from app.services.esp32_wifi import Esp32WifiClient
from arduino_servo.gesture_servo import GestureServoMapper, ServoController


@asynccontextmanager
async def lifespan(application):
    logger = logging.getLogger(__name__)
    detector = Detector(MODEL_PATH, DEVICE)
    try:
        detector.load()
    except Exception as exc:
        detector.error = str(exc)
        logger.exception('Model startup failed')
    application.state.detector = detector
    application.state.inference_gate = asyncio.Semaphore(1)

    servo = None
    mapper = GestureServoMapper(open_angle=SERVO_OPEN_ANGLE, close_angle=SERVO_CLOSE_ANGLE)
    if SERVO_ENABLED:
        candidate = ServoController(port=SERVO_PORT, baud=SERVO_BAUD)
        try:
            candidate.connect()
            candidate.set_angle(SERVO_CLOSE_ANGLE, force=True)
            servo = candidate
        except Exception as exc:
            logger.warning('Arduino servo unavailable (%s); continuing without hardware output.', exc)
    application.state.servo = servo
    application.state.servo_mapper = mapper
    application.state.esp32 = Esp32WifiClient(
        base_url=ESP32_URL,
        timeout=ESP32_TIMEOUT,
        speed=ESP32_SPEED,
        auto_send=ESP32_AUTO_SEND,
        stop_on_no_hand=ESP32_STOP_ON_NO_HAND,
    )
    try:
        yield
    finally:
        try:
            if application.state.esp32.connected and application.state.esp32.last_command != 'STOP':
                application.state.esp32.send_command('STOP', gesture='shutdown', force=True)
        except Exception:
            pass
        if servo is not None:
            try:
                servo.set_angle(SERVO_CLOSE_ANGLE)
            finally:
                servo.close()

