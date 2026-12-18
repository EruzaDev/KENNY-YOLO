"""Wi-Fi HTTP client for dispatching gesture commands to the KENNY ESP32."""
from collections import deque
from datetime import datetime, timezone
import json
import threading
import time
import urllib.error
import urllib.request

from app.core.gestures import GESTURE_COMMANDS

VALID_COMMANDS = frozenset({'MOVE_FORWARD', 'TURN_LEFT', 'TURN_RIGHT', 'TURN_AROUND', 'STOP'})


def _normalize_url(url: str) -> str:
    cleaned = (url or '').strip().rstrip('/')
    if not cleaned:
        return ''
    if not cleaned.startswith(('http://', 'https://')):
        cleaned = f'http://{cleaned}'
    return cleaned


class Esp32WifiClient:
    """Thread-safe HTTP controller for an ESP32 robot over Wi-Fi."""

    def __init__(self, base_url: str = 'http://192.168.4.1', timeout: float = 1.5,
                 speed: int = 180, auto_send: bool = True, stop_on_no_hand: bool = True):
        self._lock = threading.Lock()
        self.base_url = _normalize_url(base_url)
        self.timeout = max(0.3, float(timeout))
        self.speed = max(60, min(255, int(speed)))
        self.auto_send = bool(auto_send)
        self.stop_on_no_hand = bool(stop_on_no_hand)

        self.connected = False
        self.seq = 0
        self.last_command = None
        self.last_gesture = None
        self.last_ack = None
        self.last_error = None
        self.last_latency_ms = None
        self.last_sent_at = 0.0
        self.log = deque(maxlen=20)

    def _record(self, event: str, detail: str, ok: bool = True):
        stamp = datetime.now(timezone.utc).strftime('%H:%M:%S')
        self.log.appendleft({'time': stamp, 'event': event, 'detail': detail, 'ok': ok})

    def configure(self, base_url: str | None = None, speed: int | None = None,
                  auto_send: bool | None = None, stop_on_no_hand: bool | None = None) -> dict:
        with self._lock:
            if base_url is not None:
                normalized = _normalize_url(base_url)
                if normalized != self.base_url:
                    self.base_url = normalized
                    self.connected = False
                    self.last_error = None
            if speed is not None:
                self.speed = max(60, min(255, int(speed)))
            if auto_send is not None:
                self.auto_send = bool(auto_send)
            if stop_on_no_hand is not None:
                self.stop_on_no_hand = bool(stop_on_no_hand)
        return self.status()

    def status(self, command_sent: str | None = None) -> dict:
        with self._lock:
            return {
                'url': self.base_url,
                'connected': self.connected,
                'auto_send': self.auto_send,
                'stop_on_no_hand': self.stop_on_no_hand,
                'speed': self.speed,
                'command_sent': command_sent,
                'last_command': self.last_command,
                'last_gesture': self.last_gesture,
                'last_ack': self.last_ack,
                'last_error': self.last_error,
                'latency_ms': self.last_latency_ms,
                'log': list(self.log),
            }

    def ping(self) -> dict:
        with self._lock:
            url = self.base_url
            timeout = self.timeout
        if not url:
            with self._lock:
                self.connected = False
                self.last_error = 'ESP32 URL is empty'
            return self.status()

        started = time.perf_counter()
        req = urllib.request.Request(f'{url}/health', method='GET',
                                     headers={'Accept': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode('utf-8', errors='replace').strip()
                latency = round((time.perf_counter() - started) * 1000, 1)
                with self._lock:
                    self.connected = True
                    self.last_error = None
                    self.last_ack = body or f'HTTP {resp.status}'
                    self.last_latency_ms = latency
                    self._record('PING', f'Online ({latency} ms)', ok=True)
        except Exception as exc:
            latency = round((time.perf_counter() - started) * 1000, 1)
            with self._lock:
                self.connected = False
                self.last_error = str(exc)
                self.last_latency_ms = latency
                self._record('PING', f'Unreachable: {exc}', ok=False)
        return self.status()

    def send_command(self, command: str, gesture: str | None = None,
                     force: bool = False, min_interval_s: float = 0.25) -> tuple[bool, dict]:
        if command not in VALID_COMMANDS:
            raise ValueError(f'Unsupported ESP32 command: {command}')

        now = time.monotonic()
        with self._lock:
            url = self.base_url
            timeout = self.timeout
            speed = self.speed
            if not url:
                self.connected = False
                self.last_error = 'ESP32 URL is not configured'
                return False, self.status()
            # Deduplicate identical commands unless forced (e.g., manual button or E-STOP)
            if not force and command == self.last_command and (now - self.last_sent_at) < 1.5:
                return False, self.status()
            if not force and command != 'STOP' and (now - self.last_sent_at) < min_interval_s:
                return False, self.status()
            self.seq += 1
            seq = self.seq

        payload = json.dumps({
            'command': command,
            'gesture': gesture or 'manual',
            'speed': 0 if command == 'STOP' else speed,
            'seq': seq,
        }).encode('utf-8')
        req = urllib.request.Request(
            f'{url}/api/command',
            data=payload,
            method='POST',
            headers={'Content-Type': 'application/json', 'Accept': 'application/json'},
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode('utf-8', errors='replace').strip()
                latency = round((time.perf_counter() - started) * 1000, 1)
                with self._lock:
                    self.connected = True
                    self.last_command = command
                    self.last_gesture = gesture or 'manual'
                    self.last_ack = body or f'HTTP {resp.status}'
                    self.last_error = None
                    self.last_latency_ms = latency
                    self.last_sent_at = time.monotonic()
                    self._record(command, f'OK ({latency} ms) · {self.last_gesture}', ok=True)
                return True, self.status(command_sent=command)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            latency = round((time.perf_counter() - started) * 1000, 1)
            with self._lock:
                self.connected = False
                self.last_error = str(exc)
                self.last_latency_ms = latency
                self.last_sent_at = time.monotonic()
                self._record(command, f'Failed: {exc}', ok=False)
            return False, self.status()

    def handle_gesture(self, stable_gesture: str | None) -> dict:
        with self._lock:
            auto = self.auto_send
        if not auto or not stable_gesture:
            return self.status()
        command = GESTURE_COMMANDS.get(stable_gesture)
        if not command:
            return self.status()
        _, state = self.send_command(command, gesture=stable_gesture, force=(command == 'STOP'))
        return state

    def handle_no_hand(self) -> dict:
        with self._lock:
            should_stop = self.auto_send and self.stop_on_no_hand and self.last_command not in (None, 'STOP')
        if not should_stop:
            return self.status()
        _, state = self.send_command('STOP', gesture='no_hand', force=True)
        return state
