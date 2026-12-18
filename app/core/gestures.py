"""Canonical labels and servo actions for detected hand gestures."""
LEGACY_CLASSES = ('open_palm', 'thumbs_up')
CLASSES = ('ok', 'open_palm', 'thumbs_up')
CAPTURE_CLASSES = ('like', 'ok', 'open_palm')
FIVE_CLASSES = ('circle', 'open_palm', 'point_left', 'point_right', 'thumbs_up')
SIX_CLASSES = ('circle', 'open_palm', 'point_left', 'point_right', 'rock_n_roll', 'thumbs_up')
GESTURE_FUNCTIONS = {
    'open_palm': 'STOP',
    'like': 'CLOSE SERVO (0°)',
    'thumbs_up': 'MOVE FORWARD',
    'ok': 'HOLD POSITION',
    'circle': 'TURN AROUND',
    'point_left': 'TURN LEFT',
    'point_right': 'TURN RIGHT',
    'rock_n_roll': 'ROCK N ROLL',
}
GESTURE_COMMANDS = {
    'circle': 'TURN_AROUND',
    'open_palm': 'STOP',
    'point_left': 'TURN_LEFT',
    'point_right': 'TURN_RIGHT',
    'thumbs_up': 'MOVE_FORWARD',
}
GESTURE_LABELS = {
    'open_palm': 'Open Palm ✋',
    'like': 'Like 👍',
    'thumbs_up': 'Thumbs Up 👍',
    'ok': 'OK 👌',
    'circle': 'Circle 👌',
    'point_left': 'Point Left 👈',
    'point_right': 'Point Right 👉',
    'rock_n_roll': 'Rock N Roll 🤘',
}
