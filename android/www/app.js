const $ = id => document.getElementById(id);
const stage = document.querySelector('.stage');
const video = $('video');
const overlay = $('overlay');
const ctx = overlay.getContext('2d');

const HAND_EDGES = [
  [0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],
  [10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],
  [18,19],[19,20],[0,17]
];

const GESTURE_MAP = {
  thumbs_up:   { cmd: 'MOVE_FORWARD', icon: '👍', label: 'MOVE FORWARD' },
  open_palm:   { cmd: 'STOP',         icon: '✋', label: 'STOP' },
  point_left:  { cmd: 'TURN_LEFT',    icon: '👈', label: 'TURN LEFT' },
  point_right: { cmd: 'TURN_RIGHT',   icon: '👉', label: 'TURN RIGHT' },
  circle:      { cmd: 'TURN_AROUND',  icon: '👌', label: 'TURN AROUND' },
};

const state = {
  espUrl: localStorage.getItem('kenny_esp_url') || 'http://192.168.4.1',
  leftPwm: Number(localStorage.getItem('kenny_left_pwm') ?? localStorage.getItem('kenny_speed') ?? 180),
  rightPwm: Number(localStorage.getItem('kenny_right_pwm') ?? localStorage.getItem('kenny_speed') ?? 180),
  facingMode: localStorage.getItem('kenny_facing') || 'user',
  autoSend: true,
  stopOnNoHand: localStorage.getItem('kenny_stop_no_hand') === '1',
  connected: false,
  lastCmd: null,
  lastSentAt: 0,
  seq: 0,
  history: [],
};

let landmarker = null;
let stream = null;
let reqCounter = 0;
const pendingHttp = new Map();

window.__onNativeHttp = res => {
  const resolver = pendingHttp.get(res.id);
  if (resolver) {
    pendingHttp.delete(res.id);
    resolver(res);
  }
};

function normalizeUrl(raw) {
  let u = (raw || '').trim().replace(/\/+$/, '');
  if (!u) return '';
  if (!/^https?:\/\//i.test(u)) u = 'http://' + u;
  return u;
}

async function espHttp(method, path, bodyObj = null) {
  const base = normalizeUrl(state.espUrl);
  if (!base) return { ok: false, error: 'Set ESP32 URL in settings' };
  const target = `${base}${path}`;
  const bodyStr = bodyObj ? JSON.stringify(bodyObj) : '';

  if (window.KennyNative && typeof window.KennyNative.httpRequest === 'function') {
    const id = `r${++reqCounter}`;
    return new Promise(resolve => {
      pendingHttp.set(id, resolve);
      window.KennyNative.httpRequest(id, method, target, bodyStr);
    });
  }

  const started = performance.now();
  try {
    const resp = await fetch(target, {
      method,
      headers: bodyObj ? { 'Content-Type': 'application/json' } : undefined,
      body: bodyObj ? bodyStr : undefined,
    });
    const text = await resp.text();
    return { ok: resp.ok, status: resp.status, latency: Math.round(performance.now() - started), body: text, error: '' };
  } catch (e) {
    return { ok: false, status: 0, latency: Math.round(performance.now() - started), body: '', error: e.message };
  }
}

function updatePill(online, detail = '') {
  state.connected = online;
  const pill = $('esp-pill');
  pill.className = `pill ${online ? 'online' : 'offline'}`;
  $('esp-pill-text').textContent = online ? `ESP32 Online${detail ? ` · ${detail}` : ''}` : 'ESP32 Offline';
}

async function pingEsp32() {
  $('esp-pill-text').textContent = 'Pinging…';
  const res = await espHttp('GET', '/health');
  if (res.ok) {
    updatePill(true, `${res.latency}ms`);
    $('tx-status').textContent = `PING OK (${res.latency}ms) · ${res.body || 'connected'}`;
  } else {
    updatePill(false);
    $('tx-status').textContent = `PING failed: ${res.error || 'HTTP ' + res.status}`;
  }
}

async function sendCommand(command, gesture = 'manual', force = false) {
  const now = performance.now();
  if (!force && command === state.lastCmd && (now - state.lastSentAt) < 1200) return;
  if (!force && command !== 'STOP' && (now - state.lastSentAt) < 250) return;

  state.lastCmd = command;
  state.lastSentAt = now;
  state.seq += 1;

  if (window.KennyNative && typeof window.KennyNative.vibrate === 'function') {
    window.KennyNative.vibrate(command === 'STOP' ? 35 : 18);
  }

  const payload = {
    command,
    gesture,
    speed: command === 'STOP' ? 0 : Math.round((state.leftPwm + state.rightPwm) / 2),
    left_pwm: command === 'STOP' ? 0 : state.leftPwm,
    right_pwm: command === 'STOP' ? 0 : state.rightPwm,
    seq: state.seq,
  };
  const res = await espHttp('POST', '/api/command', payload);
  if (res.ok) {
    updatePill(true, `${res.latency}ms`);
    $('tx-status').textContent = `TX ${command} (L=${payload.left_pwm} R=${payload.right_pwm}) -> OK ${res.latency}ms`;
  } else {
    updatePill(false);
    $('tx-status').textContent = `TX ${command} failed: ${res.error || 'HTTP ' + res.status}`;
  }
}

function detectGesture(points, width, height, mirrored) {
  if (!Array.isArray(points) || points.length !== 21 || width <= 0 || height <= 0) return null;
  const dist = (a, b) => Math.hypot((a.x - b.x) * width, (a.y - b.y) * height);
  const wrist = points[0];
  const [indexR, middleR, ringR, pinkyR] = [[8, 6], [12, 10], [16, 14], [20, 18]].map(
    ([tip, pip]) => dist(points[tip], wrist) / Math.max(dist(points[pip], wrist), 1)
  );
  const palmWidth = Math.max(dist(points[5], points[17]), 1);
  const thumbIndexGap = dist(points[4], points[8]) / palmWidth;

  // 1. Open palm -> STOP
  if (indexR > 1.26 && middleR > 1.26 && ringR > 1.26 && pinkyR > 1.26) return 'open_palm';
  if (indexR > 1.18 && middleR > 1.18 && ringR > 1.18 && pinkyR > 1.18 && thumbIndexGap > .55) return 'open_palm';

  // 2. Point left / Point right
  if (indexR > 1.15 && middleR < 1.08 && ringR < 1.08 && pinkyR < 1.08) {
    const dx = (points[8].x - points[5].x) * width;
    const dy = (points[8].y - points[5].y) * height;
    if (Math.abs(dx) > Math.abs(dy) * 0.85) {
      // Mirrored (front camera): +x in raw video is left on screen.
      // Unmirrored (rear camera): -x in raw video is left on screen.
      const isLeft = mirrored ? (dx > 0) : (dx < 0);
      return isLeft ? 'point_left' : 'point_right';
    }
  }

  // 3. Circle -> TURN AROUND
  if (thumbIndexGap < .55 && indexR < 1.35) return 'circle';

  // 4. Thumbs up -> MOVE FORWARD
  const thumbUp = points[4].y < points[3].y && points[4].y < points[2].y &&
    dist(points[4], wrist) > dist(points[3], wrist) * 1.05;
  if (indexR < 1.05 && middleR < 1.05 && ringR < 1.05 && pinkyR < 1.05 && thumbUp) {
    return 'thumbs_up';
  }

  return null;
}

function drawHand(points, width, height) {
  if (overlay.width !== width || overlay.height !== height) {
    overlay.width = width;
    overlay.height = height;
  }
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = '#72e0c0';
  ctx.lineWidth = Math.max(2, width / 260);
  for (const [a, b] of HAND_EDGES) {
    ctx.beginPath();
    ctx.moveTo(points[a].x * width, points[a].y * height);
    ctx.lineTo(points[b].x * width, points[b].y * height);
    ctx.stroke();
  }
  for (const p of points) {
    ctx.beginPath();
    ctx.arc(p.x * width, p.y * height, Math.max(3, width / 110), 0, Math.PI * 2);
    ctx.fillStyle = '#b9f567';
    ctx.fill();
  }
}

async function loadModel() {
  if (landmarker) return;
  $('gesture-sub').textContent = 'Loading offline hand model…';
  const { FilesetResolver, HandLandmarker } = await import('./mediapipe/vision_bundle.mjs');
  const files = await FilesetResolver.forVisionTasks('./mediapipe/wasm');
  landmarker = await HandLandmarker.createFromOptions(files, {
    baseOptions: {
      modelAssetPath: './mediapipe/hand_landmarker.task',
      delegate: 'CPU',
    },
    runningMode: 'VIDEO',
    numHands: 1,
    minHandDetectionConfidence: 0.55,
    minHandPresenceConfidence: 0.55,
  });
  $('gesture-sub').textContent = 'Show a gesture to control ESP32';
}

async function startCamera() {
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
  stage.classList.toggle('mirrored', state.facingMode === 'user');
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: state.facingMode }, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
  } catch (e) {
    $('gesture-cmd').textContent = 'CAMERA ERROR';
    $('gesture-sub').textContent = e.message;
  }
}

function stabilize(gesture) {
  if (!gesture) {
    state.history.length = 0;
    return null;
  }
  state.history.push(gesture);
  if (state.history.length > 3) state.history.shift();
  return state.history.length === 3 && state.history.every(g => g === gesture) ? gesture : null;
}

let lastVideoTime = -1;
async function tick() {
  if (landmarker && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const result = landmarker.detectForVideo(video, performance.now());
    const points = result.landmarks?.[0];
    if (points) {
      drawHand(points, video.videoWidth, video.videoHeight);
      const raw = detectGesture(points, video.videoWidth, video.videoHeight, state.facingMode === 'user');
      const stable = stabilize(raw);
      if (stable && GESTURE_MAP[stable]) {
        const info = GESTURE_MAP[stable];
        $('gesture-icon').textContent = info.icon;
        $('gesture-cmd').textContent = info.label;
        $('gesture-sub').textContent = state.autoSend ? `Sending ${info.cmd} to ESP32` : 'Auto-send paused';
        if (state.autoSend) sendCommand(info.cmd, stable, info.cmd === 'STOP');
      } else if (raw && GESTURE_MAP[raw]) {
        $('gesture-icon').textContent = GESTURE_MAP[raw].icon;
        $('gesture-sub').textContent = `Hold ${GESTURE_MAP[raw].label.toLowerCase()}…`;
      } else {
        $('gesture-sub').textContent = 'Hand detected · hold a clear gesture';
      }
    } else {
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      state.history.length = 0;
      $('gesture-icon').textContent = '◎';
      $('gesture-cmd').textContent = 'NO HAND';
      $('gesture-sub').textContent = 'Keep one hand in frame';
      if (state.autoSend && state.stopOnNoHand && state.lastCmd && state.lastCmd !== 'STOP') {
        sendCommand('STOP', 'no_hand', true);
      }
    }
  }
  requestAnimationFrame(tick);
}

// UI wiring
$('esp-url').value = state.espUrl;
$('left-pwm').value = String(state.leftPwm);
$('left-pwm-val').textContent = String(state.leftPwm);
$('right-pwm').value = String(state.rightPwm);
$('right-pwm-val').textContent = String(state.rightPwm);
$('stop-no-hand').checked = state.stopOnNoHand;

const openDrawer = () => { $('drawer-backdrop').hidden = false; $('settings-drawer').hidden = false; };
const closeDrawer = () => { $('drawer-backdrop').hidden = true; $('settings-drawer').hidden = true; };

$('settings-btn').onclick = openDrawer;
$('esp-pill').onclick = openDrawer;
$('close-drawer').onclick = closeDrawer;
$('drawer-backdrop').onclick = closeDrawer;

$('esp-url').onchange = () => {
  state.espUrl = normalizeUrl($('esp-url').value);
  $('esp-url').value = state.espUrl;
  localStorage.setItem('kenny_esp_url', state.espUrl);
};
$('ping-btn').onclick = () => {
  state.espUrl = normalizeUrl($('esp-url').value);
  localStorage.setItem('kenny_esp_url', state.espUrl);
  pingEsp32();
};
$('left-pwm').oninput = () => {
  state.leftPwm = Number($('left-pwm').value);
  $('left-pwm-val').textContent = String(state.leftPwm);
  localStorage.setItem('kenny_left_pwm', String(state.leftPwm));
};
$('right-pwm').oninput = () => {
  state.rightPwm = Number($('right-pwm').value);
  $('right-pwm-val').textContent = String(state.rightPwm);
  localStorage.setItem('kenny_right_pwm', String(state.rightPwm));
};
$('left-pwm').onchange = () => {
  if (state.lastCmd && state.lastCmd !== 'STOP') sendCommand(state.lastCmd, 'pwm_tune', true);
};
$('right-pwm').onchange = () => {
  if (state.lastCmd && state.lastCmd !== 'STOP') sendCommand(state.lastCmd, 'pwm_tune', true);
};
$('apply-pwm-btn').onclick = () => {
  sendCommand('SET_PWM', 'manual_pwm', true);
};
$('drawer-stop-btn').onclick = () => {
  $('gesture-icon').textContent = '✋';
  $('gesture-cmd').textContent = 'STOP';
  sendCommand('STOP', 'manual', true);
};
$('stop-no-hand').onchange = () => {
  state.stopOnNoHand = $('stop-no-hand').checked;
  localStorage.setItem('kenny_stop_no_hand', state.stopOnNoHand ? '1' : '0');
};
$('flip-btn').onclick = () => {
  state.facingMode = state.facingMode === 'user' ? 'environment' : 'user';
  localStorage.setItem('kenny_facing', state.facingMode);
  startCamera();
};
$('auto-btn').onclick = () => {
  state.autoSend = !state.autoSend;
  $('auto-btn').textContent = state.autoSend ? 'Auto: ON' : 'Auto: OFF';
  $('auto-btn').classList.toggle('active', state.autoSend);
  $('auto-btn').setAttribute('aria-pressed', String(state.autoSend));
};
$('stop-btn').onclick = () => {
  $('gesture-icon').textContent = '✋';
  $('gesture-cmd').textContent = 'STOP';
  sendCommand('STOP', 'manual', true);
};

// Boot
(async () => {
  await startCamera();
  pingEsp32();
  try {
    await loadModel();
  } catch (e) {
    $('gesture-cmd').textContent = 'MODEL OFFLINE';
    $('gesture-sub').textContent = 'Connect to internet once to cache hand model';
  }
  requestAnimationFrame(tick);
})();
