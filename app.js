/**
 * DrowsyGuard — Front-End Controller
 * Handles webcam capture, frame processing, metric display, and audio alerts.
 */

const DETECT_INTERVAL_MS = 200;   // ~5 fps send rate (server processes and returns annotated)
const PERCLOS_THRESHOLD = 0.35;
const SCORE_CRITICAL = 25;
const SCORE_WARNING = 15;

let stream = null;
let detectInterval = null;
let alertInterval = null;
let audioCtx = null;
let lastFrameTime = Date.now();
let frameCount = 0;
let alertShown = false;
let modalCooldown = false;

// Chart data
const MAX_CHART_POINTS = 60;
const perclosData = Array(MAX_CHART_POINTS).fill(0);
const scoreData = Array(MAX_CHART_POINTS).fill(0);

// --- Audio Alert ---
function playAlarm() {
  if (!document.getElementById('alarmToggle').checked) return;
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(880, audioCtx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(440, audioCtx.currentTime + 0.3);
    gain.gain.setValueAtTime(0.4, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.4);
    osc.start(audioCtx.currentTime);
    osc.stop(audioCtx.currentTime + 0.4);
  } catch (e) { /* audio unavailable */ }
}

// --- Camera ---
async function startDetection() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user' }
    });
    const video = document.getElementById('video');
    video.srcObject = stream;
    video.onloadedmetadata = () => video.play();

    document.getElementById('noCamera').classList.add('hidden');
    document.getElementById('startBtn').disabled = true;
    document.getElementById('stopBtn').disabled = false;

    detectInterval = setInterval(captureAndSend, DETECT_INTERVAL_MS);
    initCharts();
  } catch (err) {
    alert('Camera access denied or not available. ' + err.message);
  }
}

function stopDetection() {
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  if (detectInterval) { clearInterval(detectInterval); detectInterval = null; }
  if (alertInterval) { clearInterval(alertInterval); alertInterval = null; }

  document.getElementById('video').srcObject = null;
  document.getElementById('noCamera').classList.remove('hidden');
  document.getElementById('startBtn').disabled = false;
  document.getElementById('stopBtn').disabled = true;
  document.getElementById('statusText').textContent = '—';
}

async function resetDetector() {
  try { await fetch('/reset', { method: 'POST' }); } catch (e) {}
  perclosData.fill(0);
  scoreData.fill(0);
  updateCharts(0, 0);
  document.getElementById('scoreVal').textContent = '0';
  document.getElementById('perclosVal').textContent = '0%';
  document.getElementById('blinkVal').textContent = '0';
  setLevel(0);
}

function dismissAlert() {
  document.getElementById('alertModal').classList.add('hidden');
  modalCooldown = true;
  setTimeout(() => { modalCooldown = false; }, 10000);
}

// --- Frame capture and send ---
function captureAndSend() {
  const video = document.getElementById('video');
  if (!video.srcObject || video.readyState < 2) return;

  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0);
  const imageData = canvas.toDataURL('image/jpeg', 0.7);

  const now = Date.now();
  frameCount++;
  if (now - lastFrameTime >= 1000) {
    document.getElementById('fpsVal').textContent = frameCount + ' fps';
    frameCount = 0;
    lastFrameTime = now;
  }

  fetch('/detect', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image: imageData })
  })
  .then(r => r.json())
  .then(data => updateUI(data))
  .catch(() => {});
}

// --- UI Update ---
function updateUI(data) {
  if (data.error) return;

  const level = data.level || 0;
  const perclos = data.perclos || 0;
  const score = data.score || 0;
  const blinks = data.blink_count || 0;
  const eyeState = data.eye_state || 'unknown';
  const faceDetected = data.face_detected;

  // Level badge + status
  setLevel(level);
  document.getElementById('statusText').textContent = data.level_text || 'Alert';

  // PERCLOS
  const perclosPct = Math.round(perclos * 100);
  document.getElementById('perclosVal').textContent = perclosPct + '%';
  const perclosBar = document.getElementById('perclosBar');
  perclosBar.style.width = Math.min(perclosPct, 100) + '%';
  perclosBar.style.background = perclos >= PERCLOS_THRESHOLD ? '#f85149' :
                                 perclos >= 0.20 ? '#d29922' : '#3fb950';

  // Score
  document.getElementById('scoreVal').textContent = score;
  const scoreBar = document.getElementById('scoreBar');
  scoreBar.style.width = Math.min((score / SCORE_CRITICAL) * 100, 100) + '%';
  scoreBar.style.background = score >= SCORE_CRITICAL ? '#f85149' :
                               score >= SCORE_WARNING ? '#d29922' : '#58a6ff';

  // Eye state
  const eyeEl = document.getElementById('eyeState');
  eyeEl.textContent = eyeState === 'open' ? '👁 Open' :
                      eyeState === 'closed' ? '😴 Closed' : '—';
  eyeEl.className = 'metric-value small-val ' +
    (eyeState === 'open' ? 'green' : eyeState === 'closed' ? 'yellow' : '');

  document.getElementById('blinkVal').textContent = blinks;
  document.getElementById('faceState').textContent = faceDetected ? '✅ Found' : '❌ Lost';

  // Overlay image (processed frame from backend)
  if (data.overlay) {
    const overlayCanvas = document.getElementById('overlay');
    const img = new Image();
    img.onload = () => {
      const ctx = overlayCanvas.getContext('2d');
      overlayCanvas.width = img.width;
      overlayCanvas.height = img.height;
      ctx.save();
      ctx.scale(-1, 1);
      ctx.drawImage(img, -img.width, 0);
      ctx.restore();
    };
    img.src = data.overlay;
  }

  // Charts
  perclosData.push(perclosPct);
  perclosData.shift();
  scoreData.push(score);
  scoreData.shift();
  updateCharts(perclosPct, score);

  // Alert modal
  if (level === 2 && !alertShown && !modalCooldown) {
    alertShown = true;
    document.getElementById('alertModal').classList.remove('hidden');
    playAlarm();
    setTimeout(() => { alertShown = false; }, 5000);
  } else if (level >= 1) {
    playAlarm();
  }
}

function setLevel(level) {
  const badge = document.getElementById('levelBadge');
  const wrap = document.getElementById('cameraWrap');
  const alertCard = document.getElementById('alertCard');

  badge.className = 'level-badge level-' + level;
  badge.textContent = level === 0 ? 'ALERT' : level === 1 ? 'MILD DROWSY' : 'SEVERE!';

  wrap.className = 'camera-wrap level-' + level;
  alertCard.className = 'metric-card' + (level === 2 ? ' alert-card' : '');

  const statusEl = document.getElementById('statusText');
  statusEl.className = 'metric-value ' + (level === 0 ? 'green' : level === 1 ? 'yellow' : 'red');
}

// --- Mini Charts (hand-drawn on canvas) ---
let perclosChart = null, scoreChart = null;

function initCharts() {
  perclosChart = document.getElementById('perclosChart');
  scoreChart = document.getElementById('scoreChart');
  updateCharts(0, 0);
}

function updateCharts(latestPerclos, latestScore) {
  if (!perclosChart || !scoreChart) return;
  drawLineChart(perclosChart, perclosData, '#58a6ff', 100,
                [[PERCLOS_THRESHOLD * 100, '#f85149'], [20, '#d29922']]);
  drawLineChart(scoreChart, scoreData, '#3fb950', SCORE_CRITICAL + 5,
                [[SCORE_CRITICAL, '#f85149'], [SCORE_WARNING, '#d29922']]);
}

function drawLineChart(canvas, data, lineColor, maxVal, thresholds) {
  const w = canvas.offsetWidth || 400;
  const h = canvas.offsetHeight || 80;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');

  // Background
  ctx.fillStyle = '#161b22';
  ctx.fillRect(0, 0, w, h);

  // Threshold lines
  (thresholds || []).forEach(([val, color]) => {
    const y = h - (val / maxVal) * h;
    ctx.strokeStyle = color + '44';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
    ctx.setLineDash([]);
  });

  // Data line
  if (data.every(d => d === 0)) return;
  ctx.beginPath();
  ctx.strokeStyle = lineColor;
  ctx.lineWidth = 2;
  data.forEach((val, i) => {
    const x = (i / (data.length - 1)) * w;
    const y = h - (Math.min(val, maxVal) / maxVal) * h;
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Fill under line
  ctx.lineTo(w, h);
  ctx.lineTo(0, h);
  ctx.closePath();
  ctx.fillStyle = lineColor + '22';
  ctx.fill();
}
