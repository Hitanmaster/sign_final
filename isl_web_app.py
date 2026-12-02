"""
Mobile-friendly HTTPS + WebSocket web server for real-time ISL motion recognition.

Open https://<PC-LAN-IP>:8443 on your mobile phone (same Wi-Fi network) to stream
camera frames to this PC, run MediaPipe Tasks + ISLMotionLSTM in real time, and
view the skeleton overlay, detected sign, sentence transcript, and probabilities.
"""

from collections import deque
from contextlib import asynccontextmanager
import datetime
import ipaddress
import json
from pathlib import Path
import socket
import threading
from typing import Dict, List, Optional

import cv2
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import numpy as np
import torch
import uvicorn

from isl_desktop_app import (
    BASE_DIR,
    DEFAULT_MODEL_PATH,
    HAND_CONNECTIONS,
    INFERENCE_STRIDE,
    POSE_CONNECTIONS,
    SEQUENCE_LENGTH,
    TasksHolisticExtractor,
    ensure_mediapipe_models,
    format_sign_name,
    load_model_checkpoint,
)

CERTS_DIR = BASE_DIR / "certs"
CERT_FILE = CERTS_DIR / "cert.pem"
KEY_FILE = CERTS_DIR / "key.pem"
PORT = 8443


# ---------------------------------------------------------------------------
# Networking & Self-Signed HTTPS Certificate
# ---------------------------------------------------------------------------
def get_local_ips() -> List[str]:
    ips = set()
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and not ip.startswith("169.254."):
                ips.add(ip)
    except Exception:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if not ip.startswith("127."):
                ips.add(ip)
    except Exception:
        pass
    return sorted(ips)


def ensure_self_signed_cert(ips: List[str]) -> None:
    """Create a self-signed TLS cert with LAN IPs in SAN so mobile browsers allow camera."""
    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    # Regenerate if missing or if primary IPs changed
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "ISL Motion Local Server")]
    )
    san_entries = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    for ip in ips:
        try:
            san_entries.append(x509.IPAddress(ipaddress.ip_address(ip)))
        except ValueError:
            pass

    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(key, hashes.SHA256())
    )

    KEY_FILE.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    CERT_FILE.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


# ---------------------------------------------------------------------------
# Shared Inference Engine
# ---------------------------------------------------------------------------
class EngineState:
    def __init__(self) -> None:
        self.model = None
        self.labels: List[str] = []
        self.seq_len: int = SEQUENCE_LENGTH
        self.model_name: str = "No model loaded"
        self.extractor: Optional[TasksHolisticExtractor] = None
        self.mp_lock = threading.Lock()

    def startup(self) -> None:
        ensure_mediapipe_models(print)
        self.extractor = TasksHolisticExtractor()
        if DEFAULT_MODEL_PATH.exists():
            self.model, self.labels, meta = load_model_checkpoint(DEFAULT_MODEL_PATH)
            self.seq_len = int(meta.get("sequence_length", SEQUENCE_LENGTH))
            self.model_name = DEFAULT_MODEL_PATH.name
            print(f"[WEB] Loaded {self.model_name} ({len(self.labels)} signs: {self.labels})")
        else:
            print(f"[WEB] Warning: {DEFAULT_MODEL_PATH} not found.")

    def shutdown(self) -> None:
        if self.extractor is not None:
            self.extractor.close()
            self.extractor = None


engine = EngineState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.startup()
    try:
        yield
    finally:
        engine.shutdown()


app = FastAPI(title="ISL Motion Mobile Web App", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Mobile-First Responsive Web UI
# ---------------------------------------------------------------------------
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>ISL Motion Sign Translator</title>
  <style>
    :root {
      --bg: #0b1120;
      --card: #111827;
      --sub: #0f172a;
      --border: #1e293b;
      --text: #f8fafc;
      --muted: #94a3b8;
      --green: #10b981;
      --blue: #3b82f6;
      --cyan: #38bdf8;
      --purple: #a78bfa;
      --red: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 12px;
    }
    .container {
      max-width: 1120px;
      margin: 0 auto;
      display: grid;
      grid-template-columns: 1fr;
      gap: 12px;
    }
    @media (min-width: 900px) {
      .container { grid-template-columns: 1.35fr 1fr; align-items: start; }
      .header { grid-column: 1 / -1; }
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 12px;
    }
    .header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .title-wrap { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .title { font-size: 18px; font-weight: 700; }
    .pill {
      font-size: 12px;
      font-weight: 600;
      padding: 4px 10px;
      border-radius: 999px;
      background: #064e3b;
      color: #34d399;
    }
    .pill.warn { background: #292524; color: #fbbf24; }
    .btn-group { display: flex; gap: 8px; flex-wrap: wrap; }
    button {
      border: none;
      border-radius: 10px;
      padding: 9px 14px;
      font-size: 13px;
      font-weight: 600;
      color: #fff;
      background: #1e293b;
      cursor: pointer;
      touch-action: manipulation;
    }
    button.primary { background: #059669; }
    button.danger { background: #dc2626; }
    button.blue { background: #2563eb; }
    button.sky { background: #0284c7; }
    button.red { background: #7f1d1d; }
    button:active { opacity: 0.85; }
    .video-wrap {
      position: relative;
      width: 100%;
      aspect-ratio: 4 / 3;
      background: #050811;
      border-radius: 12px;
      overflow: hidden;
      border: 1px solid var(--border);
    }
    video, #overlay {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: cover;
    }
    video.mirrored { transform: scaleX(-1); }
    .video-controls {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 8px;
      gap: 8px;
      flex-wrap: wrap;
    }
    .toggle-lbl {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 13px;
      color: var(--muted);
      cursor: pointer;
    }
    .stats {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      margin-top: 8px;
      padding: 8px 10px;
      background: var(--sub);
      border-radius: 10px;
      font-size: 12px;
      flex-wrap: wrap;
    }
    .stat-fps { color: var(--cyan); font-weight: 700; }
    .stat-buf { color: var(--purple); font-weight: 700; }
    .stat-msg { color: var(--muted); }
    .section-title {
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.06em;
      color: #64748b;
      margin-bottom: 6px;
    }
    .sign-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .detected-sign { font-size: 26px; font-weight: 800; }
    .conf-badge {
      font-size: 15px;
      font-weight: 700;
      color: var(--green);
      background: #064e3b;
      padding: 5px 12px;
      border-radius: 10px;
    }
    .transcript {
      width: 100%;
      min-height: 82px;
      background: #090d16;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px;
      font-size: 16px;
      line-height: 1.4;
      color: #f1f5f9;
      margin-bottom: 8px;
      word-wrap: break-word;
    }
    .transcript-btns {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 6px;
    }
    .prob-item {
      display: grid;
      grid-template-columns: 110px 1fr 48px;
      align-items: center;
      gap: 8px;
      margin: 6px 0;
      font-size: 12px;
    }
    .prob-name {
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      font-weight: 600;
    }
    .bar-bg {
      height: 10px;
      background: #1e293b;
      border-radius: 999px;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      width: 0%;
      background: var(--blue);
      transition: width 0.1s linear;
    }
    .prob-pct { text-align: right; color: var(--muted); }
    .slider-row { margin-top: 8px; }
    .slider-head {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      font-weight: 600;
      margin-bottom: 4px;
    }
    input[type="range"] { width: 100%; accent-color: var(--blue); }
    .right-stack { display: flex; flex-direction: column; gap: 12px; }
  </style>
</head>
<body>
  <div class="container">
    <div class="card header">
      <div class="title-wrap">
        <div class="title">ISL Motion Sign Translator</div>
        <div id="modelPill" class="pill __PILL_CLASS__">__MODEL_TEXT__</div>
      </div>
      <div class="btn-group">
        <button id="startBtn" class="primary" onclick="toggleCamera()">Start Camera</button>
        <button id="flipBtn" class="blue" onclick="flipCamera()">Flip Cam</button>
      </div>
    </div>

    <div class="card">
      <div class="video-controls">
        <span id="camModeLbl" style="font-size:13px;font-weight:600;">Front Camera</span>
        <label class="toggle-lbl">
          <input type="checkbox" id="skelToggle" checked onchange="sendConfig()" />
          Show Skeleton
        </label>
      </div>
      <div class="video-wrap">
        <video id="video" class="mirrored" autoplay playsinline muted></video>
        <canvas id="overlay"></canvas>
      </div>
      <div class="stats">
        <span id="fpsStat" class="stat-fps">FPS: 0.0</span>
        <span id="bufStat" class="stat-buf">Buffer: 0/__SEQ_LEN__</span>
        <span id="statusStat" class="stat-msg">Tap Start Camera</span>
      </div>
    </div>

    <div class="right-stack">
      <div class="card">
        <div class="section-title">DETECTED SIGN</div>
        <div class="sign-row">
          <div id="detectedSign" class="detected-sign">—</div>
          <div id="detectedConf" class="conf-badge">0.0%</div>
        </div>
      </div>

      <div class="card">
        <div class="section-title">SENTENCE TRANSCRIPT</div>
        <div id="transcriptBox" class="transcript"></div>
        <div class="transcript-btns">
          <button class="sky" onclick="speakSentence()">Speak</button>
          <button onclick="sendAction('undo')">Undo</button>
          <button onclick="copySentence()">Copy</button>
          <button class="red" onclick="sendAction('clear')">Clear</button>
        </div>
      </div>

      <div class="card">
        <div class="section-title">TOP-5 LIVE PROBABILITIES</div>
        <div id="probsList"></div>
      </div>

      <div class="card">
        <div class="section-title">LIVE TUNING</div>
        <div class="slider-row">
          <div class="slider-head">
            <span>Confidence Threshold</span>
            <span id="confValLbl" style="color:var(--cyan)">0.70 (70%)</span>
          </div>
          <input id="confSlider" type="range" min="0.40" max="0.95" step="0.01" value="0.70" oninput="onSliderChange()" />
        </div>
        <div class="slider-row">
          <div class="slider-head">
            <span>Stability Frames</span>
            <span id="stabValLbl" style="color:var(--purple)">8 frames</span>
          </div>
          <input id="stabSlider" type="range" min="3" max="15" step="1" value="8" oninput="onSliderChange()" />
        </div>
      </div>
    </div>
  </div>

  <script>
    const POSE_CONN = __POSE_CONN__;
    const HAND_CONN = __HAND_CONN__;

    const video = document.getElementById("video");
    const overlay = document.getElementById("overlay");
    const octx = overlay.getContext("2d");
    const capCanvas = document.createElement("canvas");
    capCanvas.width = 480;
    capCanvas.height = 360;
    const cctx = capCanvas.getContext("2d");

    let stream = null;
    let ws = null;
    let running = false;
    let facingMode = "user";
    let inFlight = false;
    let lastFrameAt = performance.now();
    let fpsSmooth = 0;

    // Initialize empty top-5 rows
    const probsList = document.getElementById("probsList");
    const probRows = [];
    for (let i = 0; i < 5; i++) {
      const div = document.createElement("div");
      div.className = "prob-item";
      div.innerHTML = `<span class="prob-name">—</span><div class="bar-bg"><div class="bar-fill"></div></div><span class="prob-pct">0.0%</span>`;
      probsList.appendChild(div);
      probRows.push({
        name: div.children[0],
        fill: div.children[1].children[0],
        pct: div.children[2],
      });
    }

    function onSliderChange() {
      const conf = parseFloat(document.getElementById("confSlider").value);
      const stab = parseInt(document.getElementById("stabSlider").value, 10);
      document.getElementById("confValLbl").textContent = `${conf.toFixed(2)} (${Math.round(conf * 100)}%)`;
      document.getElementById("stabValLbl").textContent = `${stab} frames`;
      sendConfig();
    }

    function sendConfig() {
      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      ws.send(JSON.stringify({
        type: "config",
        threshold: parseFloat(document.getElementById("confSlider").value),
        stability: parseInt(document.getElementById("stabSlider").value, 10),
        show_skeleton: document.getElementById("skelToggle").checked,
      }));
    }

    function sendAction(action) {
      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      ws.send(JSON.stringify({ type: "action", action }));
    }

    function speakSentence() {
      const txt = document.getElementById("transcriptBox").textContent.trim();
      if (!txt || !("speechSynthesis" in window)) return;
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(txt));
    }

    async function copySentence() {
      const txt = document.getElementById("transcriptBox").textContent.trim();
      if (!txt) return;
      try {
        await navigator.clipboard.writeText(txt);
        document.getElementById("statusStat").textContent = "Copied transcript";
      } catch {
        document.getElementById("statusStat").textContent = "Copy unsupported";
      }
    }

    async function toggleCamera() {
      if (running) {
        stopCamera();
      } else {
        await startCamera();
      }
    }

    async function flipCamera() {
      facingMode = facingMode === "user" ? "environment" : "user";
      document.getElementById("camModeLbl").textContent =
        facingMode === "user" ? "Front Camera" : "Rear Camera";
      video.classList.toggle("mirrored", facingMode === "user");
      if (running) {
        stopCamera();
        await startCamera();
      }
    }

    async function startCamera() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        document.getElementById("statusStat").textContent =
          "Camera blocked: open via https:// and accept certificate";
        return;
      }
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode, width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false,
        });
        video.srcObject = stream;
        await video.play();
      } catch (err) {
        document.getElementById("statusStat").textContent = "Cam error: " + err.message;
        return;
      }

      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      ws = new WebSocket(`${proto}//${location.host}/ws`);
      ws.binaryType = "arraybuffer";
      ws.onopen = () => {
        running = true;
        inFlight = false;
        const btn = document.getElementById("startBtn");
        btn.textContent = "Stop Camera";
        btn.className = "danger";
        document.getElementById("statusStat").textContent = "Connected";
        sendConfig();
        requestAnimationFrame(pumpFrame);
      };
      ws.onmessage = (ev) => {
        inFlight = false;
        const data = JSON.parse(ev.data);
        handleServerResult(data);
      };
      ws.onclose = () => {
        if (running) stopCamera();
      };
    }

    function stopCamera() {
      running = false;
      inFlight = false;
      if (ws) { ws.close(); ws = null; }
      if (stream) {
        stream.getTracks().forEach(t => t.stop());
        stream = null;
      }
      video.srcObject = null;
      octx.clearRect(0, 0, overlay.width, overlay.height);
      const btn = document.getElementById("startBtn");
      btn.textContent = "Start Camera";
      btn.className = "primary";
      document.getElementById("fpsStat").textContent = "FPS: 0.0";
      document.getElementById("statusStat").textContent = "Stopped";
    }

    function pumpFrame() {
      if (!running || !ws || ws.readyState !== WebSocket.OPEN) return;
      if (!inFlight && video.readyState >= 2) {
        inFlight = true;
        const w = capCanvas.width;
        const h = capCanvas.height;
        cctx.save();
        if (facingMode === "user") {
          cctx.translate(w, 0);
          cctx.scale(-1, 1);
        }
        cctx.drawImage(video, 0, 0, w, h);
        cctx.restore();

        capCanvas.toBlob((blob) => {
          if (blob && ws && ws.readyState === WebSocket.OPEN) {
            ws.send(blob);
          } else {
            inFlight = false;
          }
        }, "image/jpeg", 0.65);
      }
      setTimeout(() => { if (running) requestAnimationFrame(pumpFrame); }, 45);
    }

    function drawChain(lms, conns, lineColor, dotColor, w, h) {
      if (!lms || !lms.length) return;
      octx.strokeStyle = lineColor;
      octx.lineWidth = 2;
      for (const [a, b] of conns) {
        if (a < lms.length && b < lms.length) {
          octx.beginPath();
          octx.moveTo(lms[a][0] * w, lms[a][1] * h);
          octx.lineTo(lms[b][0] * w, lms[b][1] * h);
          octx.stroke();
        }
      }
      octx.fillStyle = dotColor;
      for (const [x, y] of lms) {
        octx.beginPath();
        octx.arc(x * w, y * h, 3, 0, Math.PI * 2);
        octx.fill();
      }
    }

    function handleServerResult(data) {
      const now = performance.now();
      const dt = Math.max((now - lastFrameAt) / 1000, 0.001);
      lastFrameAt = now;
      const instFps = 1 / dt;
      fpsSmooth = fpsSmooth === 0 ? instFps : (0.85 * fpsSmooth + 0.15 * instFps);

      document.getElementById("fpsStat").textContent = `FPS: ${fpsSmooth.toFixed(1)}`;
      document.getElementById("bufStat").textContent = `Buffer: ${data.buf}/${data.seq_len}`;
      document.getElementById("statusStat").textContent = data.status;
      document.getElementById("detectedSign").textContent = data.top_sign;
      document.getElementById("detectedConf").textContent = `${(data.top_conf * 100).toFixed(1)}%`;

      if (data.sentence !== null && data.sentence !== undefined) {
        document.getElementById("transcriptBox").textContent = data.sentence;
      }

      const top5 = data.top5 || [];
      for (let i = 0; i < 5; i++) {
        if (i < top5.length) {
          const [name, p] = top5[i];
          probRows[i].name.textContent = name;
          probRows[i].fill.style.width = `${Math.max(0, Math.min(100, p * 100)).toFixed(1)}%`;
          probRows[i].pct.textContent = `${(p * 100).toFixed(1)}%`;
        } else {
          probRows[i].name.textContent = "—";
          probRows[i].fill.style.width = "0%";
          probRows[i].pct.textContent = "0.0%";
        }
      }

      if (overlay.width !== video.clientWidth || overlay.height !== video.clientHeight) {
        overlay.width = video.clientWidth || 480;
        overlay.height = video.clientHeight || 360;
      }
      octx.clearRect(0, 0, overlay.width, overlay.height);
      if (data.landmarks && document.getElementById("skelToggle").checked) {
        drawChain(data.landmarks.pose, POSE_CONN, "#38bdf8", "#10b981", overlay.width, overlay.height);
        drawChain(data.landmarks.lh, HAND_CONN, "#c084fc", "#f472b6", overlay.width, overlay.height);
        drawChain(data.landmarks.rh, HAND_CONN, "#fb923c", "#facc15", overlay.width, overlay.height);
      }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    if engine.model is not None:
        model_text = f"{engine.model_name} • {len(engine.labels)} signs"
        pill_class = ""
    else:
        model_text = "No model loaded"
        pill_class = "warn"

    html = (
        HTML_PAGE.replace("__MODEL_TEXT__", model_text)
        .replace("__PILL_CLASS__", pill_class)
        .replace("__SEQ_LEN__", str(engine.seq_len))
        .replace("__POSE_CONN__", json.dumps([list(c) for c in POSE_CONNECTIONS]))
        .replace("__HAND_CONN__", json.dumps([list(c) for c in HAND_CONNECTIONS]))
    )
    return HTMLResponse(html)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    seq_len = engine.seq_len
    window: deque = deque(maxlen=seq_len)
    recent_preds: deque = deque(maxlen=20)
    sentence: List[str] = []

    threshold = 0.70
    stability = 8
    show_skeleton = True
    frame_count = 0
    latest_probs: Optional[np.ndarray] = None
    top_sign_text = "—"
    top_conf = 0.0

    try:
        while True:
            msg = await ws.receive()
            if msg.get("text") is not None:
                payload = json.loads(msg["text"])
                if payload.get("type") == "config":
                    threshold = float(payload.get("threshold", threshold))
                    stability = int(payload.get("stability", stability))
                    show_skeleton = bool(payload.get("show_skeleton", show_skeleton))
                elif payload.get("type") == "action":
                    act = payload.get("action")
                    if act == "clear":
                        sentence.clear()
                        recent_preds.clear()
                    elif act == "undo" and sentence:
                        sentence.pop()
                    await ws.send_json(
                        {
                            "type": "result",
                            "top_sign": top_sign_text,
                            "top_conf": top_conf,
                            "buf": len(window),
                            "seq_len": seq_len,
                            "status": "Updated",
                            "top5": [],
                            "sentence": " ".join(sentence),
                            "landmarks": None,
                        }
                    )
                continue

            raw_bytes = msg.get("bytes")
            if not raw_bytes:
                continue

            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None or engine.extractor is None:
                continue

            with engine.mp_lock:
                pose_lms, left_lms, right_lms = engine.extractor.detect(frame)
                keypoints = engine.extractor.extract_keypoints(pose_lms, left_lms, right_lms)

            window.append(keypoints)
            frame_count += 1
            sentence_out: Optional[str] = None

            if engine.model is not None and len(engine.labels) > 0:
                if len(window) < seq_len:
                    det_status = f"Buffering ({len(window)}/{seq_len})"
                else:
                    det_status = "Detecting..."
                    if frame_count % INFERENCE_STRIDE == 0 or latest_probs is None:
                        seq_np = np.stack(window, axis=0).astype(np.float32)
                        seq_tensor = torch.from_numpy(seq_np).unsqueeze(0)
                        with torch.no_grad():
                            logits = engine.model(seq_tensor)
                            latest_probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

                        top_idx = int(np.argmax(latest_probs))
                        top_conf = float(latest_probs[top_idx])
                        raw_label = engine.labels[top_idx]

                        if top_conf >= threshold:
                            top_sign_text = format_sign_name(raw_label)
                            pred_token = raw_label
                        else:
                            top_sign_text = "Uncertain"
                            pred_token = "no_sign"

                        recent_preds.append(pred_token)
                        recent_slice = list(recent_preds)[-stability:]
                        if (
                            len(recent_slice) == stability
                            and len(set(recent_slice)) == 1
                            and recent_slice[-1] != "no_sign"
                        ):
                            word = format_sign_name(recent_slice[-1])
                            if not sentence or sentence[-1] != word:
                                sentence.append(word)
                                sentence_out = " ".join(sentence)
            else:
                det_status = "Preview only (no model loaded)"

            top5 = []
            if latest_probs is not None:
                order = np.argsort(latest_probs)[::-1][:5]
                top5 = [[format_sign_name(engine.labels[i]), float(latest_probs[i])] for i in order]

            lm_payload: Optional[Dict] = None
            if show_skeleton:
                def compact(lms):
                    if not lms:
                        return []
                    return [[round(float(lm.x), 3), round(float(lm.y), 3)] for lm in lms]

                lm_payload = {
                    "pose": compact(pose_lms),
                    "lh": compact(left_lms),
                    "rh": compact(right_lms),
                }

            await ws.send_json(
                {
                    "type": "result",
                    "top_sign": top_sign_text,
                    "top_conf": top_conf,
                    "buf": len(window),
                    "seq_len": seq_len,
                    "status": det_status,
                    "top5": top5,
                    "sentence": sentence_out,
                    "landmarks": lm_payload,
                }
            )
    except WebSocketDisconnect:
        pass


def main() -> None:
    ips = get_local_ips()
    ensure_self_signed_cert(ips)
    print("\n=== ISL Motion Mobile Web Server (HTTPS) ===")
    print(f"  Local:   https://localhost:{PORT}")
    for ip in ips:
        print(f"  Mobile:  https://{ip}:{PORT}")
    print("  Note: On your phone browser, tap 'Advanced' -> 'Proceed' on the self-signed cert prompt.\n")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT,
        ssl_certfile=str(CERT_FILE),
        ssl_keyfile=str(KEY_FILE),
        log_level="warning",
    )


if __name__ == "__main__":
    main()
