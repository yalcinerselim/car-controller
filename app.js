import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";

// --- Kontrol Sabitleri (sensor_bridge/web_bridge/app.js ile birebir uyumlu) ---
const MAX_ANGLE_DEG = 45.0;
const ALPHA = 0.85;
const DEADZONE = 0.03;
const CALIBRATION_COUNTDOWN_SEC = 3.0;

const NEAR_RATIO = 0.60;
const FAR_RATIO = 1.40;
const THROTTLE_ALPHA = 0.35;

const MIN_STEERING_DIST_RATIO = 0.35;
const MIN_STEERING_DIST_PX = 45.0;
const HARD_FREEZE_DIST_PX = 24.0;

// Hands-free UI pinch detection (thumb tip [4] to index tip [8], normalized by hand palm size)
const PINCH_THRESHOLD_RATIO = 0.28;
const MIN_HAND_PALM_PX = 14.0;

// Sanal İmleç (Air Mouse) Ergonomi, Yumuşatma ve Pinch Kilidi Sabitleri
const CURSOR_ACTIVE_BOX = {
  minX: 0.20,
  maxX: 0.80,
  minY: 0.20,
  maxY: 0.80,
};
const CURSOR_MIN_ALPHA = 0.15;
const CURSOR_MAX_ALPHA = 0.72;
const CURSOR_SPEED_REF = 0.06;
const CURSOR_DEADZONE = 0.0025;
const CURSOR_PINCH_LOCK = true;
const CURSOR_PINCH_LOCK_RATIO = 0.35;

const PEER_HOST_PREFIX = "tr-hand-racer-";
const PEER_ICE_SERVERS = [
  { urls: "stun:stun.l.google.com:19302" },
  { urls: "stun:stun1.l.google.com:19302" },
  { urls: "stun:stun2.l.google.com:19302" },
];

const WASM_CDN_BASE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const LOCAL_MODEL_URL = "./hand_landmarker.task";
const CDN_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// --- DOM Referansları ---
const videoEl = document.getElementById("cameraVideo");
const canvasEl = document.getElementById("overlayCanvas");
const ctx = canvasEl.getContext("2d");

const cameraCard = document.getElementById("cameraCard");
const roomPill = document.getElementById("roomPill");
const peerBadge = document.getElementById("peerBadge");
const wakeBadge = document.getElementById("wakeBadge");
const cameraBanner = document.getElementById("cameraBanner");
const steerValueEl = document.getElementById("steerValue");
const throttleValueEl = document.getElementById("throttleValue");
const steerBarEl = document.getElementById("steerBar");
const throttleBarEl = document.getElementById("throttleBar");
const distInfoEl = document.getElementById("distInfo");
const fpsInfoEl = document.getElementById("fpsInfo");

const alertCard = document.getElementById("alertCard");
const alertTitle = document.getElementById("alertTitle");
const roomRow = document.getElementById("roomRow");
const roomInput = document.getElementById("roomInput");
const roomConnectBtn = document.getElementById("roomConnectBtn");
const retryBtn = document.getElementById("retryBtn");

const calibrateBtn = document.getElementById("calibrateBtn");
const cameraBtn = document.getElementById("cameraBtn");
const flipCamBtn = document.getElementById("flipCamBtn");

// --- Durum Değişkenleri ---
const urlParams = new URLSearchParams(window.location.search);
let currentRoomCode = sanitizeRoomCode(urlParams.get("room") || urlParams.get("pin") || "");

let peer = null;
let dataConn = null;
let peerReconnectTimer = null;
let peerLockoutReason = null; // "BUSY" | "NO_ROOM" | null
let peerAccepted = false;

let handLandmarker = null;
let mediaStream = null;
let wakeLock = null;
let isCameraRunning = false;
let facingMode = "user";
let rafId = null;
let lastVideoTime = -1;

let isCalibrated = false;
let calibrationDeadlineSec = null;
let zeroAngleDeg = 0.0;
let referenceDistance = 1.0;
let smoothedSteering = 0.0;
let smoothedThrottle = 0.0;
let smoothedCursorX = 0.5;
let smoothedCursorY = 0.5;
let hasCursorSample = false;
let isCursorLocked = false;

let fpsFrameCount = 0;
let fpsLastSampleSec = performance.now() * 0.001;
let flashTimeoutId = null;

function sanitizeRoomCode(raw) {
  return String(raw || "").replace(/\D/g, "").slice(0, 4);
}

function clamp(value, low, high) {
  return Math.max(low, Math.min(high, value));
}

function mapDistanceRatioToThrottle(distRatio) {
  const span = Math.max(FAR_RATIO - NEAR_RATIO, 1e-4);
  return clamp((FAR_RATIO - distRatio) / span, 0.0, 1.0);
}

function detectPinchGesture(hands, frameWidth, frameHeight, mirror) {
  let minRatio = Infinity;
  let activeThumbPt = null;
  let activeIndexPt = null;

  for (const lm of hands) {
    if (!lm || lm.length < 10) {
      continue;
    }

    const wrist = lm[0];
    const thumbTip = lm[4];
    const indexMcp = lm[5];
    const indexTip = lm[8];
    const middleMcp = lm[9];
    const pinkyMcp = lm.length > 17 ? lm[17] : null;

    const palmLen = Math.hypot(
      (middleMcp.x - wrist.x) * frameWidth,
      (middleMcp.y - wrist.y) * frameHeight
    );
    const palmWidth = pinkyMcp
      ? Math.hypot(
          (pinkyMcp.x - indexMcp.x) * frameWidth,
          (pinkyMcp.y - indexMcp.y) * frameHeight
        )
      : 0.0;
    const handScale = Math.max(palmLen, palmWidth);
    if (handScale < MIN_HAND_PALM_PX) {
      continue;
    }

    const pinchDist = Math.hypot(
      (thumbTip.x - indexTip.x) * frameWidth,
      (thumbTip.y - indexTip.y) * frameHeight
    );
    const ratio = pinchDist / handScale;

    if (ratio < minRatio) {
      minRatio = ratio;
      if (ratio < PINCH_THRESHOLD_RATIO) {
        activeThumbPt = {
          x: (mirror ? 1.0 - thumbTip.x : thumbTip.x) * frameWidth,
          y: thumbTip.y * frameHeight,
        };
        activeIndexPt = {
          x: (mirror ? 1.0 - indexTip.x : indexTip.x) * frameWidth,
          y: indexTip.y * frameHeight,
        };
      }
    }
  }

  const isPinching = minRatio < PINCH_THRESHOLD_RATIO;
  return {
    gesture: isPinching ? "PINCH" : "NONE",
    isPinching,
    minRatio,
    thumbPt: activeThumbPt,
    indexPt: activeIndexPt,
  };
}

function updateVirtualCursor(hands, frameWidth, frameHeight, mirror, pinchInfo) {
  if (!hands || hands.length === 0 || !hands[0] || hands[0].length < 9) {
    return null;
  }

  const indexTip = hands[0][8];
  const rawX = mirror ? 1.0 - indexTip.x : indexTip.x;
  const rawY = indexTip.y;

  const spanX = Math.max(CURSOR_ACTIVE_BOX.maxX - CURSOR_ACTIVE_BOX.minX, 1e-4);
  const spanY = Math.max(CURSOR_ACTIVE_BOX.maxY - CURSOR_ACTIVE_BOX.minY, 1e-4);
  const mappedX = clamp((rawX - CURSOR_ACTIVE_BOX.minX) / spanX, 0.0, 1.0);
  const mappedY = clamp((rawY - CURSOR_ACTIVE_BOX.minY) / spanY, 0.0, 1.0);

  const shouldLock =
    CURSOR_PINCH_LOCK &&
    hasCursorSample &&
    pinchInfo &&
    (pinchInfo.isPinching || pinchInfo.minRatio < CURSOR_PINCH_LOCK_RATIO);

  if (shouldLock) {
    isCursorLocked = true;
  } else {
    isCursorLocked = false;
    if (!hasCursorSample) {
      smoothedCursorX = mappedX;
      smoothedCursorY = mappedY;
      hasCursorSample = true;
    } else {
      const dx = mappedX - smoothedCursorX;
      const dy = mappedY - smoothedCursorY;
      const dist = Math.hypot(dx, dy);
      if (dist >= CURSOR_DEADZONE) {
        const speedNorm = clamp(dist / Math.max(CURSOR_SPEED_REF, 1e-4), 0.0, 1.0);
        const adaptiveAlpha =
          CURSOR_MIN_ALPHA + (CURSOR_MAX_ALPHA - CURSOR_MIN_ALPHA) * speedNorm;
        smoothedCursorX = clamp(smoothedCursorX + adaptiveAlpha * dx, 0.0, 1.0);
        smoothedCursorY = clamp(smoothedCursorY + adaptiveAlpha * dy, 0.0, 1.0);
      }
    }
  }

  return {
    x: smoothedCursorX,
    y: smoothedCursorY,
    locked: isCursorLocked,
    fingerPt: {
      x: rawX * frameWidth,
      y: rawY * frameHeight,
    },
  };
}

// --- Haptic / Fiziksel Geri Bildirim ---
function triggerHaptic(pattern) {
  if (typeof navigator !== "undefined" && typeof navigator.vibrate === "function") {
    try {
      navigator.vibrate(pattern);
    } catch (_err) {
      // Desteklemeyen tarayıcılarda sessizce yoksay
    }
  }
}

function flashCameraBorder(cssClass, bannerText) {
  cameraCard.classList.remove("flash-crash", "flash-record");
  cameraCard.classList.add(cssClass);
  if (bannerText) {
    setBanner(bannerText, cssClass === "flash-record");
  }
  if (flashTimeoutId !== null) {
    clearTimeout(flashTimeoutId);
  }
  flashTimeoutId = window.setTimeout(() => {
    cameraCard.classList.remove("flash-crash", "flash-record");
    flashTimeoutId = null;
  }, 900);
}

function decodePeerMessage(raw) {
  if (typeof raw === "string") {
    return raw;
  }
  if (raw instanceof ArrayBuffer) {
    return new TextDecoder("utf-8").decode(new Uint8Array(raw));
  }
  if (raw && raw.buffer instanceof ArrayBuffer) {
    return new TextDecoder("utf-8").decode(
      new Uint8Array(raw.buffer, raw.byteOffset || 0, raw.byteLength || raw.length || 0)
    );
  }
  return String(raw || "");
}

function handleHostMessage(rawMsg) {
  const text = decodePeerMessage(rawMsg).trim();
  if (!text) {
    return;
  }

  if (text === "CONNECTED") {
    peerAccepted = true;
    peerLockoutReason = null;
    hideAlert();
    setPeerStatus("ok", "Bağlı (P2P)");
    return;
  }

  if (text === "BUSY") {
    peerAccepted = false;
    peerLockoutReason = "BUSY";
    setPeerStatus("err", "Meşgul");
    if (isCameraRunning) {
      stopCamera();
    }
    showAlert("Oyun şu anda başka bir telefon tarafından kontrol ediliyor", false, true);
    return;
  }

  // Unity -> Telefon fiziksel titreşim / olay mesajları
  if (text === "CRASH" || text === "EVENT:CRASH") {
    triggerHaptic(250);
    flashCameraBorder("flash-crash", "KAZA!");
    return;
  }

  if (text === "RECORD" || text === "EVENT:RECORD") {
    triggerHaptic([80, 40, 80]);
    flashCameraBorder("flash-record", "YENİ YÜKSEK SKOR!");
    return;
  }

  if (text === "SOFT_BUMP" || text === "EVENT:SOFT_BUMP") {
    triggerHaptic(55);
    return;
  }

  if (text.startsWith("VIBRATE:")) {
    const ms = parseInt(text.slice("VIBRATE:".length), 10);
    if (!Number.isNaN(ms) && ms >= 10 && ms <= 1500) {
      triggerHaptic(ms);
    }
  }
}

// --- Uyarı / Oda Kodu Paneli ---
function updateRoomPill() {
  roomPill.textContent = currentRoomCode ? `ODA: ${currentRoomCode}` : "ODA: ----";
}

function showAlert(message, showRoomBox, showRetryButton) {
  alertTitle.textContent = message;
  alertCard.classList.add("visible");
  alertCard.classList.toggle("room-mode", showRoomBox);
  roomRow.style.display = showRoomBox ? "flex" : "none";
  retryBtn.style.display = showRetryButton ? "block" : "none";
  if (showRoomBox) {
    roomInput.value = currentRoomCode;
  }
}

function hideAlert() {
  alertCard.classList.remove("visible", "room-mode");
  roomRow.style.display = "none";
  retryBtn.style.display = "none";
}

// --- PeerJS (WebRTC P2P) Bağlantı Yönetimi ---
function setPeerStatus(state, text) {
  peerBadge.textContent = text;
  peerBadge.className = `badge ${state}`;
}

function teardownPeerConnection() {
  if (peerReconnectTimer !== null) {
    clearTimeout(peerReconnectTimer);
    peerReconnectTimer = null;
  }

  peerAccepted = false;

  if (dataConn) {
    try {
      dataConn.close();
    } catch (_err) {
      // Ignore close error
    }
    dataConn = null;
  }
}

function connectToRoom() {
  updateRoomPill();

  if (peerReconnectTimer !== null) {
    clearTimeout(peerReconnectTimer);
    peerReconnectTimer = null;
  }

  if (currentRoomCode.length !== 4) {
    peerLockoutReason = "NO_ROOM";
    setPeerStatus("warn", "Oda Kodu Gerekli");
    showAlert(
      "Oyun ekranındaki 4 haneli oda kodunu girin veya QR kodu telefon kameranızla okutun:",
      true,
      false
    );
    return;
  }

  if (typeof window.Peer !== "function") {
    setPeerStatus("err", "PeerJS Yüklenemedi");
    showAlert("PeerJS kütüphanesi yüklenemedi. İnternet bağlantınızı kontrol edip tekrar deneyin.", false, true);
    return;
  }

  teardownPeerConnection();
  peerLockoutReason = null;
  setPeerStatus("warn", "Bağlanıyor...");

  const hostPeerId = `${PEER_HOST_PREFIX}${currentRoomCode}`;

  const openDataChannel = () => {
    if (!peer || peer.destroyed || peerLockoutReason !== null) {
      return;
    }

    const conn = peer.connect(hostPeerId, {
      reliable: false,
    });
    dataConn = conn;

    conn.on("open", () => {
      if (dataConn !== conn) {
        return;
      }
      // Sunucu "CONNECTED" veya "BUSY" gönderecektir; ilk bağlantıda hızlı onay bekle.
      setPeerStatus("warn", "Oda Onaylanıyor...");
    });

    conn.on("data", (rawData) => {
      if (dataConn !== conn) {
        return;
      }
      handleHostMessage(rawData);
    });

    conn.on("close", () => {
      if (dataConn !== conn) {
        return;
      }
      dataConn = null;
      peerAccepted = false;
      if (peerLockoutReason === "BUSY") {
        setPeerStatus("err", "Meşgul");
        return;
      }
      setPeerStatus("err", "Bağlantı Koptu");
      schedulePeerReconnect();
    });

    conn.on("error", () => {
      if (dataConn !== conn) {
        return;
      }
      peerAccepted = false;
      if (peerLockoutReason !== "BUSY") {
        setPeerStatus("err", "Bağlantı Yok");
        schedulePeerReconnect();
      }
    });
  };

  if (peer && !peer.destroyed && peer.open) {
    openDataChannel();
    return;
  }

  if (peer) {
    try {
      peer.destroy();
    } catch (_err) {
      // Ignore destroy error
    }
    peer = null;
  }

  try {
    peer = new window.Peer({
      debug: 1,
      config: { iceServers: PEER_ICE_SERVERS },
    });
  } catch (_err) {
    setPeerStatus("err", "Bağlantı Yok");
    schedulePeerReconnect();
    return;
  }

  peer.on("open", () => {
    openDataChannel();
  });

  peer.on("disconnected", () => {
    if (peer && !peer.destroyed && peerLockoutReason === null) {
      try {
        peer.reconnect();
      } catch (_err) {
        // Ignore reconnect error
      }
    }
  });

  peer.on("error", (err) => {
    const errType = err && err.type ? err.type : "";
    if (errType === "peer-unavailable") {
      peerAccepted = false;
      setPeerStatus("warn", "Oda Bulunamadı");
      showAlert(
        `Oda (${currentRoomCode}) henüz açık değil veya kod hatalı. Oyun ekranındaki 4 haneli kodu kontrol edin:`,
        true,
        true
      );
      schedulePeerReconnect();
      return;
    }

    if (!peerLockoutReason) {
      setPeerStatus("err", "Bağlantı Yok");
      schedulePeerReconnect();
    }
  });
}

function schedulePeerReconnect() {
  if (peerReconnectTimer !== null || peerLockoutReason !== null) {
    return;
  }
  peerReconnectTimer = window.setTimeout(() => {
    peerReconnectTimer = null;
    connectToRoom();
  }, 2000);
}

function sendControlPayload(payload) {
  if (dataConn && dataConn.open && peerAccepted) {
    try {
      dataConn.send(payload);
    } catch (_err) {
      // Ignore transient WebRTC send errors
    }
  }
}

// --- Ekran Uyanık Tutma (Screen Wake Lock) ---
async function requestWakeLock() {
  if (!("wakeLock" in navigator)) {
    wakeBadge.textContent = "Ekran Kilidi: Desteklenmiyor";
    wakeBadge.className = "badge";
    return;
  }

  try {
    wakeLock = await navigator.wakeLock.request("screen");
    wakeBadge.textContent = "Ekran Açık";
    wakeBadge.className = "badge ok";
    wakeLock.addEventListener("release", () => {
      wakeBadge.textContent = "Ekran Kilidi: Kapalı";
      wakeBadge.className = "badge";
    });
  } catch (_err) {
    wakeBadge.textContent = "Ekran Kilidi: Kapalı";
    wakeBadge.className = "badge";
  }
}

async function releaseWakeLock() {
  if (wakeLock) {
    try {
      await wakeLock.release();
    } catch (_err) {
      // Ignore release errors
    }
    wakeLock = null;
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && isCameraRunning) {
    requestWakeLock();
  }
});

// --- MediaPipe HandLandmarker Yükleme ---
async function resolveModelAssetPath() {
  try {
    const headResp = await fetch(LOCAL_MODEL_URL, { method: "HEAD" });
    if (headResp.ok) {
      return LOCAL_MODEL_URL;
    }
  } catch (_err) {
    // Yerel dosya yoksa MediaPipe CDN yedeğine düş
  }
  return CDN_MODEL_URL;
}

async function ensureHandLandmarker() {
  if (handLandmarker) {
    return handLandmarker;
  }

  setBanner("MediaPipe modeli yükleniyor...", false);
  const vision = await FilesetResolver.forVisionTasks(WASM_CDN_BASE);
  const modelPath = await resolveModelAssetPath();

  const baseConfig = {
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.6,
    minTrackingConfidence: 0.6,
  };

  try {
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      ...baseConfig,
      baseOptions: {
        modelAssetPath: modelPath,
        delegate: "GPU",
      },
    });
  } catch (_gpuErr) {
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      ...baseConfig,
      baseOptions: {
        modelAssetPath: modelPath,
        delegate: "CPU",
      },
    });
  }

  return handLandmarker;
}

// --- Kamera Başlat / Durdur ---
async function startCamera() {
  if (peerLockoutReason === "BUSY") {
    showAlert("Oyun şu anda başka bir telefon tarafından kontrol ediliyor", false, true);
    return;
  }

  cameraBtn.disabled = true;
  try {
    await ensureHandLandmarker();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Tarayıcı kamera erişimini desteklemiyor (HTTPS bağlantısı gerekir).");
    }

    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: facingMode },
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 30, max: 60 },
      },
    });

    videoEl.srcObject = mediaStream;
    await videoEl.play();

    canvasEl.width = videoEl.videoWidth || 640;
    canvasEl.height = videoEl.videoHeight || 480;

    isCameraRunning = true;
    isCalibrated = false;
    calibrationDeadlineSec = null;
    smoothedSteering = 0.0;
    smoothedThrottle = 0.0;
    smoothedCursorX = 0.5;
    smoothedCursorY = 0.5;
    hasCursorSample = false;
    isCursorLocked = false;
    lastVideoTime = -1;

    cameraBtn.textContent = "Kamerayı Durdur";
    cameraBtn.classList.add("running");
    calibrateBtn.disabled = false;
    setBanner("İki elinizi kameraya gösterin", false);

    await requestWakeLock();
    rafId = requestAnimationFrame(processFrame);
  } catch (err) {
    setBanner(`Kamera hatası: ${err.message}`, false);
    stopCamera();
  } finally {
    cameraBtn.disabled = false;
  }
}

function stopCamera() {
  isCameraRunning = false;
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }

  if (mediaStream) {
    for (const track of mediaStream.getTracks()) {
      track.stop();
    }
    mediaStream = null;
  }

  videoEl.srcObject = null;
  sendControlPayload("NO_HANDS");
  releaseWakeLock();

  cameraBtn.textContent = "Kamerayı Başlat";
  cameraBtn.classList.remove("running");
  calibrateBtn.disabled = true;

  updateTelemetryUI(0.0, 0.0, null, null, false);
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
}

function triggerManualCalibration() {
  if (!isCameraRunning) {
    return;
  }
  const nowSec = performance.now() * 0.001;
  isCalibrated = false;
  calibrationDeadlineSec = nowSec + CALIBRATION_COUNTDOWN_SEC;
  smoothedSteering = 0.0;
  smoothedThrottle = 0.0;
  sendControlPayload("0.000,0.000,NONE");
  setBanner("KALİBRASYON: 3 sn - İki elinizi düz ve rahat mesafede tutun", false);
}

// --- HUD Güncelleme ---
function setBanner(text, isReady) {
  cameraBanner.textContent = text;
  cameraBanner.className = isReady ? "camera-banner ready" : "camera-banner";
}

function updateTelemetryUI(steering, throttle, handDist, distRatio, isCloseDamped, isPinching = false) {
  const steerSign = steering >= 0 ? "+" : "";
  steerValueEl.textContent = `${steerSign}${steering.toFixed(2)}`;
  throttleValueEl.textContent = throttle.toFixed(2);

  const steerPct = Math.abs(clamp(steering, -1, 1)) * 50;
  if (steering >= 0) {
    steerBarEl.style.left = "50%";
    steerBarEl.style.width = `${steerPct.toFixed(1)}%`;
  } else {
    steerBarEl.style.left = `${(50 - steerPct).toFixed(1)}%`;
    steerBarEl.style.width = `${steerPct.toFixed(1)}%`;
  }

  throttleBarEl.style.width = `${(clamp(throttle, 0, 1) * 100).toFixed(1)}%`;

  if (handDist !== null && distRatio !== null) {
    const dampTag = isCloseDamped ? " [Yakın Koruma]" : "";
    const pinchTag = isPinching ? " [PINCH]" : "";
    distInfoEl.textContent = `Mesafe: ${Math.round(handDist)}px / Ref: ${Math.round(referenceDistance)}px (${distRatio.toFixed(2)})${dampTag}${pinchTag}`;
  } else {
    distInfoEl.textContent = `Mesafe: -- / Ref: ${isCalibrated ? `${Math.round(referenceDistance)}px` : "--"}`;
  }
}

// --- Ana Görüntü İşleme Döngüsü ---
function processFrame(nowMs) {
  if (!isCameraRunning) {
    return;
  }

  const nowSec = nowMs * 0.001;

  if (videoEl.readyState >= 2 && videoEl.currentTime !== lastVideoTime) {
    lastVideoTime = videoEl.currentTime;

    const w = videoEl.videoWidth || canvasEl.width;
    const h = videoEl.videoHeight || canvasEl.height;
    if (canvasEl.width !== w || canvasEl.height !== h) {
      canvasEl.width = w;
      canvasEl.height = h;
    }

    const mirror = facingMode === "user";
    ctx.save();
    if (mirror) {
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(videoEl, 0, 0, w, h);
    ctx.restore();

    const result = handLandmarker.detectForVideo(videoEl, Math.round(nowMs));
    const hands = result && result.landmarks ? result.landmarks : [];

    if (hands.length >= 2) {
      const pinchInfo = detectPinchGesture(hands, w, h, mirror);
      const cursorInfo = updateVirtualCursor(hands, w, h, mirror, pinchInfo);
      const cx = cursorInfo ? cursorInfo.x : smoothedCursorX;
      const cy = cursorInfo ? cursorInfo.y : smoothedCursorY;

      const w0 = hands[0][0];
      const w1 = hands[1][0];

      const p0 = {
        x: (mirror ? 1.0 - w0.x : w0.x) * w,
        y: w0.y * h,
      };
      const p1 = {
        x: (mirror ? 1.0 - w1.x : w1.x) * w,
        y: w1.y * h,
      };

      const leftPt = p0.x <= p1.x ? p0 : p1;
      const rightPt = p0.x <= p1.x ? p1 : p0;

      const dx = rightPt.x - leftPt.x;
      const dy = rightPt.y - leftPt.y;
      const handDistance = Math.hypot(dx, dy);
      const rawAngleDeg = (Math.atan2(dy, dx) * 180.0) / Math.PI;

      if (!isCalibrated && calibrationDeadlineSec === null) {
        calibrationDeadlineSec = nowSec + CALIBRATION_COUNTDOWN_SEC;
      }

      if (calibrationDeadlineSec !== null) {
        const remaining = calibrationDeadlineSec - nowSec;
        if (remaining <= 0.0) {
          zeroAngleDeg = rawAngleDeg;
          referenceDistance = Math.max(handDistance, 1.0);
          smoothedSteering = 0.0;
          smoothedThrottle = mapDistanceRatioToThrottle(1.0);
          isCalibrated = true;
          calibrationDeadlineSec = null;
          setBanner("Kalibrasyon tamamlandı! Sürüş aktif", true);
        } else {
          sendControlPayload(`0.000,0.500,${pinchInfo.gesture},${cx.toFixed(3)},${cy.toFixed(3)}`);
          drawWristOverlay(leftPt, rightPt, "#fbbf24");
          if (cursorInfo) {
            drawCursorOverlay(cursorInfo, w, h);
          }
          const secLeft = Math.ceil(remaining);
          setBanner(`KALİBRASYON: ${secLeft} sn — Düz ve rahat mesafede tutun`, false);
          updateTelemetryUI(0.0, 0.0, handDistance, 1.0, false, pinchInfo.isPinching);
        }
      } else {
        const distRatio = handDistance / Math.max(referenceDistance, 1.0);
        const rawThrottle = mapDistanceRatioToThrottle(distRatio);
        smoothedThrottle =
          THROTTLE_ALPHA * rawThrottle + (1.0 - THROTTLE_ALPHA) * smoothedThrottle;

        const safeMinDist = Math.max(
          MIN_STEERING_DIST_PX,
          referenceDistance * MIN_STEERING_DIST_RATIO
        );
        let isCloseDamped = false;

        if (handDistance <= HARD_FREEZE_DIST_PX) {
          smoothedSteering *= 0.92;
          isCloseDamped = true;
        } else {
          const calibratedAngle = rawAngleDeg - zeroAngleDeg;
          let normalized = clamp(calibratedAngle / MAX_ANGLE_DEG, -1.0, 1.0);

          if (Math.abs(normalized) < DEADZONE) {
            normalized = 0.0;
          }

          let effectiveAlpha = ALPHA;
          if (handDistance < safeMinDist) {
            const trust = clamp(
              (handDistance - HARD_FREEZE_DIST_PX) /
                Math.max(safeMinDist - HARD_FREEZE_DIST_PX, 1.0),
              0.0,
              1.0
            );
            effectiveAlpha = ALPHA * (0.20 + 0.80 * trust);
            normalized *= 0.45 + 0.55 * trust;
            isCloseDamped = true;
          }

          smoothedSteering =
            effectiveAlpha * normalized + (1.0 - effectiveAlpha) * smoothedSteering;
        }

        sendControlPayload(
          `${smoothedSteering.toFixed(3)},${smoothedThrottle.toFixed(3)},${pinchInfo.gesture},${cx.toFixed(3)},${cy.toFixed(3)}`
        );
        drawWristOverlay(leftPt, rightPt, isCloseDamped ? "#22d3ee" : "#34d399");
        if (cursorInfo) {
          drawCursorOverlay(cursorInfo, w, h);
        }
        if (pinchInfo.isPinching && pinchInfo.thumbPt && pinchInfo.indexPt) {
          drawPinchOverlay(pinchInfo.thumbPt, pinchInfo.indexPt);
        }
        if (flashTimeoutId === null) {
          setBanner(
            pinchInfo.isPinching
              ? "PINCH ALGILANDI — İmleç Kilitli (Onay)"
              : "ELLER ALGILANDI — Sürüş & İmleç Aktif",
            true
          );
        }
        updateTelemetryUI(
          smoothedSteering,
          smoothedThrottle,
          handDistance,
          distRatio,
          isCloseDamped,
          pinchInfo.isPinching
        );
      }
    } else if (hands.length === 1) {
      // Tek el modu: Menü/Game Over ekranlarında TV kumandası (Air Mouse) gibi zahmetsiz kullanım
      const pinchInfo = detectPinchGesture(hands, w, h, mirror);
      const cursorInfo = updateVirtualCursor(hands, w, h, mirror, pinchInfo);
      const cx = cursorInfo ? cursorInfo.x : smoothedCursorX;
      const cy = cursorInfo ? cursorInfo.y : smoothedCursorY;

      smoothedSteering = 0.0;
      smoothedThrottle = 0.5;
      if (calibrationDeadlineSec !== null) {
        calibrationDeadlineSec = null;
      }

      sendControlPayload(`0.000,0.500,${pinchInfo.gesture},${cx.toFixed(3)},${cy.toFixed(3)}`);
      if (cursorInfo) {
        drawCursorOverlay(cursorInfo, w, h);
      }
      if (pinchInfo.isPinching && pinchInfo.thumbPt && pinchInfo.indexPt) {
        drawPinchOverlay(pinchInfo.thumbPt, pinchInfo.indexPt);
      }
      if (flashTimeoutId === null) {
        setBanner(
          pinchInfo.isPinching
            ? "PINCH — İmleç Kilitli (Menü Onayı)"
            : "TEK EL — Sanal İmleç Aktif (Sürüş için 2 el gösterin)",
          false
        );
      }
      updateTelemetryUI(0.0, 0.5, null, null, false, pinchInfo.isPinching);
    } else {
      smoothedSteering = 0.0;
      smoothedThrottle = 0.0;
      hasCursorSample = false;
      isCursorLocked = false;
      if (calibrationDeadlineSec !== null) {
        calibrationDeadlineSec = null;
      }
      sendControlPayload("NO_HANDS");
      setBanner("EL BEKLENİYOR — Menü için 1 el, sürüş için 2 el gösterin", false);
      updateTelemetryUI(0.0, 0.0, null, null, false, false);
    }

    fpsFrameCount++;
    if (nowSec - fpsLastSampleSec >= 0.75) {
      const fps = fpsFrameCount / (nowSec - fpsLastSampleSec);
      fpsInfoEl.textContent = `FPS: ${fps.toFixed(0)}`;
      fpsFrameCount = 0;
      fpsLastSampleSec = nowSec;
    }
  }

  rafId = requestAnimationFrame(processFrame);
}

function drawWristOverlay(leftPt, rightPt, lineColor) {
  ctx.save();
  ctx.lineWidth = 5;
  ctx.strokeStyle = lineColor;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(leftPt.x, leftPt.y);
  ctx.lineTo(rightPt.x, rightPt.y);
  ctx.stroke();

  ctx.fillStyle = "#38bdf8";
  ctx.beginPath();
  ctx.arc(leftPt.x, leftPt.y, 10, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#fb7185";
  ctx.beginPath();
  ctx.arc(rightPt.x, rightPt.y, 10, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawPinchOverlay(thumbPt, indexPt) {
  const midX = (thumbPt.x + indexPt.x) * 0.5;
  const midY = (thumbPt.y + indexPt.y) * 0.5;
  ctx.save();
  ctx.lineWidth = 4;
  ctx.strokeStyle = "#fbbf24";
  ctx.fillStyle = "rgba(251, 191, 36, 0.28)";
  ctx.beginPath();
  ctx.arc(midX, midY, 16, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function drawCursorOverlay(cursorInfo, frameWidth, frameHeight) {
  ctx.save();
  // Active Box rehber çerçevesi
  ctx.strokeStyle = "rgba(34, 211, 238, 0.30)";
  ctx.lineWidth = 1.5;
  ctx.setLineDash([6, 6]);
  ctx.strokeRect(
    CURSOR_ACTIVE_BOX.minX * frameWidth,
    CURSOR_ACTIVE_BOX.minY * frameHeight,
    (CURSOR_ACTIVE_BOX.maxX - CURSOR_ACTIVE_BOX.minX) * frameWidth,
    (CURSOR_ACTIVE_BOX.maxY - CURSOR_ACTIVE_BOX.minY) * frameHeight
  );
  ctx.setLineDash([]);

  // İşaret parmağı ucu göstergesi (ortası boş, kenar çizgili daire)
  if (cursorInfo.fingerPt) {
    ctx.lineWidth = 3;
    ctx.strokeStyle = cursorInfo.locked ? "#fbbf24" : "#22d3ee";
    ctx.beginPath();
    ctx.arc(cursorInfo.fingerPt.x, cursorInfo.fingerPt.y, 12, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.restore();
}

// --- Olay Dinleyicileri ---
cameraBtn.addEventListener("click", () => {
  if (isCameraRunning) {
    stopCamera();
    setBanner("Kamera durduruldu", false);
  } else {
    startCamera();
  }
});

calibrateBtn.addEventListener("click", triggerManualCalibration);

flipCamBtn.addEventListener("click", async () => {
  facingMode = facingMode === "user" ? "environment" : "user";
  if (isCameraRunning) {
    stopCamera();
    await startCamera();
  }
});

roomPill.addEventListener("click", () => {
  showAlert("Bağlanmak istediğiniz 4 haneli oda kodunu girin:", true, false);
  roomInput.focus();
});

roomInput.addEventListener("input", () => {
  roomInput.value = sanitizeRoomCode(roomInput.value);
});

roomInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    roomConnectBtn.click();
  }
});

roomConnectBtn.addEventListener("click", () => {
  const entered = sanitizeRoomCode(roomInput.value);
  if (entered.length !== 4) {
    showAlert("Lütfen geçerli 4 haneli bir oda kodu girin (ör. 4829):", true, false);
    return;
  }
  currentRoomCode = entered;
  hideAlert();
  connectToRoom();
});

retryBtn.addEventListener("click", () => {
  hideAlert();
  connectToRoom();
});

window.addEventListener("beforeunload", () => {
  sendControlPayload("NO_HANDS");
  teardownPeerConnection();
  if (peer) {
    try {
      peer.destroy();
    } catch (_err) {
      // Ignore destroy error
    }
  }
});

connectToRoom();
