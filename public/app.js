import {
  FilesetResolver,
  HandLandmarker,
  FaceLandmarker,
} from "/vendor/mediapipe/vision_bundle.mjs";

const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");

const showHandsEl = document.getElementById("showHands");
const showFaceEl = document.getElementById("showFace");
const statusBadgeEl = document.getElementById("statusBadge");
const liveGestureEl = document.getElementById("liveGesture");
const handStateEl = document.getElementById("handState");
const faceStateEl = document.getElementById("faceState");
const expressionBoxEl = document.getElementById("expressionBox");
const tokenBufferEl = document.getElementById("tokenBuffer");
const outputSentenceEl = document.getElementById("outputSentence");
const latencyInfoEl = document.getElementById("latencyInfo");

const btnStart = document.getElementById("btnStart");
const btnStop = document.getElementById("btnStop");
const btnSmooth = document.getElementById("btnSmooth");
const btnClear = document.getElementById("btnClear");
const btnSpeak = document.getElementById("btnSpeak");
const modeSelect = document.getElementById("modeSelect");
const autoSpeak = document.getElementById("autoSpeak");

const HOLD_MS = 900;
const RELEASE_MS = 450;
const IDLE_MS = 2500;
const FACE_INTERVAL_MS = 100; // ~10 FPS supaya ringan di CPU

let handLandmarker = null;
let faceLandmarker = null;
let stream = null;
let rafId = null;
let running = false;
let lastVideoTime = -1;
let lastFaceCheck = 0;

let activeExpressions = [];
let tokenBuffer = [];
let sessionExpressions = new Set();

let candidateGesture = null;
let candidateStart = 0;
let lastCommittedGesture = null;
let lastSeenGestureAt = 0;
let idleTimer = null;
let isProcessing = false;
let lastSentence = "";

let lastFaceLandmarks = null;

// Indeks titik penting MediaPipe FaceLandmarker untuk pewarnaan kontur
const BROW_INDICES = new Set([
  70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
]);
const EYE_INDICES = new Set([
  33, 133, 159, 145, 362, 263, 386, 374, 468, 473,
]);
const MOUTH_INDICES = new Set([
  61, 291, 0, 17, 13, 14, 78, 308,
]);

function drawFaceLandmarks(faceLandmarks) {
  if (!faceLandmarks || faceLandmarks.length === 0) return;
  const lmList = faceLandmarks[0];

  for (let i = 0; i < lmList.length; i++) {
    const lm = lmList[i];
    const x = lm.x * canvas.width;
    const y = lm.y * canvas.height;

    let color = "rgba(148, 163, 184, 0.45)"; // titik wajah umum (abu transparan)
    let radius = 1.2;

    if (BROW_INDICES.has(i)) {
      color = "#facc15"; // alis (kuning)
      radius = 2.6;
    } else if (EYE_INDICES.has(i)) {
      color = "#38bdf8"; // mata & iris (biru muda)
      radius = 2.6;
    } else if (MOUTH_INDICES.has(i)) {
      color = "#f43f5e"; // mulut/bibir (merah muda)
      radius = 2.8;
    }

    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  }
}


async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.ok) {
      statusBadgeEl.textContent = "Backend siap (rule-based)";
      statusBadgeEl.className = "badge badge-ok";
    }
  } catch {
    statusBadgeEl.textContent = "Backend mati";
    statusBadgeEl.className = "badge badge-err";
  }
}

async function initModels() {
  const vision = await FilesetResolver.forVisionTasks("/vendor/mediapipe/wasm");

  // 1. HandLandmarker (Wajib)
  if (!handLandmarker) {
    try {
      handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "/models/hand_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numHands: 2,
      });
      handStateEl.textContent = "Aktif (GPU)";
    } catch {
      handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "/models/hand_landmarker.task",
          delegate: "CPU",
        },
        runningMode: "VIDEO",
        numHands: 2,
      });
      handStateEl.textContent = "Aktif (CPU)";
    }
  }

  // 2. FaceLandmarker (Opsional - tidak akan crash jika file .task belum ada)
  if (!faceLandmarker) {
    try {
      faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "/models/face_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numFaces: 1,
        outputFaceBlendshapes: true,
      });
      faceStateEl.textContent = "Aktif (GPU)";
    } catch {
      try {
        faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "/models/face_landmarker.task",
            delegate: "CPU",
          },
          runningMode: "VIDEO",
          numFaces: 1,
          outputFaceBlendshapes: true,
        });
        faceStateEl.textContent = "Aktif (CPU)";
      } catch {
        faceLandmarker = null;
        faceStateEl.textContent = "Model belum ada (skip)";
        expressionBoxEl.innerHTML = `<span class="muted">Taruh face_landmarker.task di public/models/ untuk tes mimik wajah.</span>`;
      }
    }
  }
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function klasifikasiGestureSederhana(lm) {
  const wrist = lm[0];
  const thumbExtended =
    dist(lm[4], lm[17]) > dist(lm[3], lm[17]) * 1.1 &&
    dist(lm[4], lm[17]) > dist(lm[2], lm[17]) * 1.2;
  const indexExtended = dist(lm[8], wrist) > dist(lm[6], wrist) * 1.12;
  const middleExtended = dist(lm[12], wrist) > dist(lm[10], wrist) * 1.12;
  const ringExtended = dist(lm[16], wrist) > dist(lm[14], wrist) * 1.12;
  const pinkyExtended = dist(lm[20], wrist) > dist(lm[18], wrist) * 1.12;

  const key = [
    thumbExtended ? 1 : 0,
    indexExtended ? 1 : 0,
    middleExtended ? 1 : 0,
    ringExtended ? 1 : 0,
    pinkyExtended ? 1 : 0,
  ].join("");

  const mapping = {
    "11111": "HALO",
    "01000": "SAYA",
    "01100": "MAU",
    "10000": "MINUM",
    "01110": "BANTU",
    "01111": "TOLONG",
    "00000": "TERIMA KASIH",
  };

  return mapping[key] || null;
}

function bacaEkspresi(faceResult) {
  const categories = faceResult?.faceBlendshapes?.[0]?.categories;
  if (!categories) return [];

  const s = Object.fromEntries(categories.map((c) => [c.categoryName, c.score]));
  const avg = (a, b) => (s[a] + s[b]) / 2;

  const markers = [];
  if (s.browInnerUp > 0.35 || avg("browOuterUpLeft", "browOuterUpRight") > 0.35) {
    markers.push("alis_naik");
  }
  if (avg("browDownLeft", "browDownRight") > 0.35) {
    markers.push("alis_mengerut");
  }
  if (avg("eyeWideLeft", "eyeWideRight") > 0.45) {
    markers.push("mata_melebar");
  }
  if (avg("mouthSmileLeft", "mouthSmileRight") > 0.4) {
    markers.push("tersenyum");
  }
  if (avg("mouthFrownLeft", "mouthFrownRight") > 0.35) {
    markers.push("cemberut");
  }
  if (s.jawOpen > 0.4) {
    markers.push("mulut_terbuka");
  }

  return markers;
}

function renderExpressions(list) {
  if (!faceLandmarker) return;
  if (list.length === 0) {
    expressionBoxEl.innerHTML = `<span class="muted">Netral</span>`;
    return;
  }
  expressionBoxEl.innerHTML = list
    .map((e) => `<span class="expr-chip">${e}</span>`)
    .join("");
}

function drawAllLandmarks(hands) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!hands || hands.length === 0) return;

  for (const landmarks of hands) {
    for (let i = 0; i < landmarks.length; i++) {
      const lm = landmarks[i];
      const x = lm.x * canvas.width;
      const y = lm.y * canvas.height;
      ctx.beginPath();
      ctx.arc(x, y, i === 0 || [4, 8, 12, 16, 20].includes(i) ? 6 : 4, 0, Math.PI * 2);
      ctx.fillStyle = [4, 8, 12, 16, 20].includes(i) ? "#38bdf8" : "#22c55e";
      ctx.fill();
    }
  }
}

function renderTokens() {
  if (tokenBuffer.length === 0) {
    tokenBufferEl.innerHTML = `<span class="muted">Belum ada token...</span>`;
    return;
  }
  tokenBufferEl.innerHTML = tokenBuffer
    .map((t) => `<span class="token-chip">${t}</span>`)
    .join("");
}

function scheduleIdleFlush() {
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => {
    if (tokenBuffer.length > 0 && !isProcessing) {
      smoothTokens(tokenBuffer);
    }
  }, IDLE_MS);
}

function pushToken(token) {
  tokenBuffer.push(token);
  activeExpressions.forEach((e) => sessionExpressions.add(e));
  renderTokens();
  scheduleIdleFlush();
}

function speakText(text) {
  if (!("speechSynthesis" in window) || !text) return;
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  utter.lang = "id-ID";
  const voices = window.speechSynthesis.getVoices();
  const idVoice = voices.find((v) => v.lang.toLowerCase().startsWith("id"));
  if (idVoice) utter.voice = idVoice;
  window.speechSynthesis.speak(utter);
}

async function smoothTokens(tokens) {
  if (isProcessing || tokens.length === 0) return;
  isProcessing = true;
  clearTimeout(idleTimer);

  try {
    const res = await fetch("/api/smooth", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tokens: [...tokens],
        mode: modeSelect.value,
        expressions: [...sessionExpressions],
      }),
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.message || "Gagal memproses");

    lastSentence = data.sentence;
    outputSentenceEl.textContent = data.sentence;
    latencyInfoEl.textContent = `${data.engine} · ${data.durationMs} ms`;
    btnSpeak.disabled = false;

    if (tokens === tokenBuffer) {
      tokenBuffer = [];
      sessionExpressions.clear();
      renderTokens();
    }

    if (autoSpeak.checked) speakText(data.sentence);
  } catch (err) {
    outputSentenceEl.textContent = `Error: ${err.message}`;
  } finally {
    isProcessing = false;
  }
}

function loop() {
  if (!running) return;
  const now = performance.now();

  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // 1. Deteksi tangan tiap frame
    let lm = null;
    if (handLandmarker) {
      const handResult = handLandmarker.detectForVideo(video, now);
      if (showHandsEl.checked) {
        drawAllLandmarks(handResult.landmarks);
      }
      lm = handResult.landmarks?.[0] || null;
    } else {
      liveGestureEl.textContent = "Kamera aktif (tanpa model tangan)";
    }

    // 2. Deteksi wajah tiap ~100 ms, simpan landmark terakhir
    if (faceLandmarker && now - lastFaceCheck >= FACE_INTERVAL_MS) {
      lastFaceCheck = now;
      const faceResult = faceLandmarker.detectForVideo(video, now);
      lastFaceLandmarks = faceResult.faceLandmarks || null;
      activeExpressions = bacaEkspresi(faceResult);
      renderExpressions(activeExpressions);
    }

    // Gambar titik wajah memakai hasil terakhir supaya tidak berkedip
    if (showFaceEl.checked && lastFaceLandmarks) {
      drawFaceLandmarks(lastFaceLandmarks);
    }

    // 3. Klasifikasi gesture tangan (tetap sama seperti sebelumnya)
    if (handLandmarker) {
      if (lm) {
        const gesture = klasifikasiGestureSederhana(lm);
        if (gesture) {
          lastSeenGestureAt = now;
          if (gesture !== candidateGesture) {
            candidateGesture = gesture;
            candidateStart = now;
          }
          const elapsed = now - candidateStart;
          const pct = Math.min(100, Math.round((elapsed / HOLD_MS) * 100));

          if (elapsed >= HOLD_MS && gesture !== lastCommittedGesture) {
            pushToken(gesture);
            lastCommittedGesture = gesture;
            liveGestureEl.textContent = `Masuk buffer: ${gesture}`;
          } else if (gesture === lastCommittedGesture) {
            liveGestureEl.textContent = `Tercatat: ${gesture}`;
          } else {
            liveGestureEl.textContent = `Tahan: ${gesture} (${pct}%)`;
          }
        } else {
          liveGestureEl.textContent = "Pose belum dikenal";
          candidateGesture = null;
          if (now - lastSeenGestureAt > RELEASE_MS) lastCommittedGesture = null;
        }
      } else {
        liveGestureEl.textContent = "Arahkan tangan ke kamera";
        candidateGesture = null;
        if (now - lastSeenGestureAt > RELEASE_MS) lastCommittedGesture = null;
      }
    }
  }

  rafId = requestAnimationFrame(loop);
}

async function startCamera() {
  btnStart.disabled = true;
  liveGestureEl.textContent = "Memuat model MediaPipe...";

  try {
    await initModels();
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: "user" },
      audio: false,
    });

    video.srcObject = stream;
    await video.play();

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    running = true;
    lastVideoTime = -1;
    btnStop.disabled = false;
    liveGestureEl.textContent = "Arahkan tangan ke kamera";
    rafId = requestAnimationFrame(loop);
  } catch (err) {
    liveGestureEl.textContent = `Gagal memulai: ${err.message}`;
    btnStart.disabled = false;
  }
}

function stopCamera() {
  running = false;
  if (rafId) cancelAnimationFrame(rafId);
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  btnStart.disabled = false;
  btnStop.disabled = true;
  liveGestureEl.textContent = "Kamera mati";
}

btnStart.addEventListener("click", startCamera);
btnStop.addEventListener("click", stopCamera);
btnSmooth.addEventListener("click", () => {
  if (tokenBuffer.length > 0) smoothTokens(tokenBuffer);
});
btnClear.addEventListener("click", () => {
  clearTimeout(idleTimer);
  tokenBuffer = [];
  sessionExpressions.clear();
  renderTokens();
});
btnSpeak.addEventListener("click", () => speakText(lastSentence));

checkHealth();