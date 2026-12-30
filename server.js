import express from "express";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.use(express.json());

const PORT = process.env.PORT || 3000;

// Sajikan frontend & file runtime MediaPipe langsung secara lokal
app.use(express.static(path.join(__dirname, "public")));
app.use(
  "/vendor/mediapipe",
  express.static(path.join(__dirname, "node_modules/@mediapipe/tasks-vision"))
);

// Endpoint health check sederhana
app.get("/api/health", (_req, res) => {
  res.json({ ok: true, mode: "rule-based" });
});

// Sementara pakai rule-based JS (tanpa LLM)
app.post("/api/smooth", (req, res) => {
  const { tokens, mode = "santai", expressions = [] } = req.body ?? {};

  if (!Array.isArray(tokens) || tokens.length === 0) {
    return res.status(400).json({ message: "tokens harus berupa array berisi kata" });
  }

  const cleanTokens = tokens
    .map((t) => String(t).trim())
    .filter(Boolean)
    .slice(0, 40);

  if (cleanTokens.length === 0) {
    return res.status(400).json({ message: "Tidak ada token valid" });
  }

  const startedAt = Date.now();

  // Gabungkan token menjadi huruf kecil lalu kapital huruf pertama
  let sentence = cleanTokens.join(" ").toLowerCase();
  sentence = sentence.charAt(0).toUpperCase() + sentence.slice(1);

  // Penyesuaian sederhana mode formal
  if (mode === "formal") {
    sentence = sentence
      .replace(/\bhalo\b/gi, "Halo")
      .replace(/\bsaya\b/gi, "saya")
      .replace(/\bmau\b/gi, "ingin");
    sentence = sentence.charAt(0).toUpperCase() + sentence.slice(1);
  }

  // Penyesuaian tanda baca dari ekspresi wajah (FaceLandmarker)
  const isQuestion =
    expressions.includes("alis_naik") || expressions.includes("alis_mengerut");
  const punctuation = isQuestion ? "?" : ".";

  if (!/[.!?]$/.test(sentence)) {
    sentence += punctuation;
  }

  return res.json({
    mode,
    engine: "rule-based",
    tokens: cleanTokens,
    expressions,
    sentence,
    durationMs: Date.now() - startedAt,
  });
});

app.listen(PORT, () => {
  console.log(`Server berjalan di http://localhost:${PORT} (mode rule-based tanpa LLM)`);
});