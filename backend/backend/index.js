// Express gateway: serves the UI, validates input, and forwards to the Python model service.
// No shell commands are executed (the old version built a command string from user input).
const express = require("express");
const cors = require("cors");
const path = require("path");

const FEATURES = {
  study_hours: [0, 16], sleep_hours: [0, 14], breaks: [0, 15],
  stress_level: [1, 10], exercise_hours: [0, 6], deadlines_week: [0, 12],
};
const ML_URL = process.env.ML_URL || "http://127.0.0.1:8000";

function validate(body) {
  const clean = {};
  for (const [name, [lo, hi]] of Object.entries(FEATURES)) {
    const v = Number(body?.[name]);
    if (body?.[name] === undefined || body[name] === "" || !Number.isFinite(v)) return { error: `${name} must be a number` };
    if (v < lo || v > hi) return { error: `${name} must be between ${lo} and ${hi}` };
    clean[name] = v;
  }
  return { clean };
}

const app = express();
app.use(cors());
app.use(express.json({ limit: "10kb" }));
app.use(express.static(path.join(__dirname, "..", "frontend")));

app.get("/api/health", async (_req, res) => {
  try {
    const r = await fetch(`${ML_URL}/health`);
    res.json({ gateway: "ok", ml: await r.json() });
  } catch {
    res.status(503).json({ gateway: "ok", ml: "unreachable" });
  }
});

app.post("/api/predict", async (req, res) => {
  const { clean, error } = validate(req.body);
  if (error) return res.status(400).json({ error });
  try {
    const r = await fetch(`${ML_URL}/predict`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(clean),
    });
    const data = await r.json();
    res.status(r.ok ? 200 : 502).json(data);
  } catch {
    res.status(503).json({ error: "Model service unavailable" });
  }
});

module.exports = app;
if (require.main === module) {
  const port = process.env.PORT || 3000;
  app.listen(port, () => console.log(`Gateway on http://localhost:${port} -> ML at ${ML_URL}`));
}
