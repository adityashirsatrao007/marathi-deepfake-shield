const $ = (id) => document.getElementById(id);
const BASE = "";

// If the server requires MDS_TOKEN, open the dashboard as /#token=<value>.
const TOKEN = new URLSearchParams(location.hash.slice(1)).get("token") || "";
const AUTH = TOKEN ? { Authorization: `Bearer ${TOKEN}` } : {};

const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[c]);

const verdictClass = (v) => (v === "PASS" ? "v-PASS" : v === "FLAG" ? "v-FLAG" : v === "BLOCK" ? "v-BLOCK" : "v-BUFFERING");

function fmtScore(x) {
  if (x === null || x === undefined) return "—";
  return (typeof x === "number" ? x : parseFloat(x)).toFixed(3);
}

let historyCount = 0;
function pushHistory(source, verdict, score) {
  const tb = $("history").querySelector("tbody");
  const row = document.createElement("tr");
  const now = new Date().toLocaleTimeString();
  row.innerHTML = `
    <td>${++historyCount}</td>
    <td>${escapeHtml(source)}</td>
    <td class="${verdictClass(verdict)}"><strong>${verdict}</strong></td>
    <td>${fmtScore(score)}</td>
    <td>${now}</td>`;
  tb.prepend(row);
  while (tb.childElementCount > 8) tb.lastChild.remove();
}

/* ---------- health ---------- */
const health = $("health");
fetch(`${BASE}/health`)
  .then((r) => (r.ok ? r.json() : Promise.reject(r)))
  .then((d) => {
    health.className = "status ok";
    health.innerHTML = `<span class="dot"></span> server OK · ${d.device} · ${d.model}`;
  })
  .catch(() => {
    health.className = "status bad";
    health.innerHTML = `<span class="dot"></span> server unreachable — is the API running on :8000?`;
  });

/* ---------- file scoring ---------- */
const fileInput = $("fileInput");
const scoreBtn = $("scoreBtn");
const player = $("player");
const fileResult = $("fileResult");

let chosenFile = null;
fileInput.addEventListener("change", (e) => {
  chosenFile = e.target.files[0] || null;
  scoreBtn.disabled = !chosenFile;
  player.style.display = chosenFile ? "" : "none";
  if (chosenFile) {
    player.src = URL.createObjectURL(chosenFile);
  }
  fileResult.innerHTML = "";
});

async function scoreBlob(blob, filename, source) {
  fileResult.innerHTML = `<span class="v-BUFFERING">scoring ${escapeHtml(filename)}…</span>`;
  const fd = new FormData();
  fd.append("file", blob, filename);
  try {
    const resp = await fetch(`${BASE}/score`, { method: "POST", body: fd, headers: AUTH });
    const d = await resp.json();
    if (!resp.ok) throw new Error(d.error || `HTTP ${resp.status}`);
    const chunkRows = d.chunks
      .map(
        (c) =>
          `<div class="bar-row ${c.verdict === "BLOCK" ? "bad" : ""}">
             <span>${c.start_sec}s</span>
             <div class="bar"><i style="width:${(c.spoof_score * 100).toFixed(0)}%"></i></div>
             <span>${fmtScore(c.spoof_score)} · ${c.verdict}</span>
           </div>`
      )
      .join("");
    fileResult.innerHTML = `
      <div class="big ${verdictClass(d.verdict)}">${d.verdict}</div>
      <div>mean ${fmtScore(d.mean_score)} · max ${fmtScore(d.max_score)} · ${d.n_chunks} chunks · ${d.duration_sec}s</div>
      <div class="chart">${chunkRows}</div>`;
    pushHistory(source, d.verdict, d.max_score);
  } catch (err) {
    fileResult.innerHTML = `<span class="v-BLOCK">error: ${escapeHtml(err.message)}</span>`;
  }
}

scoreBtn.addEventListener("click", async () => {
  if (!chosenFile) return;
  scoreBtn.disabled = true;
  await scoreBlob(chosenFile, chosenFile.name, chosenFile.name);
  scoreBtn.disabled = false;
});

/* ---------- corpus quick-pick ---------- */
const corpusSel = $("corpusSel");
fetch(`${BASE}/files`)
  .then((r) => r.json())
  .then((d) => {
    const mk = (group) =>
      d[group].map((u) => {
        const o = document.createElement("option");
        o.value = u;
        o.textContent = `[${group}] ${u.split("/").pop()}`;
        return o;
      });
    [...mk("real"), ...mk("fake")].forEach((o) => corpusSel.add(o));
  })
  .catch(() => {});

corpusSel.addEventListener("change", async () => {
  const u = corpusSel.value;
  if (!u) return;
  player.src = u;
  player.style.display = "";
  player.play().catch(() => {});
  const name = u.split("/").pop();
  await scoreBlob(await (await fetch(u)).blob(), name, `corpus/${name}`);
});

/* ---------- live microphone ---------- */
const micBtn = $("micBtn");
const micCounter = $("micCounter");
const micResult = $("micResult");
const micChart = $("micChart");

let ws = null;
let audioCtx = null;
let stream = null;
let liveCount = 0;

async function startMic() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) {
    micResult.innerHTML = `<span class="v-BLOCK">mic denied: ${e.message}</span>`;
    return;
  }
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const src = audioCtx.createMediaStreamSource(stream);
  const dest = audioCtx.createScriptProcessor(4096, 1, 1);
  src.connect(dest);
  dest.connect(audioCtx.destination);

  // Browsers usually capture at 44.1 or 48 kHz; the server resamples to 16 kHz.
  const params = new URLSearchParams({ sample_rate: audioCtx.sampleRate });
  if (TOKEN) params.set("token", TOKEN);
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/stream?${params}`);
  ws.onopen = () => micResult.innerHTML = `<span class="v-BUFFERING">connected — speak now…</span>`;
  ws.onmessage = (e) => {
    const d = JSON.parse(e.data);
    if (d.verdict === "BUFFERING") {
      micCounter.textContent = `buffering ${d.buffered_sec ?? 0}s`;
      return;
    }
    if (d.verdict === "SILENCE") {
      micCounter.textContent = "no speech heard";
      return;
    }
    if (d.error) return;
    liveCount += 1;
    micResult.innerHTML = "";
    micCounter.innerHTML = `<span class="${verdictClass(d.verdict)}">${d.verdict}</span>`;
    micCounter.style.fontSize = "2rem";
    pushHistory("mic", d.verdict, d.spoof_score);
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span>${liveCount}</span>
      <div class="bar"><i style="width:${(d.spoof_score * 100).toFixed(0)}%"></i></div>
      <span>${fmtScore(d.spoof_score)}</span>`;
    micChart.prepend(row);
    while (micChart.childElementCount > 8) micChart.lastChild.remove();
  };

  dest.onaudioprocess = (ev) => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      const in32 = ev.inputBuffer.getChannelData(0);
      const pcm = new Int16Array(in32.length);
      for (let i = 0; i < in32.length; i++) pcm[i] = Math.max(-1, Math.min(1, in32[i])) * 32767;
      ws.send(pcm.buffer);
    }
  };

  micBtn.textContent = "Stop mic";
  micBtn.classList.add("stop");
  micBtn.onclick = stopMic;
}

function stopMic() {
  if (ws) ws.close();
  if (audioCtx) audioCtx.close();
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null; audioCtx = null; ws = null;
  micBtn.textContent = "Start mic";
  micBtn.classList.remove("stop");
  micBtn.onclick = startMic;
  micCounter.innerHTML = `<span class="v-BUFFERING">stopped</span>`;
}

micBtn.onclick = startMic;