const $ = (id) => document.getElementById(id);
const BASE = "";

const verdictClass = (v) => (v === "PASS" ? "v-PASS" : v === "FLAG" ? "v-FLAG" : v === "BLOCK" ? "v-BLOCK" : "v-BUFFERING");

function fmtScore(x) {
  if (x === null || x === undefined) return "—";
  return (typeof x === "number" ? x : parseFloat(x)).toFixed(3);
}

function pushHistory(source, verdict, score) {
  const tb = $("history").querySelector("tbody");
  const row = document.createElement("tr");
  const now = new Date().toLocaleTimeString();
  const safe = String(source).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);
  row.innerHTML = `
    <td>${tb.childElementCount + 1}</td>
    <td>${safe}</td>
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

scoreBtn.addEventListener("click", async () => {
  if (!chosenFile) return;
  scoreBtn.disabled = true;
  fileResult.innerHTML = `<span class="v-BUFFERING">scoring…</span>`;
  const fd = new FormData();
  fd.append("file", chosenFile);
  try {
    const resp = await fetch(`${BASE}/score`, { method: "POST", body: fd });
    if (!resp.ok) throw new Error(await resp.text());
    const d = await resp.json();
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
    pushHistory(chosenFile.name, d.verdict, d.max_score);
  } catch (err) {
    fileResult.innerHTML = `<span class="v-BLOCK">error: ${err.message}</span>`;
  } finally {
    scoreBtn.disabled = false;
  }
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
  const fd = new FormData();
  const resp = await fetch(u);
  const blob = await resp.blob();
  fd.append("file", blob, u.split("/").pop());
  scoreBtn.disabled = false;
  fileResult.innerHTML = `<span class="v-BUFFERING">scoring ${u.split("/").pop()}…</span>`;
  try {
    const r = await fetch(`${BASE}/score`, { method: "POST", body: fd });
    const d = await r.json();
    fileResult.innerHTML = `
      <div class="big ${verdictClass(d.verdict)}">${d.verdict}</div>
      <div>mean ${fmtScore(d.mean_score)} · max ${fmtScore(d.max_score)} · ${d.n_chunks} chunks</div>
      <div class="chart">${d.chunks
        .map(
          (c) =>
            `<div class="bar-row ${c.verdict === "BLOCK" ? "bad" : ""}">
               <span>${c.start_sec}s</span>
               <div class="bar"><i style="width:${(c.spoof_score * 100).toFixed(0)}%"></i></div>
               <span>${fmtScore(c.spoof_score)} · ${c.verdict}</span>
             </div>`
        )
        .join("")}</div>`;
    pushHistory(`corpus/${u.split("/").pop()}`, d.verdict, d.max_score);
  } catch (err) {
    fileResult.innerHTML = `<span class="v-BLOCK">error: ${err.message}</span>`;
  }
});

/* ---------- live microphone ---------- */
const micBtn = $("micBtn");
const micCounter = $("micCounter");
const micResult = $("micResult");
const micChart = $("micChart");

let ws = null;
let audioCtx = null;
let stream = null;
let recorder = null;
let interval = null;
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

  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/stream`);
  ws.onopen = () => micResult.innerHTML = `<span class="v-BUFFERING">connected — speak now…</span>`;
  ws.onmessage = (e) => {
    const d = JSON.parse(e.data);
    if (d.verdict === "BUFFERING") {
      micCounter.textContent = `buffering ${d.buffered_sec ?? 0}s`;
      return;
    }
    liveCount += 1;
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

micBtn.addEventListener("click", startMic);