"""NeuroQ-Grid Infinite-Horizon Streaming Research Cockpit.

Runs continuous monotonic time (t = 0 -> inf) with zero episode resets:
  - Persistent 48-neuron Dale's Law ALIF Reservoir & Three-Factor R-STDP plasticity
  - Incremental Surrogate-Gradient BPTT learning every 2.0s chunk
  - Live Warm-Started 10-Qubit Ising QAOA re-optimization & Open-Quantum Kraus monitor
  - Real-time interactive Crisis Injectors (AI Surge, Line Trip, FDIA Cyber Attack)
"""

from __future__ import annotations

import threading

from flask import Flask, jsonify, render_template_string, request

from neuroq_grid.neuromorphic.live_session import ContinuousNeuroQStream


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NeuroQ-Grid | Infinite Continuous Neuromorphic-Quantum Research Cockpit</title>
<style>
  :root {
    --bg: #050811; --panel: #0c1322; --panel2: #121c33; --border: #1e293b;
    --cyan: #00e5ff; --pink: #ff2e93; --lime: #39ff14; --amber: #ffb300;
    --violet: #a855f7; --fg: #e2e8f0; --muted: #94a3b8;
  }
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, -apple-system, monospace; }
  body { margin: 0; background: var(--bg); color: var(--fg); padding: 12px 16px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 10px; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 10px;
  }
  h1 { margin: 0; font-size: 1.15rem; color: var(--cyan); letter-spacing: 0.8px; }
  .sub { font-size: 0.74rem; color: var(--muted); margin-top: 2px; }
  .controls { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
  select, button {
    background: var(--panel2); color: var(--fg); border: 1px solid #334155;
    padding: 6px 10px; border-radius: 6px; font-weight: 600; font-size: 0.77rem; cursor: pointer;
  }
  button.primary { border-color: var(--cyan); background: linear-gradient(135deg, #00e5ff28, #a855f730); }
  button.warn { border-color: var(--amber); color: var(--amber); }
  button.danger { border-color: var(--pink); color: #fda4af; }
  button.active-toggle { border-color: var(--lime); color: var(--lime); }
  button:hover { border-color: var(--cyan); background: var(--cyan); color: #04070f; }
  .pill {
    padding: 5px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 700;
    border: 1px solid var(--lime); color: var(--lime); background: #39ff1414;
  }
  .playback {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px; background: var(--panel);
    border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px; margin-bottom: 10px;
  }
  .kpis { display: grid; grid-template-columns: repeat(8, 1fr); gap: 8px; margin-bottom: 10px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 8px 9px; }
  .kpi .lbl { font-size: 0.63rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.3px; }
  .kpi .val { font-size: 1.02rem; font-weight: 700; margin-top: 2px; color: var(--lime); }

  .hero { display: grid; grid-template-columns: 1.38fr 1fr; gap: 10px; margin-bottom: 10px; }
  .row3 { display: grid; grid-template-columns: 1.05fr 1fr 1fr; gap: 10px; margin-bottom: 10px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px; }
  .card-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; gap: 8px; }
  .card h2 { margin: 0; font-size: 0.83rem; color: var(--cyan); letter-spacing: 0.3px; }
  .hint { font-size: 0.69rem; color: var(--muted); font-family: monospace; }
  canvas, svg { width: 100%; display: block; background: #070b15; border-radius: 6px; border: 1px solid #1e293b; }
  .legend { display: flex; gap: 12px; flex-wrap: wrap; font-size: 0.70rem; color: var(--muted); margin-top: 5px; }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }
  .math-box {
    background: #070b15; border: 1px solid #1e293b; border-radius: 6px; padding: 9px 11px;
    font-family: monospace; font-size: 0.74rem; line-height: 1.5; color: #cbd5e1; height: 225px; overflow-y: auto;
  }
  .math-box b { color: var(--cyan); }
  .math-box em { color: var(--amber); font-style: normal; }
  @media (max-width: 1250px) {
    .kpis { grid-template-columns: repeat(4, 1fr); }
    .hero, .row3 { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>NEUROQ-GRID // INFINITE CONTINUOUS NEUROMORPHIC-QUANTUM RESEARCH COCKPIT</h1>
    <div class="sub">Infinite Non-Resetting Time (t &rarr; &infin;) &bull; Persistent Surrogate BPTT + Three-Factor R-STDP &bull; 10-Qubit QAOA &bull; IEEE 14-Bus RK4</div>
  </div>
  <div class="controls">
    <button class="warn" onclick="queueEvent('ai_surge')">&#9889; INJECT AI SURGE</button>
    <button class="warn" onclick="queueEvent('line_trip')">&#128268; TRIP LINE</button>
    <button class="danger" onclick="queueEvent('fdia')">&#128737; FDIA CYBER ATTACK</button>
    <button class="primary" onclick="queueEvent('reclose_lines')">RECLOSE LINES</button>
    <button class="danger" onclick="resetBrain()">RESET BRAIN</button>
    <span class="pill" id="phaseBadge">STREAMING LIVE (&infin;)</span>
  </div>
</header>

<div class="playback">
  <button onclick="togglePlay()" id="playBtn" class="active-toggle">STREAMING: ON</button>
  <select id="speedSel" onchange="setSpeed()">
    <option value="0.5">0.5x Speed</option>
    <option value="1" selected>1.0x Real-Time</option>
    <option value="2">2.0x Fast</option>
  </select>
  <label class="hint" style="display:flex;align-items:center;gap:6px;">
    NISQ Quantum Noise p=<span id="noiseLbl">0.02</span>
    <input type="range" id="noiseSlider" min="0" max="0.12" step="0.01" value="0.02" style="width:90px;" oninput="document.getElementById('noiseLbl').textContent=parseFloat(this.value).toFixed(2)" />
  </label>
  <span class="hint" style="margin-left:auto;font-size:0.84rem;color:#e2e8f0;" id="timeLabel">t = 0.00s (Continuous) | Chunks: 0 | Buffer: 0</span>
</div>

<div class="kpis">
  <div class="kpi"><div class="lbl">Continuous Time</div><div class="val" id="k_time" style="color:var(--cyan)">0.00 s</div></div>
  <div class="kpi"><div class="lbl">Live Grid Freq</div><div class="val" id="k_nq">60.00 Hz</div></div>
  <div class="kpi"><div class="lbl">BPTT Loss (Live)</div><div class="val" id="k_loss" style="color:var(--amber)">--</div></div>
  <div class="kpi"><div class="lbl">Warm QAOA Ratio</div><div class="val" id="k_qaoa" style="color:var(--lime)">--</div></div>
  <div class="kpi"><div class="lbl">Grad ||&nabla;H|| Warm</div><div class="val" id="k_grad" style="color:var(--violet)">--</div></div>
  <div class="kpi"><div class="lbl">Entanglement S(A:B)</div><div class="val" id="k_ent" style="color:var(--cyan)">--</div></div>
  <div class="kpi"><div class="lbl">Kraus Purity Tr(&rho;&sup2;)</div><div class="val" id="k_pur" style="color:var(--pink)">--</div></div>
  <div class="kpi"><div class="lbl">SOP Bio-Energy Gain</div><div class="val" id="k_energy" style="color:var(--lime)">--</div></div>
</div>

<!-- ROW 1: LIVE SPIKING NEURAL NETWORK + 2-NEURON BIOPHYSICAL OSCILLOSCOPE -->
<div class="hero">
  <div class="card">
    <div class="card-head">
      <h2>LIVE SPIKING NEURAL NETWORK (CONTINUOUS SYNAPTIC PULSES &amp; R-STDP PLASTICITY)</h2>
      <span class="hint">Click any hidden neuron to inspect its communication pair</span>
    </div>
    <canvas id="snnCanvas" width="740" height="325"></canvas>
    <div class="legend">
      <span><i class="dot" style="background:#ffb300"></i>Delta Sensory (8)</span>
      <span><i class="dot" style="background:#00e5ff"></i>Excitatory ALIF (80%)</span>
      <span><i class="dot" style="background:#ff2e93"></i>Inhibitory ALIF (20%)</span>
      <span><i class="dot" style="background:#39ff14"></i>QAOA Dispatch (10) &amp; R-STDP Plastic Axons</span>
    </div>
  </div>
  <div class="card">
    <div class="card-head">
      <h2>2-NEURON BIOPHYSICAL SYNAPSE &amp; ELIGIBILITY OSCILLOSCOPE</h2>
      <span class="hint" id="pairLabel">Auto-selected active pair</span>
    </div>
    <canvas id="scopeCanvas" width="520" height="325"></canvas>
    <div class="legend">
      <span><i class="dot" style="background:#00e5ff"></i>Pre Vm</span>
      <span><i class="dot" style="background:#39ff14"></i>Post Vm</span>
      <span><i class="dot" style="background:#ffb300"></i>R-STDP ||W(t)||</span>
      <span><i class="dot" style="background:#a855f7"></i>Eligibility e_ij(t)</span>
    </div>
  </div>
</div>

<!-- ROW 2: INFINITE AI LEARNING TRAJECTORY + LIVE R-STDP MATRIX & E/I SYNCHRONY + EQUATIONS -->
<div class="row3">
  <div class="card">
    <div class="card-head">
      <h2>INFINITE AI LEARNING TRAJECTORY (t = 0 &rarr; &infin;)</h2>
      <span class="hint" id="learnHint">Samples: 0</span>
    </div>
    <canvas id="multiEpochCanvas" width="450" height="225"></canvas>
    <div class="legend">
      <span><i class="dot" style="background:#00e5ff"></i>BPTT Loss (Descending)</span>
      <span><i class="dot" style="background:#39ff14"></i>Warm QAOA %</span>
      <span><i class="dot" style="background:#ffb300"></i>R-STDP ||W||</span>
    </div>
  </div>
  <div class="card">
    <div class="card-head">
      <h2>ONLINE R-STDP MATRIX W[10x16] &amp; E/I SYNCHRONY (%)</h2>
      <span class="hint" id="rewardHint">Reward R(t): --</span>
    </div>
    <canvas id="learnCanvas" width="440" height="225"></canvas>
    <div class="legend">
      <span><i class="dot" style="background:#00e5ff"></i>Excitatory Rate %</span>
      <span><i class="dot" style="background:#ff2e93"></i>Inhibitory Rate %</span>
      <span><i class="dot" style="background:#39ff14"></i>Live R-STDP Plasticity</span>
    </div>
  </div>
  <div class="card">
    <div class="card-head">
      <h2>LIVE MATHEMATICAL TELEMETRY &amp; GOVERNING EQUATIONS</h2>
      <span class="hint" id="cyberHint">FDIA Cyber Prob: --</span>
    </div>
    <div class="math-box" id="mathBox">Initializing continuous stream...</div>
  </div>
</div>

<!-- ROW 3: QUANTUM ENTANGLEMENT + COLD/WARM QAOA + IEEE 14-BUS LIVE TOPOLOGY -->
<div class="row3">
  <div class="card">
    <div class="card-head">
      <h2>10-QUBIT ENTANGLEMENT RING &amp; STATEVECTOR COLLAPSE</h2>
      <span class="hint" id="bitsHint">Dispatch: --</span>
    </div>
    <canvas id="quantumCanvas" width="440" height="220"></canvas>
  </div>
  <div class="card">
    <div class="card-head">
      <h2>COLD vs SNN WARM-START QAOA CONVERGENCE</h2>
      <span class="hint" id="energyHint">E_min: --</span>
    </div>
    <canvas id="qaoaConvCanvas" width="440" height="220"></canvas>
  </div>
  <div class="card">
    <div class="card-head">
      <h2>IEEE 14-BUS LIVE THERMAL TOPOLOGY</h2>
      <span class="hint" id="tripHint">Trips: 0</span>
    </div>
    <svg id="topo" viewBox="0 0 560 220" style="height:220px;"></svg>
  </div>
</div>

<!-- ROW 4: ROLLING INFINITE GRID FREQUENCY ARREST -->
<div class="card">
  <div class="card-head">
    <h2>CONTINUOUS ROLLING GRID FREQUENCY ARREST (UNCONTROLLED SHADOW GRID vs NEUROQ-GRID)</h2>
    <span class="hint" id="freqHint">Rolling 10s Window | NERC UFLS Limit: 59.30 Hz</span>
  </div>
  <canvas id="freqCanvas" width="1200" height="175"></canvas>
</div>

<script>
const BUS_COORDS = [
  [55,178],[145,188],[275,188],[235,134],[135,124],[145,70],
  [330,112],[435,112],[350,70],[435,66],[300,34],[115,28],[220,28],[495,32]
];

const MAX_ROLL = 200; // 10 seconds rolling window at 50ms/frame
let ring = {
  t: [], uF: [], nqF: [], inSpk: [], hidSpk: [], hidMem: [],
  norms: [], rewards: [], elig: [], excR: [], inhR: [],
  brAct: [], brLoad: []
};
let frameQueue = [];
let META = null;
let fetching = false;
let pendingEvent = null;
let playing = true;
let speedMul = 1.0;
let accumTime = 0;
let lastTs = null;
let preNeuron = 0, postNeuron = 1, pairPicked = false;
let pulses = [];
let topoLines = [], topoCircles = [];

function setSpeed() { speedMul = parseFloat(document.getElementById('speedSel').value); }
function togglePlay() {
  playing = !playing;
  const b = document.getElementById('playBtn');
  b.textContent = playing ? 'STREAMING: ON' : 'PAUSED';
  b.className = playing ? 'active-toggle' : '';
}
function queueEvent(ev) {
  pendingEvent = ev;
  document.getElementById('phaseBadge').textContent = 'INJECTING ' + ev.toUpperCase() + '...';
  document.getElementById('phaseBadge').style.color = '#ffb300';
}

async function resetBrain() {
  await fetch('/api/reset', { method: 'POST' });
  ring = { t: [], uF: [], nqF: [], inSpk: [], hidSpk: [], hidMem: [], norms: [], rewards: [], elig: [], excR: [], inhR: [], brAct: [], brLoad: [] };
  frameQueue = [];
  pulses = [];
  pairPicked = false;
  await fetchChunk();
}

function initTopologySvg(branches) {
  if (topoLines.length > 0) return;
  const svg = document.getElementById('topo');
  svg.innerHTML = '';
  branches.forEach((b) => {
    const [u, v] = b;
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    line.setAttribute('x1', BUS_COORDS[u][0]); line.setAttribute('y1', BUS_COORDS[u][1]);
    line.setAttribute('x2', BUS_COORDS[v][0]); line.setAttribute('y2', BUS_COORDS[v][1]);
    svg.appendChild(line);
    topoLines.push(line);
  });
  BUS_COORDS.forEach((pt, idx) => {
    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    c.setAttribute('cx', pt[0]); c.setAttribute('cy', pt[1]); c.setAttribute('r', '9.5');
    const t = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    t.setAttribute('x', pt[0] - 5); t.setAttribute('y', pt[1] + 3.5);
    t.setAttribute('fill', '#e2e8f0'); t.setAttribute('font-size', '9');
    t.textContent = idx + 1;
    g.appendChild(c); g.appendChild(t); svg.appendChild(g);
    topoCircles.push(c);
  });
}

async function fetchChunk() {
  if (fetching) return;
  fetching = true;
  try {
    const noiseP = parseFloat(document.getElementById('noiseSlider').value).toFixed(2);
    let url = '/api/stream_chunk?noise_p=' + noiseP;
    if (pendingEvent) {
      url += '&inject=' + encodeURIComponent(pendingEvent);
      pendingEvent = null;
    }
    const resp = await fetch(url);
    const d = await resp.json();
    META = d;
    initTopologySvg(d.branches);

    for (let i = 0; i < d.n_frames; i++) {
      frameQueue.push({
        t: d.frames_t[i], uF: d.u_mean_freq[i], nqF: d.nq_mean_freq[i],
        inSpk: d.in_spikes[i], hidSpk: d.hid_spikes[i], hidMem: d.hid_mem[i],
        norm: d.rstdp_norms[i], reward: d.rstdp_rewards[i], elig: d.elig_trace[i],
        excR: d.exc_rate[i], inhR: d.inh_rate[i],
        brAct: d.branch_active_frames[i], brLoad: d.branch_load_frames[i],
      });
    }
    if (!pairPicked && d.n_frames > 0) {
      const counts = new Array(16).fill(0);
      for (let i = 0; i < d.n_frames; i++) for (let j = 0; j < 16; j++) counts[j] += d.hid_spikes[i][j];
      const ranked = counts.map((cnt, idx) => ({ cnt, idx })).sort((a, b) => b.cnt - a.cnt);
      preNeuron = ranked[0].idx; postNeuron = ranked[1].idx;
      pairPicked = true;
      document.getElementById('pairLabel').textContent =
        'Pre ' + (preNeuron < 12 ? 'E#' : 'I#') + preNeuron + ' -> Post ' + (postNeuron < 12 ? 'E#' : 'I#') + postNeuron;
    }
    updateMetaPanels(d);
  } catch (e) {
    console.error(e);
  } finally {
    fetching = false;
  }
}

function updateMetaPanels(d) {
  document.getElementById('k_loss').textContent = d.bptt_loss.toFixed(4);
  document.getElementById('k_qaoa').textContent = (d.warm_approx_ratio * 100).toFixed(2) + '%';
  document.getElementById('k_grad').textContent = d.warm_grad_norm.toFixed(2);
  document.getElementById('k_ent').textContent = d.entanglement_entropy.toFixed(3) + ' b';
  document.getElementById('k_pur').textContent = d.kraus.purity.toFixed(3) + ' (F=' + d.kraus.fidelity.toFixed(2) + ')';
  document.getElementById('k_energy').textContent = d.energy_reduction.toFixed(1) + 'x';
  document.getElementById('learnHint').textContent = 'Continuous Steps: ' + d.learn_history.length;
  document.getElementById('bitsHint').textContent = 'Dispatch |' + d.best_bitstring + '>';
  document.getElementById('energyHint').textContent = 'H_min=' + d.exact_min_energy.toFixed(2) + ' | <H>=' + d.qaoa_expected_energy.toFixed(2);
  document.getElementById('cyberHint').textContent = 'Quantum FDIA Prob: ' + (d.fdia_cyber_prob * 100).toFixed(1) + '%';

  document.getElementById('mathBox').innerHTML =
    '<b>1. Continuous IEEE 14-Bus RK4 Swing Physics:</b><br>' +
    '&nbsp; (2H_i/&omega;0) d&omega;_i/dt = P_m,i - &Sigma; B_ij sin(&delta;_i-&delta;_j) - D_i(&Delta;f_i/f0)<br>' +
    '&nbsp; <em>Inferred Deficit &Delta;P=' + d.power_deficit_pu.toFixed(3) + ' pu | Shadow Trips=' + d.uncontrolled_trips + ' vs NeuroQ=' + d.neuroq_trips + '</em><br>' +
    '<b>2. Ising QAOA (10 Qubits, 2^10=1024 States):</b><br>' +
    '&nbsp; H_C = E0 + &Sigma; h_i Z_i + &Sigma; J_ij Z_i Z_j<br>' +
    '&nbsp; <em>&gamma;=[' + d.gammas.join(', ') + '] | &beta;=[' + d.betas.join(', ') + ']</em><br>' +
    '<b>3. Persistent R-STDP + Surrogate BPTT:</b><br>' +
    '&nbsp; &Delta;W_ij = &eta;&middot;R(t)&middot;e_ij - &lambda;W_ij | <em>SOPs=' + d.total_sops + ' vs MACs=' + d.ann_macs + ' (' + d.sparsity_pct + '% sparse)</em><br>' +
    '<b>4. Kraus Noise (p=' + d.kraus.noise_p + '):</b> <em>Purity=' + d.kraus.purity + ' | Fidelity=' + d.kraus.fidelity + ' | S(&rho;)=' + d.kraus.mixed_entropy + ' b</em>';

  drawMultiEpochPanel(d);
  drawQuantumPanel(d);
  drawQaoaConv(d);
}

function getSnnNodeCoords(w, h) {
  const inputs = [];
  for (let i = 0; i < 8; i++) inputs.push({ x: 64, y: 28 + i * ((h - 56) / 7) });
  const hidden = [];
  for (let i = 0; i < 16; i++) {
    const col = i % 4, row = Math.floor(i / 4);
    hidden.push({ x: 248 + col * 70 + (row % 2 === 0 ? 0 : 16), y: 46 + row * 72 + (col % 2 === 0 ? -6 : 8), exc: i < 12 });
  }
  const outputs = [];
  for (let i = 0; i < 10; i++) outputs.push({ x: w - 68, y: 24 + i * ((h - 48) / 9) });
  return { inputs, hidden, outputs };
}

document.getElementById('snnCanvas').addEventListener('click', (ev) => {
  const c = ev.currentTarget, rect = c.getBoundingClientRect();
  const mx = (ev.clientX - rect.left) * (c.width / rect.width), my = (ev.clientY - rect.top) * (c.height / rect.height);
  const { hidden } = getSnnNodeCoords(c.width, c.height);
  let best = -1, bestD = 26;
  hidden.forEach((n, idx) => { const d = Math.hypot(mx - n.x, my - n.y); if (d < bestD) { bestD = d; best = idx; } });
  if (best >= 0 && best !== preNeuron) {
    postNeuron = best;
    document.getElementById('pairLabel').textContent =
      'Pre ' + (preNeuron < 12 ? 'E#' : 'I#') + preNeuron + ' -> Post ' + (postNeuron < 12 ? 'E#' : 'I#') + postNeuron + ' (Selected)';
  }
});

function advanceOneFrame() {
  if (frameQueue.length === 0) return false;
  const f = frameQueue.shift();
  ring.t.push(f.t); ring.uF.push(f.uF); ring.nqF.push(f.nqF);
  ring.inSpk.push(f.inSpk); ring.hidSpk.push(f.hidSpk); ring.hidMem.push(f.hidMem);
  ring.norms.push(f.norm); ring.rewards.push(f.reward); ring.elig.push(f.elig);
  ring.excR.push(f.excR); ring.inhR.push(f.inhR);
  ring.brAct.push(f.brAct); ring.brLoad.push(f.brLoad);
  if (ring.t.length > MAX_ROLL) {
    Object.keys(ring).forEach((k) => ring[k].shift());
  }

  // Spawn flying action potentials for this frame
  if (META) {
    const c = document.getElementById('snnCanvas');
    const { inputs, hidden, outputs } = getSnnNodeCoords(c.width, c.height);
    for (let i = 0; i < 8; i++) {
      if (f.inSpk[i] > 0.5 || f.inSpk[i + 8] > 0.5) {
        for (let h = 0; h < 16; h += 4) pulses.push({ x1: inputs[i].x, y1: inputs[i].y, x2: hidden[h].x, y2: hidden[h].y, p: 0, col: '#ffb300' });
      }
    }
    for (let i = 0; i < 16; i++) {
      if (f.hidSpk[i] > 0.5) {
        for (let j = 0; j < 16; j++) {
          if (i !== j && Math.abs(META.w_rec[j][i]) > 0.16) {
            pulses.push({ x1: hidden[i].x, y1: hidden[i].y, x2: hidden[j].x, y2: hidden[j].y, p: 0, col: i < 12 ? '#00e5ff' : '#ff2e93' });
          }
        }
        for (let o = 0; o < 10; o++) {
          if (META.opt_bits[o] === '1' && Math.abs(META.rstdp_matrix[o][i]) > 0.20) {
            pulses.push({ x1: hidden[i].x, y1: hidden[i].y, x2: outputs[o].x, y2: outputs[o].y, p: 0, col: '#39ff14' });
          }
        }
      }
    }
    if (pulses.length > 110) pulses = pulses.slice(-110);
  }

  document.getElementById('k_time').textContent = f.t.toFixed(2) + ' s';
  document.getElementById('k_nq').textContent = f.nqF.toFixed(2) + ' Hz';
  document.getElementById('timeLabel').textContent =
    't = ' + f.t.toFixed(2) + 's (Infinite) | Chunk #' + (META ? META.chunk : 0) + ' | Buffer: ' + frameQueue.length;
  document.getElementById('rewardHint').textContent = 'Reward R(t): ' + f.reward.toFixed(3);
  return true;
}

function drawSnnCanvas() {
  if (ring.t.length === 0 || !META) return;
  const c = document.getElementById('snnCanvas'), ctx = c.getContext('2d'), w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  const { inputs, hidden, outputs } = getSnnNodeCoords(w, h);
  const last = ring.t.length - 1;
  const inSpk = ring.inSpk[last], hidSpk = ring.hidSpk[last], wRec = META.w_rec, wOut = META.rstdp_matrix;

  ctx.fillStyle = '#94a3b8'; ctx.font = 'bold 10px monospace';
  ctx.fillText('DELTA SENSORY', 18, 14);
  ctx.fillText("DALE'S LAW ALIF RESERVOIR (E/I COMMUNICATION)", 215, 14);
  ctx.fillText('QAOA QUBITS', w - 102, 14);

  ctx.lineWidth = 0.7;
  for (let i = 0; i < 8; i++) {
    const activeIn = (inSpk[i] > 0.5 || inSpk[i + 8] > 0.5);
    ctx.strokeStyle = activeIn ? 'rgba(255,179,0,0.45)' : 'rgba(51,65,85,0.20)';
    for (let j = 0; j < 16; j += 2) { ctx.beginPath(); ctx.moveTo(inputs[i].x, inputs[i].y); ctx.lineTo(hidden[j].x, hidden[j].y); ctx.stroke(); }
  }
  for (let i = 0; i < 16; i++) {
    for (let j = i + 1; j < 16; j++) {
      const wij = wRec[j][i];
      if (Math.abs(wij) < 0.12) continue;
      const fire = hidSpk[i] > 0.5 || hidSpk[j] > 0.5;
      ctx.strokeStyle = wij >= 0 ? (fire ? 'rgba(0,229,255,0.68)' : 'rgba(0,229,255,0.16)') : (fire ? 'rgba(255,46,147,0.68)' : 'rgba(255,46,147,0.16)');
      ctx.lineWidth = fire ? 1.8 : 0.85;
      ctx.beginPath();
      ctx.moveTo(hidden[i].x, hidden[i].y);
      ctx.quadraticCurveTo((hidden[i].x + hidden[j].x) / 2, (hidden[i].y + hidden[j].y) / 2 - 12, hidden[j].x, hidden[j].y);
      ctx.stroke();
    }
  }
  for (let i = 0; i < 16; i++) {
    for (let o = 0; o < 10; o++) {
      const weight = wOut[o][i];
      if (Math.abs(weight) < 0.18) continue;
      const active = hidSpk[i] > 0.5 && META.opt_bits[o] === '1';
      ctx.strokeStyle = active ? 'rgba(57,255,20,0.72)' : (weight >= 0 ? 'rgba(57,255,20,0.13)' : 'rgba(168,85,247,0.11)');
      ctx.lineWidth = Math.min(3.0, 0.5 + Math.abs(weight) * 1.8);
      ctx.beginPath(); ctx.moveTo(hidden[i].x, hidden[i].y); ctx.lineTo(outputs[o].x, outputs[o].y); ctx.stroke();
    }
  }
  for (const p of pulses) {
    const px = p.x1 + (p.x2 - p.x1) * p.p, py = p.y1 + (p.y2 - p.y1) * p.p;
    ctx.globalAlpha = 0.28; ctx.fillStyle = p.col; ctx.beginPath(); ctx.arc(px, py, 6.2, 0, Math.PI * 2); ctx.fill();
    ctx.globalAlpha = 1.0; ctx.beginPath(); ctx.arc(px, py, 3.0, 0, Math.PI * 2); ctx.fill();
  }
  const featNames = ['df_avg', 'RoCoF', 'Load', 'df_min', 'Angle', 'Trips', 'PeakR', 'CO2'];
  inputs.forEach((n, i) => {
    const fire = inSpk[i] > 0.5 || inSpk[i + 8] > 0.5;
    ctx.fillStyle = fire ? '#ffb300' : '#1e293b'; ctx.strokeStyle = '#ffb300'; ctx.lineWidth = fire ? 2.2 : 1.1;
    ctx.beginPath(); ctx.arc(n.x, n.y, fire ? 9 : 7, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#cbd5e1'; ctx.font = '9.5px monospace'; ctx.fillText(featNames[i], 8, n.y + 3);
  });
  hidden.forEach((n, i) => {
    const fire = hidSpk[i] > 0.5, baseCol = n.exc ? '#00e5ff' : '#ff2e93', isSel = (i === preNeuron || i === postNeuron);
    if (fire) { ctx.fillStyle = n.exc ? 'rgba(0,229,255,0.24)' : 'rgba(255,46,147,0.24)'; ctx.beginPath(); ctx.arc(n.x, n.y, 17, 0, Math.PI * 2); ctx.fill(); }
    ctx.fillStyle = fire ? baseCol : '#0f172a'; ctx.strokeStyle = isSel ? '#ffb300' : baseCol; ctx.lineWidth = isSel ? 2.5 : 1.5;
    ctx.beginPath(); ctx.arc(n.x, n.y, fire ? 12 : 10, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = fire ? '#04070f' : '#e2e8f0'; ctx.font = 'bold 8.5px monospace';
    ctx.fillText((n.exc ? 'E' : 'I') + i, n.x - 7, n.y + 3);
  });
  outputs.forEach((n, o) => {
    const on = META.best_bitstring[o] === '1';
    ctx.fillStyle = on ? '#39ff14' : '#0f172a'; ctx.strokeStyle = '#39ff14'; ctx.lineWidth = on ? 2.2 : 1.1;
    ctx.beginPath(); ctx.arc(n.x, n.y, on ? 9.5 : 7.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#e2e8f0'; ctx.font = '9.5px monospace'; ctx.fillText('q' + o + (on ? ':1' : ':0'), n.x + 13, n.y + 3);
  });
}

function drawTwoNeuronScope() {
  if (ring.t.length < 2) return;
  const c = document.getElementById('scopeCanvas'), ctx = c.getContext('2d'), w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  const len = ring.t.length;
  const bands = [
    { y0: 12, bh: 84, label: 'PRE ' + (preNeuron<12?'E#':'I#') + preNeuron + ' Vm(t)', col: '#00e5ff', nIdx: preNeuron },
    { y0: 108, bh: 84, label: 'POST ' + (postNeuron<12?'E#':'I#') + postNeuron + ' Vm(t)', col: '#39ff14', nIdx: postNeuron },
  ];
  bands.forEach((b) => {
    ctx.fillStyle = '#0b1220'; ctx.fillRect(12, b.y0, w - 24, b.bh);
    ctx.strokeStyle = '#1e293b'; ctx.strokeRect(12, b.y0, w - 24, b.bh);
    let minV = Infinity, maxV = -Infinity;
    for (let k = 0; k < len; k++) { const v = ring.hidMem[k][b.nIdx]; if (v < minV) minV = v; if (v > maxV) maxV = v; }
    if (maxV - minV < 0.5) { minV -= 0.5; maxV += 0.5; }
    const padV = (maxV - minV) * 0.12; minV -= padV; maxV += padV;
    ctx.fillStyle = '#cbd5e1'; ctx.font = 'bold 9.5px monospace';
    ctx.fillText(b.label + ` [${minV.toFixed(1)}..${maxV.toFixed(1)}]`, 18, b.y0 + 13);
    if (0.65 >= minV && 0.65 <= maxV) {
      const yTh = b.y0 + b.bh - 8 - ((0.65 - minV) / (maxV - minV)) * (b.bh - 26);
      ctx.strokeStyle = 'rgba(255,179,0,0.45)'; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(16, yTh); ctx.lineTo(w - 16, yTh); ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.strokeStyle = b.col; ctx.lineWidth = 2; ctx.beginPath();
    for (let k = 0; k < len; k++) {
      const x = 18 + (w - 36) * (k / Math.max(1, MAX_ROLL - 1));
      const y = b.y0 + b.bh - 8 - ((ring.hidMem[k][b.nIdx] - minV) / (maxV - minV)) * (b.bh - 26);
      if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.strokeStyle = '#ffb300'; ctx.lineWidth = 1.6;
    for (let k = 0; k < len; k++) {
      if (ring.hidSpk[k][b.nIdx] > 0.5) {
        const x = 18 + (w - 36) * (k / Math.max(1, MAX_ROLL - 1));
        ctx.beginPath(); ctx.moveTo(x, b.y0 + 17); ctx.lineTo(x, b.y0 + 26); ctx.stroke();
      }
    }
  });

  const y0 = 204, bh = 110;
  ctx.fillStyle = '#0b1220'; ctx.fillRect(12, y0, w - 24, bh);
  ctx.strokeStyle = '#1e293b'; ctx.strokeRect(12, y0, w - 24, bh);
  ctx.fillStyle = '#ffb300'; ctx.font = 'bold 9.5px monospace';
  ctx.fillText('ROLLING R-STDP ||W(t)|| & ELIGIBILITY TRACE e_ij(t)', 18, y0 + 13);
  const nMin = Math.min(...ring.norms) - 0.02, nMax = Math.max(...ring.norms) + 0.02;
  ctx.strokeStyle = '#ffb300'; ctx.lineWidth = 2.2; ctx.beginPath();
  for (let k = 0; k < len; k++) {
    const x = 18 + (w - 36) * (k / Math.max(1, MAX_ROLL - 1));
    const y = y0 + bh - 10 - ((ring.norms[k] - nMin) / Math.max(1e-6, nMax - nMin)) * (bh - 30);
    if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
  const eMax = Math.max(0.05, ...ring.elig);
  ctx.strokeStyle = '#a855f7'; ctx.lineWidth = 1.8; ctx.beginPath();
  for (let k = 0; k < len; k++) {
    const x = 18 + (w - 36) * (k / Math.max(1, MAX_ROLL - 1));
    const y = y0 + bh - 10 - (ring.elig[k] / eMax) * (bh - 30);
    if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

function drawMultiEpochPanel(d) {
  const c = document.getElementById('multiEpochCanvas'), ctx = c.getContext('2d'), w = c.width, h = c.height, pad = 28;
  ctx.clearRect(0, 0, w, h);
  const hist = d.learn_history, n = hist.length;
  if (n === 0) return;
  const losses = hist.map(e => e.bptt_loss), ratios = hist.map(e => e.warm_ratio), norms = hist.map(e => e.rstdp_norm);
  const lMax = Math.max(0.05, ...losses), nMin = Math.min(...norms) - 0.1, nMax = Math.max(...norms) + 0.1;

  ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) { const y = pad + (h - 2 * pad) * (i / 4); ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(w - pad, y); ctx.stroke(); }

  const plotArr = (arr, mn, mx, col) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath();
    arr.forEach((v, i) => {
      const x = pad + (w - 2 * pad) * (n === 1 ? 0.5 : i / (n - 1));
      const y = pad + (h - 2 * pad) * (1 - (v - mn) / Math.max(1e-6, mx - mn));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  plotArr(losses, 0, lMax, '#00e5ff');
  plotArr(ratios, 0.5, 1.0, '#39ff14');
  plotArr(norms, nMin, nMax, '#ffb300');
  ctx.fillStyle = '#94a3b8'; ctx.font = '9px monospace';
  ctx.fillText('t=' + hist[0].t + 's', pad, h - 7);
  ctx.fillText('t=' + hist[n - 1].t + 's', w - pad - 48, h - 7);
}

function drawLearningPanel() {
  if (ring.t.length === 0 || !META) return;
  const c = document.getElementById('learnCanvas'), ctx = c.getContext('2d'), w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  const len = ring.t.length, eh = 92;
  ctx.fillStyle = '#94a3b8'; ctx.font = 'bold 9.5px monospace';
  ctx.fillText('DALE E/I FIRING RATE (%)', 10, 14);
  const maxR = Math.max(25, ...ring.excR, ...ring.inhR);
  const plotR = (arr, col) => {
    ctx.strokeStyle = col; ctx.lineWidth = 1.8; ctx.beginPath();
    for (let k = 0; k < len; k++) {
      const x = 10 + (w - 20) * (k / Math.max(1, MAX_ROLL - 1)), y = 20 + (eh - 24) * (1 - arr[k] / maxR);
      if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };
  plotR(ring.excR, '#00e5ff'); plotR(ring.inhR, '#ff2e93');

  const hy = 106, hh = h - hy - 10, hw = w - 20, mat = META.rstdp_matrix, cw = hw / 16, ch = hh / 10;
  ctx.fillStyle = '#94a3b8'; ctx.font = 'bold 9.5px monospace';
  ctx.fillText('LIVE R-STDP MATRIX W[10x16]', 10, hy - 3);
  for (let r = 0; r < 10; r++) {
    for (let col = 0; col < 16; col++) {
      const v = Math.max(-1, Math.min(1, mat[r][col]));
      if (v >= 0) ctx.fillStyle = `rgb(${Math.round(15 + v*30)}, ${Math.round(40 + v*210)}, ${Math.round(80 + v*175)})`;
      else { const a = -v; ctx.fillStyle = `rgb(${Math.round(40 + a*215)}, ${Math.round(25 + a*20)}, ${Math.round(80 + a*80)})`; }
      ctx.fillRect(10 + col * cw, hy + r * ch, cw - 1, ch - 1);
    }
  }
}

function drawQuantumPanel(d) {
  const c = document.getElementById('quantumCanvas'), ctx = c.getContext('2d'), w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  const cx = 100, cy = h / 2 + 6, rad = 68;
  ctx.fillStyle = '#94a3b8'; ctx.font = 'bold 9.5px monospace'; ctx.fillText('10-QUBIT ENTANGLEMENT', 16, 14);
  const qNodes = [];
  for (let q = 0; q < 10; q++) { const ang = -Math.PI / 2 + (2 * Math.PI * q) / 10; qNodes.push({ x: cx + rad * Math.cos(ang), y: cy + rad * Math.sin(ang) }); }
  for (let i = 0; i < 10; i++) for (let j = i + 1; j < 10; j++) if ((i + j) % 3 === 0 || j === i + 1) {
    ctx.strokeStyle = 'rgba(168,85,247,0.45)'; ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(qNodes[i].x, qNodes[i].y); ctx.lineTo(qNodes[j].x, qNodes[j].y); ctx.stroke();
  }
  qNodes.forEach((n, q) => {
    const bit1 = d.best_bitstring[q] === '1';
    ctx.fillStyle = bit1 ? '#39ff14' : '#00e5ff'; ctx.strokeStyle = '#a855f7'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(n.x, n.y, 10, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#04070f'; ctx.font = 'bold 8.5px monospace'; ctx.fillText('q' + q, n.x - 5.5, n.y + 3);
  });

  const bx = 204, bw = w - bx - 12;
  ctx.fillStyle = '#94a3b8'; ctx.font = 'bold 9.5px monospace'; ctx.fillText('TOP STATEVECTOR PROBS', bx, 14);
  const items = d.top_states, maxP = Math.max(0.02, ...items.map(x => x.prob)), rowH = (h - 28) / items.length;
  items.forEach((item, i) => {
    const barW = Math.max(3, (bw - 72) * (item.prob / maxP)), y = 22 + i * rowH;
    ctx.fillStyle = item.is_opt ? '#39ff14' : '#00e5ff';
    ctx.fillRect(bx + 68, y + 3, barW, rowH - 6);
    ctx.fillStyle = '#cbd5e1'; ctx.font = '8.5px monospace'; ctx.fillText(item.bits, bx, y + rowH * 0.62);
  });
}

function drawQaoaConv(d) {
  const c = document.getElementById('qaoaConvCanvas'), ctx = c.getContext('2d'), w = c.width, h = c.height, pad = 30;
  ctx.clearRect(0, 0, w, h);
  const cold = d.cold_ratio_curve, warm = d.warm_ratio_curve, n = warm.length;
  const minR = Math.min(...cold, ...warm, 0.4) - 0.03, maxR = 1.02;
  ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad + (h - 2 * pad) * (i / 4); ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(w - 12, y); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.font = '9px monospace'; ctx.fillText(((maxR - (maxR - minR) * (i / 4)) * 100).toFixed(0) + '%', 2, y + 3);
  }
  const plotLine = (arr, col) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath();
    arr.forEach((v, i) => {
      const x = pad + (w - pad - 14) * (i / Math.max(1, arr.length - 1)), y = pad + (h - 2 * pad) * (1 - (v - minR) / (maxR - minR));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  plotLine(cold, '#ff2e93'); plotLine(warm, '#39ff14');
  ctx.fillStyle = '#ff2e93'; ctx.font = '9.5px monospace'; ctx.fillText('Cold QAOA', pad + 8, h - 7);
  ctx.fillStyle = '#39ff14'; ctx.fillText('SNN Warm-Start QAOA', pad + 88, h - 7);
}

function updateTopology() {
  if (topoLines.length === 0 || ring.t.length === 0) return;
  const last = ring.t.length - 1, activeMask = ring.brAct[last], loadings = ring.brLoad[last];
  let trips = 0;
  for (let idx = 0; idx < topoLines.length; idx++) {
    const line = topoLines[idx], act = activeMask[idx], load = loadings[idx] || 0;
    if (!act) trips++;
    line.setAttribute('stroke', !act ? '#ef4444' : (load > 1.05 ? '#ff2e93' : (load > 0.80 ? '#ffb300' : '#00e5ff')));
    line.setAttribute('stroke-width', act ? (1.8 + Math.min(2.4, load * 1.4)) : '2');
    if (!act) line.setAttribute('stroke-dasharray', '4,4'); else line.removeAttribute('stroke-dasharray');
  }
  document.getElementById('tripHint').textContent = 'Trips: ' + trips + ' | Max Load: ' + Math.max(...loadings).toFixed(2) + ' pu';
  for (let idx = 0; idx < topoCircles.length; idx++) {
    const isHot = (idx === 13);
    topoCircles[idx].setAttribute('fill', isHot ? '#ff2e93' : '#0f172a');
    topoCircles[idx].setAttribute('stroke', isHot ? '#ffb300' : '#39ff14');
    topoCircles[idx].setAttribute('stroke-width', '2');
  }
}

function drawFreqChart() {
  if (ring.t.length < 2) return;
  const c = document.getElementById('freqCanvas'), ctx = c.getContext('2d'), w = c.width, h = c.height, pad = 38;
  ctx.clearRect(0, 0, w, h);
  const all = ring.uF.concat(ring.nqF), yMin = Math.min(...all, 59.1) - 0.1, yMax = Math.max(...all, 60.2) + 0.1;
  ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad + (h - 2 * pad) * (i / 4); ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(w - 14, y); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.font = '9px monospace'; ctx.fillText((yMax - (yMax - yMin) * (i / 4)).toFixed(2), 2, y + 3);
  }
  const yUfls = pad + (h - 2 * pad) * (1 - (59.3 - yMin) / (yMax - yMin));
  ctx.strokeStyle = '#ef4444'; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(pad, yUfls); ctx.lineTo(w - 14, yUfls); ctx.stroke(); ctx.setLineDash([]);

  const drawCurve = (arr, col) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = pad + (w - pad - 14) * (i / Math.max(1, MAX_ROLL - 1)), y = pad + (h - 2 * pad) * (1 - (arr[i] - yMin) / (yMax - yMin));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };
  drawCurve(ring.uF, '#ff2e93'); drawCurve(ring.nqF, '#00e5ff');
  ctx.fillStyle = '#ff2e93'; ctx.font = '10px monospace'; ctx.fillText('Uncontrolled Shadow Grid', pad + 10, h - 7);
  ctx.fillStyle = '#00e5ff'; ctx.fillText('NeuroQ-Grid Live Stabilized', pad + 185, h - 7);
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('Window: [' + ring.t[0].toFixed(1) + 's .. ' + ring.t[ring.t.length - 1].toFixed(1) + 's]', w - 180, h - 7);
}

function tick(ts) {
  if (lastTs === null) lastTs = ts;
  const dt = Math.min(0.05, (ts - lastTs) / 1000.0);
  lastTs = ts;

  if (playing) {
    if (frameQueue.length < 75 && !fetching) fetchChunk();
    accumTime += dt * 11.0 * speedMul;
    let advanced = false;
    while (accumTime >= 1.0 && frameQueue.length > 0) {
      accumTime -= 1.0;
      advanced = advanceOneFrame() || advanced;
    }
    pulses.forEach(p => { p.p += dt * 2.8 * speedMul; });
    pulses = pulses.filter(p => p.p <= 1.0);
    drawSnnCanvas();
    if (advanced) {
      drawTwoNeuronScope();
      drawLearningPanel();
      updateTopology();
      drawFreqChart();
    }
  }
  requestAnimationFrame(tick);
}

window.onload = async () => { await fetchChunk(); requestAnimationFrame(tick); };
</script>
</body>
</html>
"""


def create_app() -> Flask:
    app = Flask(__name__)
    stream = ContinuousNeuroQStream(n_hidden=48, n_qaoa_layers=3, seed=42)
    lock = threading.Lock()

    @app.route("/")
    def index():
        return render_template_string(HTML_TEMPLATE)

    @app.route("/api/reset", methods=["POST"])
    def api_reset():
        with lock:
            stream.reset_stream()
        return jsonify({"status": "reset"})

    @app.route("/api/stream_chunk")
    def api_stream_chunk():
        noise_p = float(request.args.get("noise_p", "0.02"))
        inject = request.args.get("inject", None)
        with lock:
            payload = stream.step_chunk(duration_s=2.0, noise_p=noise_p, inject=inject)
        return jsonify(payload)

    return app


if __name__ == "__main__":
    app = create_app()
    print("Launching NeuroQ-Grid Infinite Streaming Cockpit at http://127.0.0.1:5050 ...")
    app.run(host="127.0.0.1", port=5050, debug=False)
