"""AstroQ-Neuro Interactive 3D Volumetric Brain, Spacecraft ML & Quantum ZNE Cockpit.

Pure-software Flask + HTML5 3D Projection Canvas (zero external CDN dependencies).
Features:
  - Interactive 3D Volumetric Cortical Brain reconstructed from 6 axial 2D MRI slices
    inside an explodable 3D spacecraft/cranial wireframe shell (orbit + explode + slice explorer).
  - Live 4-region brain activation telemetry (Sensory, Radiation Amygdala, Quantum Prefrontal, Motor).
  - Real-time Spacecraft Telemetry Oscilloscope + Tiny 1D-CNN+SNN anomaly readout.
  - Zero-Noise Extrapolation (ZNE) quantum mitigation curve + Agent Harness Auto-Heal log.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template_string, request
import numpy as np
import torch

from astroq_neuro.agent.agent_harness import AstroQAgentHarness
from astroq_neuro.bridges.unified_day123_engine import _ensure_day1_day2_paths, _run_day1_h2_vqe_zne
from astroq_neuro.neuromorphic.volumetric_brain import BRAIN_REGIONS, VolumetricBrainEngine
from astroq_neuro.quantum.zne_mitigator import run_zne_mitigated_qaoa
from astroq_neuro.space_ml.spacecraft_physics import SpacecraftTelemetrySimulator


class LiveAstroQSession:
    """Thread-safe streaming state coupling Day 1 VQE + Day 2 IEEE 14-Bus + Day 3 3D Brain."""

    def __init__(self, seed: int = 42):
        self.lock = threading.Lock()
        self.sim = SpacecraftTelemetrySimulator(dt=0.25, seed=seed)
        self.brain = VolumetricBrainEngine(seed=seed)
        self.harness = AstroQAgentHarness(seed=seed)
        self.history: List[Dict[str, Any]] = []
        self.agent_logs: List[Dict[str, Any]] = []

        # Link live Day 2 IEEE 14-Bus Swing-Equation Grid Simulator
        _ensure_day1_day2_paths()
        try:
            from neuroq_grid.physics.ieee14_grid import IEEE14GridSimulator, build_scenario  # type: ignore

            self.grid_scenario = build_scenario("ai_surge_cascade")
            self.grid_sim = IEEE14GridSimulator(nominal_hz=60.0)
            self.grid_linked = True
        except Exception:
            self.grid_scenario = None
            self.grid_sim = None
            self.grid_linked = False
        self.grid_surge_active = False

        # Snapshot Day 1 H2 VQE ZNE upgrade
        try:
            h2 = _run_day1_h2_vqe_zne(noise_rate=0.04, seed=seed)
            self.day1_h2_info = {
                "noisy_mha": round(h2["noisy_err_mha"], 2),
                "zne_mha": round(h2["zne_err_mha"], 2),
                "cut_pct": round(h2["err_red_pct"], 1),
            }
        except Exception:
            self.day1_h2_info = {"noisy_mha": 0.0, "zne_mha": 0.0, "cut_pct": 0.0}

        self.zne_snapshot: Dict[str, Any] = {
            "n_qubits": 16,
            "unmitigated": 0.89,
            "richardson": 0.94,
            "snn": 0.98,
            "err_red_pct": 68.0,
        }
        # Warm up 16 steps
        for _ in range(16):
            self.step_once()

    def step_once(self) -> Dict[str, Any]:
        with self.lock:
            ctrl = -0.18 * self.sim.attitude_err
            pwr = 1.4 if self.sim.bus_voltage < 26.8 else 0.0
            st = self.sim.step(control_torque=ctrl, power_assist_v=pwr)

            grid_freq = 60.0
            if self.grid_sim is not None and self.grid_scenario is not None:
                # Step Day 2 IEEE 14-Bus physics and stabilize when surge cleared
                if self.grid_surge_active:
                    self.grid_sim.apply_dispatch_bitstring(np.ones(10) * 0.25)
                else:
                    self.grid_sim.apply_dispatch_bitstring(np.ones(10) * 0.85)
                gs = self.grid_sim.step(self.grid_scenario)
                grid_freq = float(np.mean(gs.freq_hz))
                if self.grid_sim.time_s > 5.5:
                    self.grid_sim.reset()

            grid_stress = max(0.0, (60.0 - grid_freq) * 0.8)
            snap = self.brain.step(
                t_sec=st.t_sec,
                telemetry_vec=st.to_vector(),
                cosmic_rad=max(st.cosmic_rad_dose, grid_stress),
                zne_gain=0.82 if (st.active_fault != "nominal" or self.grid_surge_active) else 0.45,
                control_effort=abs(ctrl) + grid_stress,
            )
            pt = {
                "t": round(st.t_sec, 2),
                "att": round(st.attitude_err_deg, 3),
                "bus_v": round(st.bus_voltage_v, 2),
                "rad": round(st.cosmic_rad_dose, 3),
                "grid_hz": round(grid_freq, 3),
                "wheel": round(st.wheel_rpm_err, 2),
                "fault": "grid_ai_surge" if self.grid_surge_active else st.active_fault,
            }
            self.history.append(pt)
            self.history = self.history[-90:]

            return {
                "telemetry": pt,
                "history": self.history,
                "regions": snap.region_activations,
                "v_mem": [round(float(x), 2) for x in snap.v_mem],
                "spikes": [int(x) for x in snap.spikes],
                "slices_2d": snap.slices_2d.round(3).tolist(),
                "voxels": snap.voxel_points,
                "zne": self.zne_snapshot,
                "day1_h2": self.day1_h2_info,
                "grid_linked": self.grid_linked,
                "agent_logs": self.agent_logs,
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Host CPU",
            }

    def inject_fault(self, kind: str) -> None:
        with self.lock:
            if kind == "grid_ai_surge":
                self.grid_surge_active = True
                if self.grid_sim is not None and self.grid_scenario is not None:
                    self.grid_sim.reset()
                    for _ in range(120):
                        self.grid_sim.step(self.grid_scenario)
            else:
                self.sim.inject_fault(kind, duration_sec=6.0)

    def run_agent_heal(self) -> Dict[str, Any]:
        fault = self.sim.active_fault if self.sim.active_fault != "nominal" else "cosmic_seu_spike"
        rep = self.harness.run_break_and_heal_mission(fault_kind=fault, qaoa_qubits=12)
        zne_live = run_zne_mitigated_qaoa(n_qubits=12, p_layers=2, qaoa_steps=14, noise_rate=0.04, n_trajectories=8)
        with self.lock:
            self.sim.active_fault = "nominal"
            self.sim.fault_timer = 0.0
            self.grid_surge_active = False
            self.zne_snapshot = {
                "n_qubits": zne_live.n_qubits,
                "unmitigated": round(zne_live.unmitigated_approx_ratio, 4),
                "richardson": round(zne_live.richardson_approx_ratio, 4),
                "snn": round(zne_live.snn_approx_ratio, 4),
                "err_red_pct": round(zne_live.mitigation_error_reduction_pct, 1),
            }
            self.agent_logs = [
                {
                    "step": s.step_idx,
                    "phase": s.phase,
                    "tool": s.tool_name,
                    "ok": s.invariant_ok,
                    "summary": str(s.observation),
                }
                for s in rep.steps
            ]
        return {"status": "healed", "fault": fault, "all_ok": rep.all_invariants_passed}


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AstroQ-Neuro // Day 3 3D Volumetric Brain & Quantum ZNE Cockpit</title>
<style>
  :root {
    --bg: #050811; --panel: #0c1322; --border: #1e293b;
    --cyan: #00e5ff; --pink: #ff2e93; --lime: #39ff14; --amber: #ffb300; --violet: #a855f7;
    --fg: #e2e8f0; --muted: #94a3b8;
  }
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, monospace; }
  body { margin: 0; background: var(--bg); color: var(--fg); padding: 12px 16px; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 10px; }
  h1 { margin: 0; font-size: 1.12rem; color: var(--cyan); }
  .sub { font-size: 0.74rem; color: var(--muted); }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button { background: #121c33; color: var(--fg); border: 1px solid #334155; padding: 6px 11px; border-radius: 6px; font-weight: 600; font-size: 0.76rem; cursor: pointer; }
  button:hover { background: var(--cyan); color: #050811; }
  button.warn { border-color: var(--amber); color: var(--amber); }
  button.danger { border-color: var(--pink); color: #fda4af; }
  button.primary { border-color: var(--lime); color: var(--lime); }
  .kpis { display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-bottom: 10px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .kpi .lbl { font-size: 0.65rem; color: var(--muted); text-transform: uppercase; }
  .kpi .val { font-size: 1.02rem; font-weight: 700; color: var(--lime); margin-top: 2px; }
  .grid-main { display: grid; grid-template-columns: 1.25fr 1fr; gap: 10px; margin-bottom: 10px; }
  .grid-bot { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px; }
  .card h2 { margin: 0 0 6px 0; font-size: 0.84rem; color: var(--cyan); }
  canvas { width: 100%; display: block; background: #070b15; border: 1px solid #1e293b; border-radius: 6px; }
  .sliders { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin-top: 8px; font-size: 0.75rem; color: var(--muted); }
  .slices-row { display: grid; grid-template-columns: repeat(6, 1fr); gap: 6px; margin-top: 8px; }
  .slice-box { text-align: center; font-size: 0.68rem; color: var(--muted); }
  .log-box { background: #070b15; border: 1px solid #1e293b; border-radius: 6px; padding: 8px; height: 195px; overflow-y: auto; font-size: 0.73rem; line-height: 1.45; }
  @media (max-width: 1100px) { .kpis { grid-template-columns: repeat(3, 1fr); } .grid-main, .grid-bot { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>ASTROQ-NEURO // DAY 3: 3D VOLUMETRIC BRAIN, ZNE QUANTUM &amp; SPACECRAFT COCKPIT</h1>
    <div class="sub">Interactive 2D-to-3D MRI Brain Atlas &bull; NVIDIA RTX 4050 CUDA ZNE QAOA &bull; Tiny 1D-CNN+SNN &bull; Autonomous Agent Harness</div>
  </div>
  <div class="controls">
    <button class="danger" onclick="inject('cosmic_seu_spike')">&#9762; DAY 3: SOLAR SEU</button>
    <button class="warn" onclick="inject('grid_ai_surge')">&#9889; DAY 2: GRID AI SURGE</button>
    <button class="warn" onclick="inject('wheel_drift')">&#9881; WHEEL DRIFT</button>
    <button class="warn" onclick="inject('sensor_spoof')">&#128737; SENSOR SPOOF</button>
    <button class="primary" onclick="runAgent()">&#9889; DAY 1+2+3 AGENT HEAL</button>
  </div>
</header>

<div class="kpis">
  <div class="kpi"><div class="lbl">Compute Engine</div><div class="val" id="k_gpu" style="font-size:0.85rem;color:#76b900;">--</div></div>
  <div class="kpi"><div class="lbl">Day 2 IEEE-14 Hz</div><div class="val" id="k_hz">60.00 Hz</div></div>
  <div class="kpi"><div class="lbl">Attitude Err</div><div class="val" id="k_att">0.00&deg;</div></div>
  <div class="kpi"><div class="lbl">Day 1 H2 ZNE Cut</div><div class="val" id="k_h2">--</div></div>
  <div class="kpi"><div class="lbl">Cosmic Rad</div><div class="val" id="k_rad">0.08</div></div>
  <div class="kpi"><div class="lbl">SNN ZNE Ratio</div><div class="val" id="k_zne">93.0%</div></div>
</div>

<div class="grid-main">
  <div class="card">
    <h2>3D VOLUMETRIC CORTICAL BRAIN &amp; EXPLODABLE SHELL (DRAG TO ORBIT)</h2>
    <canvas id="brain3d" width="660" height="330"></canvas>
    <div class="sliders">
      <label>Explode Shell: <input type="range" id="explodeSlider" min="0" max="1" step="0.05" value="0.15" /></label>
      <label>Slice Highlight: <select id="sliceSel"><option value="-1">All 6 Slices</option><option value="0">Slice 1</option><option value="1">Slice 2</option><option value="2">Slice 3</option><option value="3">Slice 4</option><option value="4">Slice 5</option><option value="5">Slice 6</option></select></label>
      <label><input type="checkbox" id="autoOrbit" checked /> Auto-Orbit</label>
    </div>
    <div class="slices-row" id="slicesRow"></div>
  </div>
  <div class="card">
    <h2>SPACECRAFT TELEMETRY &amp; 4-REGION CORTICAL ACTIVATION</h2>
    <canvas id="telCanvas" width="540" height="225"></canvas>
    <canvas id="regCanvas" width="540" height="175" style="margin-top:8px;"></canvas>
  </div>
</div>

<div class="grid-bot">
  <div class="card">
    <h2>ZERO-NOISE EXTRAPOLATION (ZNE) &amp; 48-NEURON LIF MEMBRANE</h2>
    <canvas id="lifCanvas" width="560" height="195"></canvas>
  </div>
  <div class="card">
    <h2>AUTONOMOUS AGENT HARNESS TRACE (PLAN &rarr; BREAK &rarr; DETECT &rarr; MITIGATE &rarr; VERIFY)</h2>
    <div class="log-box" id="agentBox">Click <b>AGENT AUTO-HEAL (ZNE)</b> to run the autonomous tool-calling recovery loop...</div>
  </div>
</div>

<script>
let yaw = 0.6, pitch = 0.35, dragging = false, lastX = 0, lastY = 0;
const c3d = document.getElementById('brain3d');
c3d.addEventListener('mousedown', e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  yaw += (e.clientX - lastX) * 0.01;
  pitch = Math.max(-1.2, Math.min(1.2, pitch + (e.clientY - lastY) * 0.01));
  lastX = e.clientX; lastY = e.clientY;
});

const slicesRow = document.getElementById('slicesRow');
const sliceCanvases = [];
for (let i = 0; i < 6; i++) {
  const wrap = document.createElement('div');
  wrap.className = 'slice-box';
  const cv = document.createElement('canvas');
  cv.width = 72; cv.height = 72;
  const lbl = document.createElement('div');
  lbl.textContent = 'MRI Z=' + (i + 1);
  wrap.appendChild(cv); wrap.appendChild(lbl);
  slicesRow.appendChild(wrap);
  sliceCanvases.push(cv);
}

function proj(x, y, z, w, h, scale) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = x * cy - y * sy;
  const y1 = x * sy + y * cy;
  const z2 = z * cp - y1 * sp;
  const y2 = z * sp + y1 * cp;
  const persp = 3.2 / (3.2 - y2);
  return [w / 2 + x1 * scale * persp, h / 2 - z2 * scale * persp, y2];
}

function drawBrain3D(voxels) {
  const ctx = c3d.getContext('2d');
  const w = c3d.width, h = c3d.height;
  ctx.clearRect(0, 0, w, h);
  if (document.getElementById('autoOrbit').checked && !dragging) yaw += 0.025;
  const explode = parseFloat(document.getElementById('explodeSlider').value);
  const selSlice = parseInt(document.getElementById('sliceSel').value);

  // Explodable cranial/spacecraft wireframe rings
  ctx.strokeStyle = 'rgba(0, 229, 255, 0.22)';
  ctx.lineWidth = 1;
  for (let lat = -0.8; lat <= 0.81; lat += 0.4) {
    ctx.beginPath();
    const r = Math.sqrt(Math.max(0.1, 1 - lat * lat)) * (1.05 + explode * 0.55);
    for (let a = 0; a <= Math.PI * 2 + 0.1; a += 0.25) {
      const [px, py] = proj(r * Math.cos(a), r * Math.sin(a), lat * (1 + explode * 0.6), w, h, 125);
      if (a === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

  // Project and depth-sort cortical voxels
  const projected = voxels.map(v => {
    const zOff = v.z * (1 + explode * 0.85);
    const [px, py, depth] = proj(v.x, v.y, zOff, w, h, 125);
    return { px, py, depth, v };
  }).sort((a, b) => a.depth - b.depth);

  const regCols = [[0, 229, 255], [255, 46, 147], [168, 85, 247], [57, 255, 20]];
  for (const p of projected) {
    const sl = Math.round(p.v.slice);
    const dim = (selSlice >= 0 && sl !== selSlice) ? 0.15 : 1.0;
    const inten = Math.min(1.2, p.v.intensity);
    const col = regCols[Math.round(p.v.region)] || [0, 229, 255];
    const alpha = Math.min(0.95, (0.28 + 0.62 * inten) * dim);
    const rad = (2.5 + 3.2 * inten) * (selSlice === sl ? 1.35 : 1.0);
    ctx.fillStyle = `rgba(${col[0]}, ${col[1]}, ${col[2]}, ${alpha})`;
    ctx.beginPath();
    ctx.arc(p.px, p.py, rad, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawSlices2D(slices) {
  for (let s = 0; s < 6; s++) {
    const cv = sliceCanvases[s];
    const ctx = cv.getContext('2d');
    const grid = slices[s];
    const N = grid.length;
    const cell = cv.width / N;
    ctx.clearRect(0, 0, cv.width, cv.height);
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const v = grid[y][x];
        if (v < 0.03) continue;
        const r = Math.min(255, Math.round(v * 230));
        const g = Math.min(255, Math.round(Math.max(0, v - 0.35) * 210));
        const b = Math.min(255, Math.round(v * 140));
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(x * cell, y * cell, cell + 0.5, cell + 0.5);
      }
    }
  }
}

function drawTelemetry(hist) {
  const cv = document.getElementById('telCanvas');
  const ctx = cv.getContext('2d');
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  if (hist.length < 2) return;
  const plotLine = (vals, minV, maxV, col) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    vals.forEach((v, i) => {
      const px = (i / (vals.length - 1)) * (w - 20) + 10;
      const py = h - 15 - ((v - minV) / (maxV - minV)) * (h - 30);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  };
  plotLine(hist.map(x => x.att), -1.5, 2.0, '#00e5ff');
  plotLine(hist.map(x => x.rad), 0.0, 1.25, '#ff2e93');
  plotLine(hist.map(x => (x.bus_v - 24.0) / 5.0), 0.0, 1.2, '#39ff14');
  ctx.fillStyle = '#94a3b8'; ctx.font = '11px monospace';
  ctx.fillText('Cyan: Attitude Err | Pink: Cosmic SEU | Green: 28V Bus', 12, 16);
}

function drawRegions(regs) {
  const cv = document.getElementById('regCanvas');
  const ctx = cv.getContext('2d');
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  const items = [
    ['Sensory Cortex', regs.sensory_cortex || 0, '#00e5ff'],
    ['Radiation Amygdala', regs.radiation_amygdala || 0, '#ff2e93'],
    ['Quantum Prefrontal', regs.quantum_prefrontal || 0, '#a855f7'],
    ['Motor Thruster', regs.motor_thruster || 0, '#39ff14'],
  ];
  items.forEach((it, idx) => {
    const y = 18 + idx * 38;
    ctx.fillStyle = '#cbd5e1'; ctx.font = '12px monospace';
    ctx.fillText(it[0], 12, y + 14);
    ctx.fillStyle = '#1e293b'; ctx.fillRect(175, y, 290, 18);
    ctx.fillStyle = it[2]; ctx.fillRect(175, y, Math.min(290, it[1] * 290), 18);
    ctx.fillStyle = '#ffffff'; ctx.fillText((it[1] * 100).toFixed(0) + '%', 475, y + 14);
  });
}

function drawLIF(v_mem, spikes) {
  const cv = document.getElementById('lifCanvas');
  const ctx = cv.getContext('2d');
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  const bw = (w - 20) / v_mem.length;
  v_mem.forEach((v, i) => {
    const norm = Math.max(0.05, Math.min(1.0, (v + 82) / 36));
    const bh = norm * (h - 30);
    ctx.fillStyle = spikes[i] ? '#39ff14' : '#ffb300';
    ctx.fillRect(10 + i * bw, h - 12 - bh, Math.max(3, bw - 2), bh);
  });
  ctx.fillStyle = '#94a3b8'; ctx.font = '11px monospace';
  ctx.fillText('48 Cortical LIF Neurons (Green = Active Spike Pulse)', 12, 16);
}

async function poll() {
  try {
    const res = await fetch('/api/step');
    const d = await res.json();
    document.getElementById('k_gpu').textContent = d.gpu_name;
    document.getElementById('k_hz').textContent = d.telemetry.grid_hz.toFixed(2) + ' Hz';
    document.getElementById('k_att').textContent = d.telemetry.att.toFixed(2) + ' deg';
    document.getElementById('k_h2').textContent = d.day1_h2.cut_pct.toFixed(1) + '%';
    document.getElementById('k_rad').textContent = d.telemetry.rad.toFixed(2);
    document.getElementById('k_zne').textContent = (d.zne.snn * 100).toFixed(1) + '%';
    drawBrain3D(d.voxels);
    drawSlices2D(d.slices_2d);
    drawTelemetry(d.history);
    drawRegions(d.regions);
    drawLIF(d.v_mem, d.spikes);
    if (d.agent_logs && d.agent_logs.length > 0) {
      document.getElementById('agentBox').innerHTML = d.agent_logs.map(l =>
        `<div><b style="color:${l.ok ? '#39ff14' : '#ff2e93'}">[${l.phase}]</b> <code>${l.tool}</code> &rarr; ${l.summary}</div>`
      ).join('');
    }
  } catch (e) {}
}

async function inject(kind) {
  await fetch('/api/fault', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({kind}) });
}

async function runAgent() {
  document.getElementById('agentBox').innerHTML = '<div style="color:#00e5ff">Executing autonomous Agent Harness + ZNE mitigation...</div>';
  await fetch('/api/agent_heal', { method: 'POST' });
}

setInterval(poll, 220);
poll();
</script>
</body>
</html>
"""


def create_app() -> Flask:
    app = Flask(__name__)
    session = LiveAstroQSession()

    @app.route("/")
    def index():
        return render_template_string(HTML_PAGE)

    @app.route("/api/step")
    def api_step():
        return jsonify(session.step_once())

    @app.route("/api/fault", methods=["POST"])
    def api_fault():
        data = request.get_json(force=True) or {}
        kind = str(data.get("kind", "cosmic_seu_spike"))
        session.inject_fault(kind)
        return jsonify({"ok": True, "injected": kind})

    @app.route("/api/agent_heal", methods=["POST"])
    def api_agent_heal():
        return jsonify(session.run_agent_heal())

    return app


if __name__ == "__main__":
    app = create_app()
    print("[AstroQ-Neuro] Live 3D Volumetric Brain & ZNE Cockpit -> http://127.0.0.1:5051")
    app.run(host="127.0.0.1", port=5051, debug=False)
