"""
Deep Compute Lab Day 04 Interactive Tensor Network Web Dashboard (Flask).
Runs at http://127.0.0.1:5052 and lets you interactively sweep N (up to 64 qubits),
transverse field h/J, bond dimension chi_max, compare Area-Law vs Volume-Law MPS
against exact 2^N statevectors, verify 50-qubit GHZ, and run pytest live.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from flask import Flask, jsonify, render_template_string, request

DAY4_DIR = Path(__file__).resolve().parent.parent
if str(DAY4_DIR) not in sys.path:
    sys.path.insert(0, str(DAY4_DIR))

from mps_engine import (
    MatrixProductState,
    exact_tfim_thermodynamic_energy_per_site,
    gate_cnot,
    gate_h,
    gate_x,
)
from run_day4 import benchmark_50q_ghz, benchmark_area_vs_volume_law

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>deep-compute-lab Day 04 — 50-Qubit MPS &amp; TEBD Cockpit</title>
  <style>
    :root { --bg:#070b14; --card:#101726; --panel:#162034; --border:#263455; --text:#e2e8f0; --muted:#94a3b8; --cyan:#38bdf8; --green:#22c55e; --amber:#f59e0b; --red:#ef4444; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:"Segoe UI",Inter,system-ui,sans-serif; background:var(--bg); color:var(--text); }
    header { padding:18px 26px; background:linear-gradient(90deg,#0f172a,#171a3b); border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }
    h1 { margin:0; font-size:1.28rem; color:var(--cyan); }
    .sub { font-size:0.84rem; color:var(--muted); margin-top:3px; }
    .container { max-width:1360px; margin:0 auto; padding:20px 22px 44px; }
    .controls { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:18px; display:flex; flex-wrap:wrap; gap:14px; align-items:flex-end; }
    .ctrl { display:flex; flex-direction:column; gap:5px; font-size:0.8rem; color:var(--muted); min-width:130px; }
    input[type=number], input[type=range] { background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 8px; }
    button { background:linear-gradient(135deg,#0284c7,#4f46e5); color:#fff; border:none; padding:9px 14px; border-radius:8px; font-weight:600; cursor:pointer; font-size:0.84rem; }
    button.sec { background:var(--panel); border:1px solid var(--border); }
    button.green { background:linear-gradient(135deg,#059669,#16a34a); }
    button:disabled { opacity:0.55; cursor:wait; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(380px,1fr)); gap:16px; margin-bottom:18px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
    .card h2 { margin:0 0 12px; font-size:1.0rem; color:var(--cyan); }
    .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(145px,1fr)); gap:10px; margin-bottom:14px; }
    .kpi { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:10px; }
    .kpi .lbl { font-size:0.74rem; color:var(--muted); }
    .kpi .val { font-size:1.08rem; font-weight:700; margin-top:3px; color:#69f0ae; }
    svg { width:100%; height:240px; background:#080d1a; border:1px solid var(--border); border-radius:8px; }
    pre { margin:0; background:#080d1a; border:1px solid var(--border); border-radius:8px; padding:10px; font-size:0.78rem; color:#cbd5e1; max-height:220px; overflow:auto; }
    .pill { padding:6px 12px; border-radius:8px; background:var(--panel); border:1px solid var(--border); font-size:0.82rem; color:var(--muted); }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>⚛️ deep-compute-lab Day 04 :: Tensor Network (MPS &amp; 50-Qubit TEBD) Cockpit</h1>
      <div class="sub">Interactive Matrix Product State Simulator · Canonical QR+SVD Entanglement Spectrum · Exact 2^N Cross-Check</div>
    </div>
    <span class="pill" id="status-pill">Ready</span>
  </header>

  <div class="container">
    <div class="controls">
      <div class="ctrl"><label>Qubits N (10..64)</label><input id="inp-n" type="number" min="10" max="64" value="50" /></div>
      <div class="ctrl"><label>Transverse Field h/J</label><input id="inp-h" type="number" min="0.1" max="2.5" step="0.1" value="0.5" /></div>
      <div class="ctrl"><label>Max Bond Dim (chi)</label><input id="inp-chi" type="number" min="2" max="32" value="16" /></div>
      <div class="ctrl"><label>Trotter Steps</label><input id="inp-steps" type="number" min="8" max="40" value="20" /></div>
      <button class="green" id="btn-tebd" onclick="runTebd()">▶ Run Live TEBD</button>
      <button id="btn-fid" onclick="runFidelity()">📈 10q Exact vs MPS Audit</button>
      <button class="sec" id="btn-ghz" onclick="runGhz()">🔗 50-Qubit GHZ Check</button>
      <button class="sec" id="btn-pytest" onclick="runPytest()">🧪 Run Day 4 Pytest</button>
    </div>

    <div class="kpis">
      <div class="kpi"><div class="lbl">TEBD Energy E0/N</div><div class="val" id="k-tebd">—</div></div>
      <div class="kpi"><div class="lbl">Exact Onsager E0/N</div><div class="val" id="k-exact">—</div></div>
      <div class="kpi"><div class="lbl">Mid-Chain S(rho_A)</div><div class="val" id="k-ent">—</div></div>
      <div class="kpi"><div class="lbl">Max Bond Used</div><div class="val" id="k-chi">—</div></div>
      <div class="kpi"><div class="lbl">50q GHZ &lt;Z0 Z49&gt;</div><div class="val" id="k-ghz">—</div></div>
    </div>

    <div class="grid">
      <div class="card">
        <h2>1. Imaginary-Time TEBD Ground-State Energy Descent</h2>
        <svg id="svg-energy" viewBox="0 0 560 240"></svg>
      </div>
      <div class="card">
        <h2>2. Bond Entanglement Entropy S(rho_A) Across All Cuts</h2>
        <svg id="svg-entropy" viewBox="0 0 560 240"></svg>
      </div>
      <div class="card">
        <h2>3. 10-Qubit Area-Law vs Volume-Law Fidelity vs Exact 2^10</h2>
        <svg id="svg-fidelity" viewBox="0 0 560 240"></svg>
      </div>
      <div class="card">
        <h2>4. Live Execution Log &amp; Pytest Output</h2>
        <pre id="raw-log">Click "Run Live TEBD" or any check above...</pre>
      </div>
    </div>
  </div>

  <script>
    function setStatus(s) { document.getElementById("status-pill").textContent = s; }

    function drawLineChart(svgId, xs, ys, refY, color, yLabel) {
      const svg = document.getElementById(svgId);
      const w = 560, h = 240, padL = 52, padR = 18, padT = 18, padB = 28;
      let yMin = Math.min(...ys, refY !== null ? refY : ys[0]);
      let yMax = Math.max(...ys, refY !== null ? refY : ys[0]);
      const span = Math.max(1e-6, yMax - yMin);
      yMin -= 0.1 * span; yMax += 0.1 * span;
      const xOf = i => padL + (i / Math.max(1, xs.length - 1)) * (w - padL - padR);
      const yOf = v => padT + (1 - (v - yMin) / (yMax - yMin)) * (h - padT - padB);

      let out = `<text x="8" y="14" fill="#94a3b8" font-size="11">${yLabel}</text>`;
      if (refY !== null) {
        const ry = yOf(refY);
        out += `<line x1="${padL}" y1="${ry}" x2="${w-padR}" y2="${ry}" stroke="#38bdf8" stroke-dasharray="5,4" stroke-width="1.5"/>`;
        out += `<text x="${w-padR-4}" y="${ry-5}" fill="#38bdf8" font-size="10" text-anchor="end">Exact ${refY.toFixed(4)}</text>`;
      }
      let d = "";
      ys.forEach((v, i) => { d += (i === 0 ? "M " : "L ") + `${xOf(i)} ${yOf(v)} `; });
      out += `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.4"/>`;
      ys.forEach((v, i) => {
        out += `<circle cx="${xOf(i)}" cy="${yOf(v)}" r="3.2" fill="${color}"/>`;
      });
      svg.innerHTML = out;
    }

    function drawBarChart(svgId, labels, vals) {
      const svg = document.getElementById(svgId);
      const w = 560, h = 240, padL = 44, padR = 16, padT = 18, padB = 28;
      const maxV = Math.max(1.05, ...vals);
      const bw = (w - padL - padR) / Math.max(1, vals.length);
      let out = `<text x="8" y="14" fill="#94a3b8" font-size="11">S(rho_A) bits</text>`;
      vals.forEach((v, i) => {
        const bh = (v / maxV) * (h - padT - padB);
        const x = padL + i * bw + 2;
        const y = h - padB - bh;
        out += `<rect x="${x}" y="${y}" width="${Math.max(3, bw - 4)}" height="${bh}" fill="#22c55e" rx="2"/>`;
      });
      svg.innerHTML = out;
    }

    function drawFidelity(chis, area, vol) {
      const svg = document.getElementById("svg-fidelity");
      const w = 560, h = 240, padL = 48, padR = 18, padT = 22, padB = 30;
      const xOf = i => padL + (i / Math.max(1, chis.length - 1)) * (w - padL - padR);
      const yOf = v => padT + (1 - v / 1.05) * (h - padT - padB);
      let out = `<text x="52" y="14" fill="#22c55e" font-size="11">■ Area-Law (d=4)</text><text x="180" y="14" fill="#ef4444" font-size="11">■ Volume-Law (d=12)</text>`;
      const mkPath = (arr, col) => {
        let d = "";
        arr.forEach((v, i) => { d += (i === 0 ? "M " : "L ") + `${xOf(i)} ${yOf(v)} `; });
        out += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.4"/>`;
        arr.forEach((v, i) => { out += `<circle cx="${xOf(i)}" cy="${yOf(v)}" r="4" fill="${col}"/>`; });
      };
      mkPath(area, "#22c55e");
      mkPath(vol, "#ef4444");
      chis.forEach((c, i) => { out += `<text x="${xOf(i)}" y="${h-8}" fill="#94a3b8" font-size="11" text-anchor="middle">χ=${c}</text>`; });
      svg.innerHTML = out;
    }

    async function runTebd() {
      const btn = document.getElementById("btn-tebd");
      btn.disabled = true;
      setStatus("Running live N-qubit TEBD...");
      try {
        const res = await fetch("/api/run/tebd", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            num_qubits: parseInt(document.getElementById("inp-n").value),
            h: parseFloat(document.getElementById("inp-h").value),
            max_bond_dim: parseInt(document.getElementById("inp-chi").value),
            steps: parseInt(document.getElementById("inp-steps").value),
          }),
        });
        const d = await res.json();
        document.getElementById("k-tebd").textContent = d.final_energy_per_site.toFixed(5);
        document.getElementById("k-exact").textContent = d.exact_thermodynamic.toFixed(5);
        document.getElementById("k-ent").textContent = d.midchain_entropy.toFixed(4) + " bits";
        document.getElementById("k-chi").textContent = d.max_bond_used;
        drawLineChart("svg-energy", d.steps_idx, d.energy_curve, d.exact_thermodynamic, "#f59e0b", "E0/N");
        drawBarChart("svg-entropy", d.bond_cuts, d.bond_entropies);
        document.getElementById("raw-log").textContent = JSON.stringify(d, null, 2);
        setStatus(`TEBD ${d.num_qubits}q complete (${d.elapsed_s}s)`);
      } finally { btn.disabled = false; }
    }

    async function runFidelity() {
      const btn = document.getElementById("btn-fid"); btn.disabled = true;
      setStatus("Running 10q Exact vs MPS audit...");
      try {
        const res = await fetch("/api/run/fidelity", { method: "POST" });
        const d = await res.json();
        drawFidelity(d.chis, d.area_fid, d.vol_fid);
        document.getElementById("raw-log").textContent = JSON.stringify(d, null, 2);
        setStatus("10q Exact vs MPS Audit Complete");
      } finally { btn.disabled = false; }
    }

    async function runGhz() {
      const btn = document.getElementById("btn-ghz"); btn.disabled = true;
      setStatus("Verifying 50-qubit GHZ...");
      try {
        const res = await fetch("/api/run/ghz", { method: "POST" });
        const d = await res.json();
        document.getElementById("k-ghz").textContent = `${d.zz_0_49.toFixed(6)} (${d.elapsed_ms.toFixed(1)} ms)`;
        document.getElementById("raw-log").textContent = JSON.stringify(d, null, 2);
        setStatus("50-Qubit GHZ Verified");
      } finally { btn.disabled = false; }
    }

    async function runPytest() {
      const btn = document.getElementById("btn-pytest"); btn.disabled = true;
      setStatus("Running Day 4 pytest...");
      try {
        const res = await fetch("/api/run/pytest", { method: "POST" });
        const d = await res.json();
        document.getElementById("raw-log").textContent = d.stdout + "\n" + (d.stderr || "");
        setStatus(d.ok ? "Day 4 Pytest PASSED" : "Day 4 Pytest FAILED");
      } finally { btn.disabled = false; }
    }

    (async () => { await runTebd(); await runFidelity(); await runGhz(); })();
  </script>
</body>
</html>
"""


def run_interactive_tebd(
    num_qubits: int = 50, J: float = 1.0, h: float = 0.5, max_bond_dim: int = 16, steps: int = 20
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    num_qubits = max(6, min(64, int(num_qubits)))
    max_bond_dim = max(2, min(32, int(max_bond_dim)))
    steps = max(4, min(40, int(steps)))
    dtau = 0.08
    dev = torch.device("cpu")

    mps = MatrixProductState(num_qubits=num_qubits, max_bond_dim=max_bond_dim, device=dev)
    H_g = gate_h(dev)
    for q in range(num_qubits):
        mps.apply_1q(H_g, q)

    X_np = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    ZZ_np = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)
    U_zz = torch.tensor(np.diag(np.exp(dtau * J * np.diag(ZZ_np))), dtype=torch.complex128, device=dev)
    U_xh = torch.tensor(np.cosh(0.5 * dtau * h) * np.eye(2) + np.sinh(0.5 * dtau * h) * X_np, dtype=torch.complex128, device=dev)
    X_op = gate_x(dev)

    energy_curve: List[float] = []
    for _ in range(steps):
        for q in range(num_qubits):
            mps.apply_1q(U_xh, q)
        for q in range(0, num_qubits - 1, 2):
            mps.apply_2q_adjacent(U_zz, q, normalize=True)
        for q in range(1, num_qubits - 1, 2):
            mps.apply_2q_adjacent(U_zz, q, normalize=True)
        for q in range(num_qubits):
            mps.apply_1q(U_xh, q)
        mps.normalize()
        zz_sum = sum(mps.expectation_2q_zz(q, q + 1) for q in range(num_qubits - 1))
        x_sum = sum(mps.expectation_1q(X_op, q) for q in range(num_qubits))
        energy_curve.append(round((-J * zz_sum - h * x_sum) / num_qubits, 5))

    cuts = list(range(0, num_qubits - 1, max(1, (num_qubits - 1) // 18)))
    bond_entropies = [round(mps.entanglement_entropy(b), 4) for b in cuts]
    mid_ent = mps.entanglement_entropy(num_qubits // 2 - 1)
    exact_inf = exact_tfim_thermodynamic_energy_per_site(J, h)

    return {
        "num_qubits": num_qubits,
        "h": h,
        "steps_idx": list(range(1, steps + 1)),
        "energy_curve": energy_curve,
        "final_energy_per_site": energy_curve[-1],
        "exact_thermodynamic": round(exact_inf, 5),
        "midchain_entropy": round(mid_ent, 4),
        "max_bond_used": max(mps.bond_dims),
        "bond_cuts": cuts,
        "bond_entropies": bond_entropies,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def create_app() -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return render_template_string(HTML)

    @app.post("/api/run/tebd")
    def api_tebd():
        payload = request.get_json(silent=True) or {}
        res = run_interactive_tebd(
            num_qubits=payload.get("num_qubits", 50),
            h=payload.get("h", 0.5),
            max_bond_dim=payload.get("max_bond_dim", 16),
            steps=payload.get("steps", 20),
        )
        return jsonify(res)

    @app.post("/api/run/fidelity")
    def api_fidelity():
        return jsonify(benchmark_area_vs_volume_law(n_qubits=10))

    @app.post("/api/run/ghz")
    def api_ghz():
        return jsonify(benchmark_50q_ghz())

    @app.post("/api/run/pytest")
    def api_pytest():
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-v"],
            cwd=str(DAY4_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        return jsonify({"ok": proc.returncode == 0, "stdout": proc.stdout, "stderr": proc.stderr})

    return app


if __name__ == "__main__":
    app = create_app()
    print("\n=====================================================================")
    print("  deep-compute-lab Day 04 :: Tensor Network Cockpit")
    print("  Open in browser: http://127.0.0.1:5052")
    print("=====================================================================\n")
    app.run(host="127.0.0.1", port=5052, debug=False, use_reloader=False)
