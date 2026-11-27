# ⚡ NeuroQ-Grid: Neuromorphic-Quantum Autonomous Co-Processor for Global AI-Era Clean Power Grids

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg?logo=python&logoColor=white)](https://python.org)
[![PyTorch Autograd](https://img.shields.io/badge/PyTorch-Surrogate%20BPTT%20%2B%20QAOA-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Quantum Ising QAOA](https://img.shields.io/badge/Quantum%20AI-10--Qubit%20Ising%20QAOA%20(92.3%25)-00E5FF.svg)]()
[![Open Quantum Noise](https://img.shields.io/badge/Open%20Quantum-Kraus%20T1%2FT2%20%26%20Depolarizing-A855F7.svg)]()
[![Quantum Kernel Defense](https://img.shields.io/badge/Quantum%20Kernel-100%25%20FDIA%20Detection-39FF14.svg)]()
[![Neuromorphic ALIF](https://img.shields.io/badge/Neuromorphic-Dale%20ALIF%20%2B%20R--STDP%20(10.9x%20Energy)-FFB300.svg)]()
[![deep-compute-lab Linked](https://img.shields.io/badge/Linked%20Project-deep--compute--lab-blueviolet.svg)](https://github.com/arunjyotisarmarsece24-jpg/deep-compute-lab)
[![Tests Passing](https://img.shields.io/badge/pytest-12%2F12%20Passed-brightgreen.svg)](tests/)

> **A 100% pure-software, locally executable Neuromorphic AI + Quantum AI research engine tackling one of the world's most urgent crises: stabilizing renewable-heavy power grids against hyperscaler AI data-center load surges, cascading transmission blackouts, and cyber-physical False-Data-Injection Attacks (FDIA).**  
> *Designed & Engineered by **Arunjyoti Sarma** — natively linked with [`deep-compute-lab`](https://github.com/arunjyotisarmarsece24-jpg/deep-compute-lab).*

---

## 🎬 Real-Time Telemetry: Arresting an AI-Era Cascading Grid Blackout

![NeuroQ-Grid Live Telemetry Animation](results/06_neuroq_live_telemetry.gif)

---

## 🌍 The Trending Global Crisis: Why Classical Grid AI Fails

As hyperscale AI training clusters draw sudden multi-hundred-megawatt step loads onto grids dominated by intermittent solar and wind generation, grid operators hit a **two-timescale computational wall**:

1. **Millisecond Transient Instability (Swing-Equation Collapse):**  
   Grid frequencies ($\omega_i$) and phase angles ($\delta_i$) evolve via coupled nonlinear Swing Equations ($2H_i / \omega_0 \cdot \dot{\omega}_i = P_{m,i} - P_{e,i}(\delta) - D_i \Delta f_i / f_0$). Synchronous Transformers and dense ANNs waste continuous FLOPs during steady state and introduce batching jitter during sub-second Rate-of-Change-of-Frequency (RoCoF) spikes.
2. **NP-Hard Combinatorial Re-Dispatch (Unit Commitment & Congestion Relief):**  
   Selecting the optimal subset of clean BESS batteries, AI workload deferral levers, and reserves under $N-1$/$N-2$ line outages is an **NP-hard QUBO / Ising Spin-Glass problem** ($2^N$ states). Standard cold-start quantum variational circuits (QAOA) suffer from barren plateaus and slow classical convergence during emergencies.

### The NeuroQ-Grid Solution
**NeuroQ-Grid** couples **Neuromorphic Spiking Intelligence** with **Differentiable Quantum Circuits** in a closed-loop software co-processor that runs completely locally on CPU or GPU:

```
+------------------------------------------------------------------------------------+
|                   IEEE 14-BUS NONLINEAR SWING-EQUATION PHYSICS                     |
|  14 Buses | 20 Thermal Branches | 4-Substep RK4 Solver | AI Surges & N-2 Trips    |
+-----------------------------------------+------------------------------------------+
                                          | (df, RoCoF, Line Loading, Phase Spread)
                                          v
+------------------------------------------------------------------------------------+
|                NEUROMORPHIC SPIKING CORE (Event-Driven, 10.9x Less Energy)         |
|  * ON/OFF Delta Spike Encoder (Send-on-Delta Sparsity: ~54% silent)                |
|  * 64-Neuron Dale's Law (80% E / 20% I) Adaptive LIF (ALIF) Reservoir              |
|  * Fast-Sigmoid Surrogate-Gradient BPTT -> Predicts Warm-Start QAOA Angles         |
|  * Online Three-Factor R-STDP -> Real-Time Reserve Trim Without Backprop           |
+-----------------------------------------+------------------------------------------+
                                          | Warm-Start (gamma_0, beta_0) + Deficit
                                          v
+------------------------------------------------------------------------------------+
|                  PURE-SOFTWARE PYTORCH QUANTUM AI ENGINE                           |
|  * 10-Qubit Ising QAOA (Autograd + Exact Diagonalization Ground-Truth Verification)|
|  * Open-Quantum Density Matrix Kraus Noise Simulator (Depolarizing, T1, T2)        |
|  * 4-Qubit ZZ-Feature-Map Quantum Fidelity Kernel (100% FDIA Cyber Defense)        |
+-----------------------------------------+------------------------------------------+
                                          | Optimal Clean Dispatch |x_0 ... x_9>
                                          v
+------------------------------------------------------------------------------------+
|            deep-compute-lab BRIDGE (SpinOperator + Spartan-7 Q8.8 RTL)             |
|  * Exports 56-term Ising Hamiltonian to CUDA-Q `SpinOperator` / `PauliTerm`        |
|  * Quantizes 640 R-STDP Weights to 16-bit Signed Q8.8 Hex for Arty S7 FPGA         |
+------------------------------------------------------------------------------------+
```

---

## 📊 Verified Local Benchmark Results

Executed via `python run_all.py --qaoa-steps 30` on local Windows CPU (`torch 2.6.0+cpu`):

| Crisis Scenario | Uncontrolled Grid | NeuroQ-Grid | Cold QAOA Ratio | **Neuro Warm QAOA** | Entanglement $S(A:B)$ | SNN Bio-Energy Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ai_surge_cascade`** (+85 MW AI Surge + -45 MW Solar Drop + N-1) | **BLACKOUT** (`58.63 Hz`) | **STABILIZED** (`59.74 Hz`) | `84.86%` | **`92.31%`** | `1.192 bits` | **`10.9x`** |
| **`n2_blackout`** (Twin N-2 Corridor Fault + +72 MW Surge) | **BLACKOUT** (`58.94 Hz`) | **STABILIZED** (`59.80 Hz`) | `83.11%` | **`90.40%`** | `1.154 bits` | **`10.9x`** |
| **`fdia_cyber`** (PMU Telemetry Spoofing + Load Swing) | **STRESS** (`59.49 Hz`) | **STABILIZED** (`59.88 Hz`) | `92.88%` | `82.10%` | `2.103 bits` | **`11.2x`** |

- **Quantum Fidelity Kernel Cyber-Defense (`4-Qubit ZZ-Feature-Map`):** **`100.0%` Test Accuracy** (`1.0` Precision / `1.0` Recall) separating Cyber FDIA Spoofing from Physical Faults.
- **Exact `deep-compute-lab` Bridge Export:** `56` Ising Pauli Terms + `640` quantized 16-bit signed `Q8.8` RTL weights (`[10, 64]`).

---

## 📈 Scientific Telemetry & Visualizations

| Grid Blackout Arrest & Thermal Relief | Cold vs Neuromorphic Warm-Start QAOA |
| :---: | :---: |
| ![Grid Cascade](results/01_grid_cascade_vs_neuroq.png) | ![QAOA Warmstart](results/02_qaoa_landscape_and_neuro_warmstart.png) |

| Open-Quantum Kraus Noise ($T_1$, $T_2$, Depolarizing) | Neuromorphic ALIF Spikes, R-STDP & SOP Energy |
| :---: | :---: |
| ![Open Quantum Noise](results/03_open_quantum_lindblad_noise.png) | ![Neuromorphic Spikes](results/04_neuromorphic_spikes_and_energy.png) |

| Quantum Fidelity Kernel Cyber-Defense (`100%` Acc) |
| :---: |
| ![Quantum Kernel Cyber Defense](results/05_quantum_kernel_cyber_defense.png) |

---

## 🔗 Linking Directly with `deep-compute-lab`

`NeuroQ-Grid` is architected as a flagship continuation of [`deep-compute-lab`](https://github.com/arunjyotisarmarsece24-jpg/deep-compute-lab) (advancing **Day 02: Open-Quantum Noise Channels** and **Day 05: Neuromorphic QAOA Combinatorial Optimization**):

1. **CUDA-Q `SpinOperator` Bridge (`neuroq_grid/bridges/deep_compute_bridge.py`):**  
   Automatically detects an adjacent `deep-compute-lab` (`day1/gpu-quantum-sim/src/cudaq_runtime.py`) checkout and converts the 10-qubit Power Grid Ising Hamiltonian into native `SpinOperator` / `PauliTerm` objects (`56` Pauli terms).
2. **Spartan-7 FPGA Verilog RTL Export:**  
   Quantizes NeuroQ-Grid's online R-STDP synaptic weights into 16-bit signed **Q8.8 fixed-point hex** compatible with `deep-compute-lab`'s [`lif_neuron_q8_8.v`](../../day1/gpu-quantum-sim/hardware/rtl/lif_neuron_q8_8.v) and [`stdp_synapse.v`](../../day1/gpu-quantum-sim/hardware/rtl/stdp_synapse.v).

---

## 🚀 Quickstart (Runs 100% Locally on Your PC)

### 1. Interactive Windows Launcher
Double-click [`run_lab.bat`](run_lab.bat):
- **`[1]`** Run Full Benchmark Suite + Generate All Plots & Animated GIF (`python run_all.py`)
- **`[2]`** Launch Infinite Continuous Learning Web Cockpit (`http://127.0.0.1:5050`)
- **`[3]`** Run Full `pytest` Verification Suite (`12/12` tests)
- **`[4]`** Run Severe N-2 Corridor Blackout Scenario

### 2. CLI Execution (PowerShell)
```powershell
pip install -r requirements.txt

# Run full 12-test pytest suite
python -m pytest -v

# Run full benchmark & regenerate plots + GIF + JSON summary
python run_all.py

# Launch Infinite Continuous Learning & Quantum Command Center (t -> inf)
python -m neuroq_grid.web_dashboard.app
```

---

## 📁 Project Architecture

- `neuroq_grid/physics/ieee14_grid.py`: IEEE 14-bus topology, 4-substep RK4 nonlinear Swing Equations, cascading line thermal trips, AI surge & FDIA scenarios.
- `neuroq_grid/quantum/statevector_engine.py`: Hardware-adaptive PyTorch $2^n$ statevector simulator (L1 CPU for $\le 12$ qubits, CUDA GPU for $\ge 13$ qubits) with autograd gates and bipartite von Neumann entropy.
- `neuroq_grid/quantum/open_quantum_noise.py`: Exact density-matrix Kraus channel simulator (Depolarizing, $T_1$ Amplitude Damping, $T_2$ Phase Damping).
- `neuroq_grid/quantum/ising_qaoa.py`: Swing-Equation RoCoF conservation deficit estimator, QUBO-to-Ising Hamiltonian mapper, exact spectrum verifier, and QAOA solver.
- `neuroq_grid/quantum/quantum_kernel.py`: 4-qubit ZZ-Feature-Map Quantum Fidelity Kernel classifier for FDIA cyber-attack detection.
- `neuroq_grid/neuromorphic/spiking_core.py`: Delta spike encoder, Dale's Law 80/20 ALIF reservoir, Fast-Sigmoid Surrogate-Gradient BPTT, and SOP vs MAC energy counter.
- `neuroq_grid/neuromorphic/rstdp_plasticity.py`: Online Three-Factor R-STDP eligibility trace engine.
- `neuroq_grid/neuromorphic/neuro_quantum_bridge.py`: Closed-loop SNN warm-started QAOA co-processor.
- `neuroq_grid/neuromorphic/live_session.py`: `ContinuousNeuroQStream` infinite non-resetting time & online learning engine (`t = 0 -> inf`).
- `neuroq_grid/bridges/deep_compute_bridge.py`: `deep-compute-lab` `SpinOperator` + Q8.8 FPGA RTL exporter.
- `neuroq_grid/web_dashboard/app.py`: Live infinite-streaming Flask Canvas/SVG Command Center with flying action-potential pulses, 2-neuron synaptic oscilloscope, R-STDP heatmap, 10-qubit entanglement ring, and interactive crisis injectors.
