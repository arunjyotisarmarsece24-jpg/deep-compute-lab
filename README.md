# deep-compute-lab

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg?logo=python&logoColor=white)](https://python.org)
[![NVIDIA CUDA-Q](https://img.shields.io/badge/NVIDIA-CUDA--Q%20%2F%20cuStateVec-76B900.svg?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-quantum)
[![FPGA Target](https://img.shields.io/badge/FPGA-Xilinx%20Spartan--7%20XC7S50-red.svg)](day1/gpu-quantum-sim/hardware/arty_s7_spec.md)
[![Verilog HDL](https://img.shields.io/badge/HDL-Synthesizable%20Verilog%20RTL-orange.svg)](day1/gpu-quantum-sim/hardware/rtl/)
[![Neuromorphic STDP](https://img.shields.io/badge/Plasticity-Spike--Timing--Dependent%20Plasticity-purple.svg)]()
[![Chemical Accuracy](https://img.shields.io/badge/VQE%20Error-0.000063%20mHa-brightgreen.svg)]()

> **GPU, HDL, Quantum, Neuromorphic, Embedded Systems, AI & ML Research Lab**  
> *Principal Investigator / Author:* **Arunjyoti Sarma** ([@arunjyotisarmarsece24-jpg](https://github.com/arunjyotisarmarsece24-jpg))

---

## 🎬 Real-Time Research Telemetry: Neuromorphic Learning & Quantum State Evolution

This animated telemetry capture displays the synchronized execution of our **Leaky Integrate-and-Fire (LIF)** spiking neural population, **Spike-Timing-Dependent Plasticity (STDP)** weight updates, **bipartite von Neumann entanglement entropy**, and **VQE chemical ground-state energy descent**:

![Neuromorphic Quantum Learning Animation](day1/gpu-quantum-sim/results/neuromorphic_quantum_learning.gif)

---

## 🔬 Scientific Architecture & Co-Design

`deep-compute-lab` unites **GPU acceleration (NVIDIA CUDA-Q, cuStateVec)**, **Neuromorphic Spiking Dynamics (LIF + STDP)**, **Quantum Variational Chemistry (UCCSD + PySCF)**, and **Synthesizable FPGA Hardware (Verilog HDL on Xilinx Spartan-7)**:

```
       +---------------------------------------------------------------------------------+
       |                        deep-compute-lab System Architecture                     |
       +---------------------------------------------------------------------------------+
                                                 |
         +---------------------------------------+---------------------------------------+
         |                                                                               |
         v                                                                               v
+---------------------------------------+               +---------------------------------------+
|        Neuromorphic SNN Core          |               |       Quantum Co-Processor Engine     |
|   8-Neuron Leaky Integrate-and-Fire   |               |   NVIDIA CUDA-Q / cuStateVec Kernel   |
|   C_m dV/dt = -g_L(V - E_L) + I_syn   |  Synaptic     |   4-Qubit UCCSD Statevector Simulation|
|   STDP: dW_ij = eta(pre*post - decay) |  Angles       |   Exact Jordan-Wigner 15-term H2      |
|   (Synthesizable Verilog HDL RTL)     +-------------->+   von Neumann Entropy S(A:B)          |
+-------------------+-------------------+               +-------------------+-------------------+
                    |                                                       |
                    +---------------------------+---------------------------+
                                                |
                                                v
                                 +------------------------------+
                                 |  Real-Time Research Cockpit  |
                                 |  Spikes + Plasticity + VQE   |
                                 +------------------------------+
```

---

## ⚡ FPGA Digital Timing: Cycle-Accurate Verilog RTL Waveforms

Our co-processor includes synthesizable IEEE 1364-2001 Verilog RTL in [`day1/gpu-quantum-sim/hardware/rtl/`](day1/gpu-quantum-sim/hardware/rtl/):
- [`lif_neuron_q8_8.v`](day1/gpu-quantum-sim/hardware/rtl/lif_neuron_q8_8.v): 16-bit signed Q8.8 fixed-point neuron ODE with refractory state machine.
- [`stdp_synapse.v`](day1/gpu-quantum-sim/hardware/rtl/stdp_synapse.v): Online dual-trace Spike-Timing-Dependent Plasticity learning engine.
- [`quantum_phase_accumulator.v`](day1/gpu-quantum-sim/hardware/rtl/quantum_phase_accumulator.v): AXI4-Lite variational parameter phase angle accumulator.

Cycle-accurate digital waveforms simulated across a 100 MHz clock domain:

![FPGA RTL Digital Waveforms](day1/gpu-quantum-sim/results/fpga_rtl_waveforms.png)

---

## 📅 30-Day Research Trajectory

| Day | Project & Core Module | Key Innovations & Hardware Milestones | Status |
|:---:|:---|:---|:---:|
| **Day 01** | [`day1/gpu-quantum-sim`](day1/gpu-quantum-sim/) | **GPU Quantum Simulation, Neuromorphic STDP & FPGA Co-Design**<br>• 27-qubit statevector simulation on NVIDIA cuStateVec (OOM safety guard @ 28 qubits, 4.29 GB VRAM limit)<br>• Molecular H₂ VQE (STO-3G Jordan-Wigner 15-term Hamiltonian, UCCSD ansatz)<br>• **0.000063 mHa** max error vs exact FCI across 45 bond lengths ($0.30 - 2.50\text{ \AA}$)<br>• Bipartite von Neumann entanglement entropy $S(A:B) = -\mathrm{Tr}(\rho_A \log_2 \rho_A)$<br>• Synthesizable Verilog HDL cores (`lif_neuron_q8_8.v`, `stdp_synapse.v`, `quantum_phase_accumulator.v`)<br>• Digilent Arty S7 (Spartan-7 XC7S50) hardware architecture spec<br>• Live GUI Research Cockpit (`live_cockpit.py`) | **Complete (17/17 Tests Passed)** |
| **Day 02** | [`day2/neuroq-grid`](day2/neuroq-grid/) | **NeuroQ-Grid: Neuromorphic-Quantum Autonomous Co-Processor for AI-Era Clean Power Grids**<br>• IEEE 14-Bus nonlinear Swing-Equation RK4 simulator (AI hyperscaler surges, N-1/N-2 cascading trips, NERC 59.3 Hz UFLS blackout prevention)<br>• 10-Qubit Ising QAOA optimal dispatch (`92.31%` warm-start approx ratio vs `84.86%` cold-start) verified against exact $2^{10}$ diagonalization<br>• Open-Quantum density-matrix Kraus channels (Depolarizing, $T_1$ amplitude damping, $T_2$ phase damping) & Quantum Purity $\mathrm{Tr}(\rho^2)$<br>• 4-Qubit ZZ-Feature-Map Quantum Fidelity Kernel (`100.0%` FDIA cyber-spoofing detection accuracy)<br>• 64-Neuron Dale's Law (80/20 E/I) ALIF reservoir + Surrogate-Gradient BPTT + online Three-Factor R-STDP (`10.9×` SOP bio-energy savings)<br>• Infinite continuous-time Web Command Center (`t = 0 → ∞`, live action-potential pulses) & `SpinOperator` + Q8.8 RTL bridge | **Complete (12/12 Tests Passed)** |
| **Day 03 / ASIC** | [`cortex-ams45`](cortex-ams45/) | **CORTEX-AMS45: 45nm Sub-Threshold Analog-Mixed-Signal Neuromorphic SoC & Arty S7 HIL**<br>• **Cadence Spectre (GPDK 45nm):** Sub-Vt Neural OTA ($V_{DD}=0.80\text{ V}$, $g_m/I_D=31.41\text{ V}^{-1}$, `51.12 dB`, `74.33°` PM across `TT/FF/SS`, `84.01 nV/rtHz` @ 100 kHz)<br>• **Sub-Vt DPI-LIF + MTCMOS (`g45p1hvt`):** `46.43 µW` active $\to$ `25.04 nW` standby (**1854.8×** power cut)<br>• **Mixed-Signal Blocks:** `17.30 kHz` $g_m\text{-}C$ bio-filter, `58.32 MHz` Ring VCO (PSS/Pnoise `-97.9 dBc/Hz` @ 1 MHz), 6-bit IDAC (`0.29–747.65 nA`)<br>• **Virtuoso OpenAccess:** 7 cells / 15 cellviews (`cortex_ams45_analog_top`, common-centroid diff-pair, interdigitated MIM caps)<br>• **Xcelium AMS + Genus + Innovus:** Closed-loop STDP (`24 -> 63`), `100 MHz` (`+6.560 ns` slack, `0.8187 mW`, `0` LVS, `13,946.4 µm²` core, GDSII)<br>• **Arty S7 FPGA HIL + Google Colab T4:** `0xA55A` 115200-baud UART verified + T4 GPU 6-bit IDAC SNN notebook | **Complete (7/7 Stages Verified)** |
| **Day 04** | `day4/cudaq-tensor-networks` | Tensor network contraction (MPS/PEPS) for 50+ qubit simulations | Upcoming |
| **Day 05** | `day5/qaoa-combinatorial-opt` | Quantum Approximate Optimization Algorithm with neuromorphic parameter updates | Upcoming |
| **Day 06–30** | *Full Deep Compute Roadmap* | Multi-GPU distributed statevectors, STDP quantum feedback, cryo-CMOS interface | Planned |

---

## 📊 Day 1 Research Benchmark Artifacts

| Benchmark Artifact | Visualization | Description |
|:---:|:---:|:---|
| **Real-Time Visual Cockpit** | ![Cockpit Telemetry](day1/gpu-quantum-sim/results/cockpit_telemetry.png) | 6-panel synchronized telemetry: membrane voltages, spike raster, STDP matrix, statevector, entanglement entropy, and VQE convergence. |
| **GHZ 27-Qubit Scaling** | ![GHZ Benchmark](day1/gpu-quantum-sim/results/ghz_benchmark.png) | Wall-clock runtime vs qubit count up to $n=27$ ($2^{27} = 134,217,728$ amplitudes). |
| **GPU Acceleration Factor** | ![GHZ Speedup](day1/gpu-quantum-sim/results/ghz_speedup.png) | Acceleration speedup of NVIDIA cuStateVec over multithreaded host CPU. |
| **Molecular Potential Energy Surface** | ![H2 PES](day1/gpu-quantum-sim/results/h2_pes.png) | H₂ dissociation curve across 45 bond lengths ($0.30 - 2.50\text{ \AA}$), capturing exact $2 \times E(\text{H atom}) = -0.93316\text{ Ha}$. |
| **Chemical Accuracy Validation** | ![H2 Error](day1/gpu-quantum-sim/results/h2_error.png) | VQE error strictly below 1.6 mHa chemical accuracy ($0.000063\text{ mHa}$ residual). |

---

## ⚡ Day 2 Research Benchmark Artifacts: [`day2/neuroq-grid`](day2/neuroq-grid/)

Solving the **Global AI Data-Center Energy & Clean Grid Blackout Crisis** with closed-loop **Neuromorphic SNNs (ALIF + Surrogate BPTT + R-STDP)** and **Quantum AI (10-Qubit Ising QAOA + Kraus Noise + Quantum Fidelity Kernel)**:

| Benchmark Artifact | Visualization | Description |
|:---:|:---:|:---|
| **Live Grid Blackout Arrest (GIF)** | ![NeuroQ-Grid Live Telemetry](day2/neuroq-grid/results/06_neuroq_live_telemetry.gif) | Real-time IEEE 14-bus frequency collapse arrest (`58.63 Hz` blackout $\to$ `59.74 Hz` stabilized) driven by ALIF spike bursts. |
| **Grid Cascade vs NeuroQ-Grid** | ![Grid Cascade](day2/neuroq-grid/results/01_grid_cascade_vs_neuroq.png) | Bus frequencies, transmission thermal loading relief, and carbon-aware clean reserve dispatch. |
| **Cold vs SNN Warm-Start QAOA** | ![QAOA Warmstart](day2/neuroq-grid/results/02_qaoa_landscape_and_neuro_warmstart.png) | Neuromorphic warm-start QAOA (`92.31%` approx ratio) vs cold-start QAOA (`84.86%`), entanglement entropy, and top basis states. |
| **Open-Quantum Kraus Noise** | ![Open Quantum Noise](day2/neuroq-grid/results/03_open_quantum_lindblad_noise.png) | NISQ decoherence impact ($T_1$, $T_2$, Depolarizing) on state purity $\mathrm{Tr}(\rho^2)$, fidelity, and mixed entropy $S(\rho)$. |
| **Neuromorphic Spikes & Bio-Energy** | ![Neuromorphic Spikes](day2/neuroq-grid/results/04_neuromorphic_spikes_and_energy.png) | Dale's Law 64-neuron spike raster, online R-STDP $\Delta W_{ij}$ adaptation, and `10.9×` SOP vs ANN FLOP energy savings. |
| **Quantum Kernel Cyber Defense** | ![Quantum Kernel](day2/neuroq-grid/results/05_quantum_kernel_cyber_defense.png) | 4-qubit ZZ-Feature-Map Gram matrix separating Cyber FDIA spoofing from physical faults (`100.0%` test accuracy). |

### Day 2 Quickstart (Infinite Continuous Streaming Cockpit)
```powershell
cd day2/neuroq-grid
python -m pytest -v
python -m neuroq_grid.web_dashboard.app
```
Open **`http://127.0.0.1:5050`** (or run `python run_all.py` / `run_lab.bat`).

---

## 🚀 Quickstart Guide

### 1-Click Interactive Menu (Windows)
Double-click [`run_lab.bat`](run_lab.bat) in the repository root:
```cmd
run_lab.bat
```
- Press **`1`** : Launch the Live Neuromorphic-Quantum GUI Cockpit
- Press **`2`** : Export high-resolution animated learning GIF
- Press **`3`** : Run Spartan-7 FPGA Verilog RTL digital waveform simulator
- Press **`4`** : Run all 17 unit tests (`pytest tests/ -v`)
- Press **`5`** : Run full 27-qubit GHZ statevector benchmark
- Press **`6`** : Run full 45-point H₂ VQE PES sweep
- Press **`9`** : Commit & Push updates directly to GitHub

### Direct 1-Click Test Runner
Double-click [`run_tests.bat`](run_tests.bat) to execute all 17 unit tests immediately.

### Google Colab Free T4 GPU Runners
- **Day 1 Quantum-Neuromorphic:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arunjyotisarmarsece24-jpg/deep-compute-lab/blob/main/day1/gpu-quantum-sim/notebooks/colab_quickstart.ipynb)
- **CORTEX-AMS45 45nm Neuromorphic Co-Design:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arunjyotisarmarsece24-jpg/deep-compute-lab/blob/main/cortex-ams45/sw/CORTEX_AMS45_Colab_T4_Neuromorphic.ipynb)

---

## 🧠 45nm Analog-Mixed-Signal Neuromorphic SoC: [`cortex-ams45`](cortex-ams45/)

| Sub-Vt OTA (PVT Corners & Noise) | DPI-LIF + MTCMOS Power Gating | Xcelium AMS STDP (`24 -> 63`) | Innovus 45nm Silicon Placement |
| :---: | :---: | :---: | :---: |
| ![OTA](cortex-ams45/docs/images/01_subvt_ota_bode_pvt.png) | ![LIF](cortex-ams45/docs/images/02_dpi_lif_mtcmos_tran.png) | ![AMS](cortex-ams45/docs/images/05_mixed_signal_ams_stdp.png) | ![Innovus](cortex-ams45/docs/images/06_innovus_floorplan_layout.png) |

---

## 📜 License

Licensed under the [Apache License, Version 2.0](LICENSE).
