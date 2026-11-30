# CORTEX-AMS45 // MIT Postdoc & NVIDIA Hardware Research Interview Deep Dive

This document prepares you to defend **every architectural, physical, circuit-level, and mixed-signal verification decision** in **CORTEX-AMS45** at an MIT postdoc, NVIDIA Research / Silicon Architecture, or top mixed-signal ASIC interview.

---

## 1. System-Level Partitioning: Why Analog Sub-Threshold + Digital AER/STDP?

**Interview Question:** *"Why not implement the entire spiking neural network digitally (like TrueNorth/Loihi), or purely in analog?"*

- **Sub-threshold Analog Front-End (`subvt_neural_ota.scs`, `dpi_lif_neuron.scs`, `gm_c_synapse_filter.scs`)**:
  - In weak inversion ($|V_{GS}| < |V_{TH}|$), MOSFET drain current follows $I_D = I_0 e^{\kappa V_{GS}/U_T}(1 - e^{-V_{DS}/U_T})$.
  - Transconductance efficiency reaches its physical thermal limit $g_m / I_D = \kappa / U_T \approx 31.4\text{ V}^{-1}$ in our 45nm `gpdk045` OTA (at $V_{DD} = 0.80\text{ V}$, $|V_{GS}| = 0.270\text{ V}$ vs $|V_{TH}| = 0.360\text{ V}$).
  - The **Differential-Pair Integrator (DPI)** natively computes log-domain exponential synaptic decay $\tau \frac{dI_{syn}}{dt} + I_{syn} = f(I_{in})$ using 5 transistors and a $150\text{ fF}$ capacitor instead of multi-bit digital multipliers and SRAM state buffers.
- **Digital Event-Driven Back-End (`aer_arbiter_router.v`, `stdp_plasticity_engine.v`, `spi_idac_controller.v`)**:
  - Long-range analog spike wires suffer RC attenuation, crosstalk, and $V_{TH}$ mismatch. Converting analog spikes into **4-phase Address-Event Representation (AER)** packets yields noise-immune, time-multiplexed digital routing.
  - Analog floating-gate or capacitor-based synaptic weights leak over seconds; storing 6-bit weights digitally inside `stdp_plasticity_engine.v` and translating them via the **6-bit Current-Steering IDAC (`synapse_idac_6bit.scs`)** gives non-volatile retention while preserving analog synaptic dynamics.

---

## 2. Sub-Threshold OTA Stability, Noise & PVT Corners (`subvt_neural_ota.scs`)

**Interview Question:** *"How did you achieve $>60^\circ$ phase margin and low $1/f$ noise at $0.8\text{ V}$ in 45nm CMOS?"*

1. **Flicker ($1/f$) Noise Suppression**:
   - Input-referred $1/f$ noise PSD scales as $\overline{v_n^2} \propto \frac{K_f}{C_{ox} W L f}$.
   - We used a **multi-finger PMOS input differential pair** (`w=4u, l=500n, m=6` $\Rightarrow W_{eff}=24\text{ }\mu\text{m}, L=0.5\text{ }\mu\text{m}$, $W \cdot L = 12\text{ }\mu\text{m}^2$) in an isolated N-well to avoid body effect and minimize $1/f$ noise (PMOS typically exhibits lower $K_f$ in standard CMOS due to buried-channel/interface trap physics).
2. **Miller Compensation with Nulling Resistor**:
   - Two-stage topology introduces a dominant pole at the Stage-1 output ($n2$) and a non-dominant pole at $v_{out}$, plus a Right-Half-Plane (RHP) zero at $\omega_z = +g_{m2}/C_c$ from feedforward through $C_c$.
   - Inserting poly nulling resistor $R_z = 18\text{ k}\Omega$ in series with $C_c = 800\text{ fF}$ shifts the zero to $\omega_z = \frac{1}{C_c(1/g_{m2} - R_z)}$ (into the Left Half Plane or to infinity), maintaining **$\text{PM} > 74^\circ$ across all PVT corners** (`tt` $27^\circ\text{C}/0.80\text{V}$, `ff` $-20^\circ\text{C}/0.88\text{V}$, `ss` $+85^\circ\text{C}/0.72\text{V}$).
3. **Sub-Threshold PVT Sensitivity Trade-Off**:
   - Because $I_D$ varies exponentially with $V_{TH}$ and $T$ in weak inversion, bias networks should use **constant-$g_m$ / PTAT current references** so $g_m = I_D / (n U_T)$ remains stable across temperature—reflected by our UGBW spanning $1.56\text{ MHz}$ (`ss`, $+85^\circ\text{C}$) to $2.64\text{ MHz}$ (`ff`, $-20^\circ\text{C}$) with virtually invariant phase margin ($74.0^\circ\text{–}74.3^\circ$).

---

## 3. MTCMOS Power Gating & Mixed-Signal Verification (`dpi_lif_neuron.scs` & `cortex_ams_top_tb.vams`)

**Interview Question:** *"How do you prevent false STDP updates at an asynchronous analog-digital boundary, and how do you verify it?"*

- **2-Stage Metastability Synchronizer + Edge Detector**:
  - In `aer_arbiter_router.v` and `stdp_plasticity_engine.v`, both `spk_in` (post-synaptic analog comparator output) and `pre_spk` pass through edge-detection registers (`pre_spk & ~pre_spk_d`). Without edge detection, a $30\text{ ns}$ analog pulse at $100\text{ MHz}$ triggers 3 consecutive LTD updates per single biological spike—an exact bug we caught and proved during Xcelium AMS co-simulation!
- **MTCMOS Activity-Driven Power Gating**:
  - `spi_idac_controller.v` tracks network silence and asserts `ana_sleep` to cut off the **high-$V_t$ PMOS header (`g45p1hvt`)** of the analog LIF soma, dropping standby power to tens of nanowatts while waking up in nanoseconds on the next incoming spike.
- **Config-View & Multi-Abstraction AMS Flow**:
  - Behavioral Verilog-A models (`dpi_lif_neuron.va`, `synapse_idac_6bit.va`) allow full-chip closed-loop Xcelium AMS (`xrun -ams`) verification in seconds, while transistor-level `gpdk045` Spectre netlists verify exact BSIM4 noise, sub-threshold $g_m/I_D$, PSS/Pnoise, and PVT corners.

---

## 4. Layout-Aware Matching (`virtuoso_oa` & `build_virtuoso_oa.il`)

**Interview Question:** *"Why does sub-threshold analog require common-centroid and interdigitated layout?"*

- In weak inversion, threshold mismatch $\sigma(\Delta V_{TH}) = A_{VT} / \sqrt{W L}$ translates **exponentially** into drain current mismatch: $\frac{\sigma(I_D)}{I_D} = \frac{g_m}{I_D} \sigma(\Delta V_{TH}) \approx 31.4 \times \sigma(\Delta V_{TH})$.
- Therefore, `build_virtuoso_oa.il` generates:
  1. **2x4 Common-Centroid Differential Pair (`subvt_neural_ota/layout`)** cancelling linear process, STI stress, and thermal gradients along both $X$ and $Y$.
  2. **2x2 Interdigitated MIM Capacitor Array (`mimcap_interdigitated/layout`)** preserving exact capacitor ratio matching for $g_m\text{-}C$ filter pole/Q accuracy ($f_c \propto g_m / C$).

---

## 5. Single-FPGA Hardware-in-the-Loop (HIL) Strategy

**Interview Question:** *"How can you demonstrate a mixed-signal neuromorphic ASIC with only one FPGA on your desk?"*

- `cortex_ams45_fpga_top.v` runs the **exact same synthesizable RTL** (`cortex_ams45_digital_top.v`) paired with a switch-selectable **Fixed-Point DPI-LIF Shadow Emulator (`digital_lif_emulator.v`)** (`sw[2]=0`), while still exposing the physical **SPI DAC (`spi_cs_n/sclk/mosi`), 6-bit parallel IDAC header (`pmod_idac[5:0]`), MTCMOS `ana_sleep`, and external comparator input (`ext_ana_spk`)** on Pmod headers (`sw[2]=1`) for external discrete/PCB analog testing!
