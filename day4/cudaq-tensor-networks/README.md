# Deep Compute Lab — Day 04: High-Bond-Dimension MPS & 50-Qubit TEBD

- **Date:** 2026-12-02
- **Directory:** `day4/cudaq-tensor-networks`
- **Hardware:** PyTorch CUDA (NVIDIA RTX 4050) + CPU fallback

## Engineering Milestones

1. **Canonical Matrix Product State (`mps_engine.py`):**
   - Arbitrary 1-qubit and non-adjacent 2-qubit gates (automatic SWAP routing)
   - SVD bond truncation ($\chi_{\max}$, singular-value cutoff) with cumulative truncation error $\sum \epsilon^2$
   - Exact canonical QR+SVD bipartite von Neumann entanglement entropy $S(\rho_A) = -\sum_i s_i^2 \log_2 s_i^2$
2. **Exact Statevector Cross-Verification (12 Qubits):**
   - Demonstrates Area-Law brickwork saturation at low $\chi$ vs the Volume-Law entanglement cliff against an independent $2^N$ statevector reference simulator.
3. **50-Qubit GHZ & 1D Transverse-Field Ising Model (TEBD):**
   - Breaks the 27-qubit statevector VRAM limit ($2^{50} \approx 1.13 \times 10^{15}$ amplitudes) via 2nd-order Suzuki-Trotter imaginary-time TEBD and checks ground energy per site against the exact Onsager/Pfeuty thermodynamic limit.

## Run & Verify

```powershell
cd day4/cudaq-tensor-networks
python run_day4.py
python web_dashboard/app.py   # Open http://127.0.0.1:5052
python -m pytest -v
```
