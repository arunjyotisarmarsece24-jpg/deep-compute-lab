"""Hardware-Adaptive NVIDIA CUDA & Matrix Product State (MPS) Quantum Engine.

Implements:
  1. VRAM / Host RAM OOM Safety Guard (compatible with Day 1 memory_estimator).
  2. Vectorized PyTorch Statevector Simulator up to 20+ qubits on NVIDIA RTX 4050 CUDA
     with CUDA Event hardware kernel timing and effective memory bandwidth telemetry.
  3. Tensor-Network Matrix Product State (MPS) simulator with SVD bond truncation
     scaling to 40+ qubits for shallow entangling circuits.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass
class MemoryGuardStatus:
    n_qubits: int
    required_mib: float
    available_mib: float
    device_name: str
    fits: bool
    message: str


@dataclass
class CUDABenchmarkPoint:
    n_qubits: int
    hilbert_dim: int
    state_mib: float
    cpu_ms: float
    gpu_ms: Optional[float]
    speedup: Optional[float]
    gpu_bandwidth_gbps: Optional[float]
    mps_40q_ms: Optional[float] = None


def check_vram_guard(
    n_qubits: int,
    prefer_cuda: bool = True,
    dtype: torch.dtype = torch.complex64,
    safety_margin: float = 0.80,
) -> MemoryGuardStatus:
    """Protect GPU VRAM / Host RAM against exponential 2^n statevector OOM crashes."""
    bytes_per_amp = 8 if dtype == torch.complex64 else 16
    req_bytes = (1 << n_qubits) * bytes_per_amp
    req_mib = req_bytes / (1024.0 ** 2)

    if prefer_cuda and torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        avail_mib = free_b / (1024.0 ** 2)
        dev_name = torch.cuda.get_device_name(0)
    else:
        avail_mib = 8192.0  # Conservative CPU fallback estimate
        try:
            import psutil

            avail_mib = psutil.virtual_memory().available / (1024.0 ** 2)
        except Exception:
            pass
        dev_name = "Host-CPU"

    allowed = avail_mib * safety_margin
    fits = req_mib <= allowed
    msg = (
        f"OK: {req_mib:.3f} MiB <= {allowed:.1f} MiB safe on {dev_name}"
        if fits
        else f"GUARD TRIGGERED: {req_mib:.3f} MiB exceeds {allowed:.1f} MiB safe limit on {dev_name}"
    )
    return MemoryGuardStatus(
        n_qubits=n_qubits,
        required_mib=req_mib,
        available_mib=avail_mib,
        device_name=dev_name,
        fits=fits,
        message=msg,
    )


class CudaStatevectorEngine:
    """Pure-software PyTorch statevector simulator targeting NVIDIA CUDA & CPU."""

    def __init__(
        self,
        n_qubits: int,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.complex64,
    ):
        if n_qubits < 1 or n_qubits > 26:
            raise ValueError(f"n_qubits must be in [1, 26], got {n_qubits}")
        prefer_cuda = device is None or device.type == "cuda"
        guard = check_vram_guard(n_qubits, prefer_cuda=prefer_cuda, dtype=dtype)
        if not guard.fits:
            raise MemoryError(guard.message)

        if device is not None:
            self.device = device
        elif torch.cuda.is_available() and n_qubits >= 11:
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.n_qubits = n_qubits
        self.dim = 1 << n_qubits
        self.dtype = dtype
        self.real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
        self.reset()

    def reset(self) -> torch.Tensor:
        self.state = torch.zeros(self.dim, dtype=self.dtype, device=self.device)
        self.state[0] = 1.0 + 0.0j
        return self.state

    def apply_1q(self, gate_2x2: torch.Tensor, qubit: int) -> None:
        psi_t = self.state.view([2] * self.n_qubits)
        psi_m = torch.movedim(psi_t, qubit, 0).reshape(2, -1)
        out = torch.matmul(gate_2x2.to(dtype=self.dtype, device=self.device), psi_m)
        self.state = torch.movedim(out.reshape([2] * self.n_qubits), 0, qubit).reshape(self.dim)

    def apply_2q(self, gate_4x4: torch.Tensor, q1: int, q2: int) -> None:
        perm = [q1, q2] + [i for i in range(self.n_qubits) if i not in (q1, q2)]
        inv_perm = [0] * self.n_qubits
        for idx, p in enumerate(perm):
            inv_perm[p] = idx
        psi_p = self.state.view([2] * self.n_qubits).permute(perm).reshape(4, -1)
        out = torch.matmul(gate_4x4.to(dtype=self.dtype, device=self.device), psi_p)
        self.state = out.reshape([2] * self.n_qubits).permute(inv_perm).reshape(self.dim)

    def h(self, qubit: int) -> "CudaStatevectorEngine":
        s = 1.0 / math.sqrt(2.0)
        g = torch.tensor([[s, s], [s, -s]], dtype=self.dtype, device=self.device)
        self.apply_1q(g, qubit)
        return self

    def x(self, qubit: int) -> "CudaStatevectorEngine":
        g = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=self.dtype, device=self.device)
        self.apply_1q(g, qubit)
        return self

    def y(self, qubit: int) -> "CudaStatevectorEngine":
        g = torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], dtype=self.dtype, device=self.device)
        self.apply_1q(g, qubit)
        return self

    def z(self, qubit: int) -> "CudaStatevectorEngine":
        g = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=self.dtype, device=self.device)
        self.apply_1q(g, qubit)
        return self

    def rx(self, qubit: int, theta: torch.Tensor | float) -> "CudaStatevectorEngine":
        th = torch.as_tensor(theta, dtype=self.real_dtype, device=self.device)
        c = torch.cos(0.5 * th).to(self.dtype)
        ms = (-1.0j * torch.sin(0.5 * th)).to(self.dtype)
        g = torch.stack([torch.stack([c, ms]), torch.stack([ms, c])])
        self.apply_1q(g, qubit)
        return self

    def ry(self, qubit: int, theta: torch.Tensor | float) -> "CudaStatevectorEngine":
        th = torch.as_tensor(theta, dtype=self.real_dtype, device=self.device)
        c = torch.cos(0.5 * th).to(self.dtype)
        s = torch.sin(0.5 * th).to(self.dtype)
        g = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
        self.apply_1q(g, qubit)
        return self

    def rz(self, qubit: int, theta: torch.Tensor | float) -> "CudaStatevectorEngine":
        th = torch.as_tensor(theta, dtype=self.real_dtype, device=self.device)
        ep = torch.exp(0.5j * th.to(self.dtype))
        em = torch.exp(-0.5j * th.to(self.dtype))
        z0 = torch.zeros((), dtype=self.dtype, device=self.device)
        g = torch.stack([torch.stack([em, z0]), torch.stack([z0, ep])])
        self.apply_1q(g, qubit)
        return self

    def cnot(self, control: int, target: int) -> "CudaStatevectorEngine":
        g = torch.tensor(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            dtype=self.dtype,
            device=self.device,
        )
        self.apply_2q(g, control, target)
        return self

    def rzz(self, q1: int, q2: int, theta: torch.Tensor | float) -> "CudaStatevectorEngine":
        th = torch.as_tensor(theta, dtype=self.real_dtype, device=self.device)
        ep = torch.exp(-0.5j * th.to(self.dtype))
        em = torch.exp(0.5j * th.to(self.dtype))
        g = torch.diag(torch.stack([ep, em, em, ep]))
        self.apply_2q(g, q1, q2)
        return self

    def apply_diagonal_phase(self, diag_energies: torch.Tensor, gamma: torch.Tensor | float) -> None:
        g = torch.as_tensor(gamma, dtype=self.real_dtype, device=self.device)
        phases = torch.exp(-1.0j * g.to(self.dtype) * diag_energies.to(device=self.device, dtype=self.dtype))
        self.state = self.state * phases

    def probabilities(self) -> torch.Tensor:
        return self.state.real ** 2 + self.state.imag ** 2

    def sample_shots(self, shots: int = 1024, seed: Optional[int] = None) -> Dict[str, int]:
        probs = self.probabilities().detach().cpu().numpy().astype(np.float64)
        probs = np.maximum(probs, 0.0)
        probs /= np.sum(probs)
        rng = np.random.default_rng(seed)
        indices = rng.choice(self.dim, size=shots, p=probs)
        counts: Dict[str, int] = {}
        for idx in indices:
            b = format(int(idx), f"0{self.n_qubits}b")
            counts[b] = counts.get(b, 0) + 1
        return counts


class MPSQuantumEngine:
    """Matrix Product State (MPS) Tensor-Network simulator for 20-50+ qubit circuits.

    Stores state as N rank-3 site tensors A[i] of shape (chi_left, 2, chi_right),
    applying nearest-neighbor two-qubit gates via SVD with max bond dimension chi_max.
    """

    def __init__(self, n_qubits: int, max_bond_dim: int = 32, dtype: torch.dtype = torch.complex64):
        if n_qubits < 2:
            raise ValueError("MPSQuantumEngine requires n_qubits >= 2")
        self.n_qubits = n_qubits
        self.max_bond_dim = max_bond_dim
        self.dtype = dtype
        self.reset()

    def reset(self) -> None:
        self.sites: List[torch.Tensor] = []
        for _ in range(self.n_qubits):
            t = torch.zeros((1, 2, 1), dtype=self.dtype)
            t[0, 0, 0] = 1.0 + 0.0j
            self.sites.append(t)

    def apply_1q(self, gate_2x2: torch.Tensor, qubit: int) -> None:
        g = gate_2x2.to(dtype=self.dtype)
        # Contract physical index (dim 1)
        self.sites[qubit] = torch.einsum("pq,lqr->lpr", g, self.sites[qubit])

    def h(self, qubit: int) -> "MPSQuantumEngine":
        s = 1.0 / math.sqrt(2.0)
        self.apply_1q(torch.tensor([[s, s], [s, -s]], dtype=self.dtype), qubit)
        return self

    def rx(self, qubit: int, theta: float) -> "MPSQuantumEngine":
        c = math.cos(0.5 * theta)
        ms = -1.0j * math.sin(0.5 * theta)
        self.apply_1q(torch.tensor([[c, ms], [ms, c]], dtype=self.dtype), qubit)
        return self

    def apply_2q_adjacent(self, gate_4x4: torch.Tensor, q_left: int) -> float:
        """Apply 2-qubit gate on (q_left, q_left+1) and return bipartite entanglement entropy."""
        a = self.sites[q_left]      # (chi_l, 2, chi_m)
        b = self.sites[q_left + 1]  # (chi_m, 2, chi_r)
        chi_l, _, _ = a.shape
        _, _, chi_r = b.shape
        theta = torch.einsum("lpm,mqr->lpqr", a, b)
        g = gate_4x4.to(dtype=self.dtype).reshape(2, 2, 2, 2)
        theta_p = torch.einsum("abpq,lpqr->labr", g, theta).reshape(chi_l * 2, 2 * chi_r)

        u, s, vh = torch.linalg.svd(theta_p, full_matrices=False)
        k = min(self.max_bond_dim, int((s > 1e-10).sum().item()) or 1)
        u_k = u[:, :k]
        s_k = s[:k]
        vh_k = vh[:k, :]

        norm = torch.linalg.norm(s_k).clamp(min=1e-12)
        s_norm = s_k / norm
        probs = (s_norm ** 2).real
        probs = probs[probs > 1e-12]
        entropy = float((-torch.sum(probs * torch.log2(probs))).item()) if len(probs) > 0 else 0.0

        self.sites[q_left] = u_k.reshape(chi_l, 2, k)
        sv = torch.diag(s_norm.to(self.dtype)) @ vh_k
        self.sites[q_left + 1] = sv.reshape(k, 2, chi_r)
        return entropy

    def cnot_adjacent(self, control: int) -> float:
        g = torch.tensor(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            dtype=self.dtype,
        )
        return self.apply_2q_adjacent(g, control)

    def prepare_ghz(self) -> float:
        """Prepare exact n-qubit GHZ state in O(n) MPS operations (works for 40+ qubits!)."""
        self.reset()
        self.h(0)
        ent = 0.0
        for q in range(self.n_qubits - 1):
            ent = self.cnot_adjacent(q)
        return ent

    def max_bond_dimension(self) -> int:
        return max(int(s.shape[2]) for s in self.sites)

    def estimate_ghz_fidelity_stats(self) -> Dict[str, float]:
        """Compute exact amplitude of |0...0> and |1...1> via MPS contraction."""
        v0 = torch.ones((1, 1), dtype=self.dtype)
        v1 = torch.ones((1, 1), dtype=self.dtype)
        for s in self.sites:
            v0 = v0 @ s[:, 0, :]
            v1 = v1 @ s[:, 1, :]
        p0 = float((abs(v0.item()) ** 2))
        p1 = float((abs(v1.item()) ** 2))
        return {"p_all_zeros": p0, "p_all_ones": p1, "ghz_fidelity": p0 + p1}


def _run_entangling_workload(n_qubits: int, device: torch.device, n_layers: int = 3) -> Tuple[float, float]:
    """Run an n-qubit entangling variational circuit and return (elapsed_ms, bytes_touched)."""
    sim = CudaStatevectorEngine(n_qubits=n_qubits, device=device, dtype=torch.complex64)
    # Build gates once to measure clean kernel execution
    s = 1.0 / math.sqrt(2.0)
    h_gate = torch.tensor([[s, s], [s, -s]], dtype=torch.complex64, device=device)
    rx_gate = torch.tensor(
        [[math.cos(0.35), -1j * math.sin(0.35)], [-1j * math.sin(0.35), math.cos(0.35)]],
        dtype=torch.complex64,
        device=device,
    )
    cnot_gate = torch.tensor(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=torch.complex64,
        device=device,
    )

    def _circuit() -> None:
        sim.reset()
        for q in range(n_qubits):
            sim.apply_1q(h_gate, q)
        for _ in range(n_layers):
            for q in range(0, n_qubits - 1, 2):
                sim.apply_2q(cnot_gate, q, q + 1)
            for q in range(n_qubits):
                sim.apply_1q(rx_gate, q)

    # Warmup
    _circuit()
    if device.type == "cuda":
        torch.cuda.synchronize()
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        _circuit()
        ev_end.record()
        torch.cuda.synchronize()
        elapsed_ms = float(ev_start.elapsed_time(ev_end))
    else:
        t0 = time.perf_counter()
        _circuit()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Each 1q/2q gate reads + writes all 2^n amplitudes (complex64 = 8 B)
    n_1q = n_qubits + n_layers * n_qubits
    n_2q = n_layers * (n_qubits // 2)
    bytes_moved = (n_1q + n_2q) * (1 << n_qubits) * 8 * 2
    return elapsed_ms, float(bytes_moved)


def benchmark_cuda_vs_cpu(
    qubit_counts: Sequence[int] = (10, 12, 14, 16, 18, 20),
    mps_qubits: int = 40,
) -> List[CUDABenchmarkPoint]:
    """Benchmark NVIDIA RTX 4050 CUDA vs CPU across 10-20 qubits + 40-qubit MPS."""
    has_cuda = torch.cuda.is_available()
    results: List[CUDABenchmarkPoint] = []
    for n in qubit_counts:
        cpu_ms, bytes_moved = _run_entangling_workload(n, torch.device("cpu"), n_layers=3)
        gpu_ms: Optional[float] = None
        speedup: Optional[float] = None
        bw_gbps: Optional[float] = None
        if has_cuda:
            guard = check_vram_guard(n, prefer_cuda=True, dtype=torch.complex64)
            if guard.fits:
                gpu_ms, _ = _run_entangling_workload(n, torch.device("cuda"), n_layers=3)
                speedup = cpu_ms / max(gpu_ms, 1e-4)
                bw_gbps = (bytes_moved / 1e9) / max(gpu_ms / 1000.0, 1e-6)
        state_mib = ((1 << n) * 8) / (1024.0 ** 2)
        results.append(
            CUDABenchmarkPoint(
                n_qubits=n,
                hilbert_dim=1 << n,
                state_mib=state_mib,
                cpu_ms=cpu_ms,
                gpu_ms=gpu_ms,
                speedup=speedup,
                gpu_bandwidth_gbps=bw_gbps,
            )
        )

    # Run 40-qubit MPS tensor network verification on the final point
    t0 = time.perf_counter()
    mps = MPSQuantumEngine(n_qubits=mps_qubits, max_bond_dim=16)
    mps.prepare_ghz()
    mps_ms = (time.perf_counter() - t0) * 1000.0
    if results:
        results[-1].mps_40q_ms = mps_ms
    return results
