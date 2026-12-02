"""
Deep Compute Lab Day 04: High-Bond-Dimension Matrix Product State (MPS)
& Imaginary-Time TEBD Tensor Network Simulator (PyTorch CUDA / CPU).

Avoids the exponential 2^N statevector VRAM wall (2^50 ~ 18 PB) by factorizing
N-qubit quantum states into rank-3 MPS site tensors of bounded bond dimension chi:
  |psi> = sum_{s_0..s_{N-1}} A^[0]_{s0} A^[1]_{s1} ... A^[N-1]_{s_{N-1}} |s_0..s_{N-1}>

Features:
  - Arbitrary 1-qubit & 2-qubit gates (with automatic SWAP routing for non-local gates)
  - Exact SVD bond truncation (chi_max & singular-value cutoff) with cumulative error tracking
  - Exact canonical QR+SVD bipartite von Neumann entanglement entropy S(rho_A) at any bond
  - Independent Exact Statevector Reference Simulator (for N <= 16 fidelity verification)
  - 2nd-order Suzuki-Trotter Imaginary-Time TEBD for 50-qubit TFIM ground states
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def get_device(prefer_cuda: bool = True, bond_dim: int = 32) -> torch.device:
    # For small bond dimensions (chi <= 64), CPU L1/L2 BLAS avoids CUDA kernel launch & PCIe sync overhead;
    # for large dense statevectors or high-chi contractions (chi > 64), use RTX CUDA.
    if prefer_cuda and bond_dim > 64 and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def gate_h(device: torch.device, dtype: torch.dtype = torch.complex128) -> torch.Tensor:
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return torch.tensor([[inv_sqrt2, inv_sqrt2], [inv_sqrt2, -inv_sqrt2]], dtype=dtype, device=device)


def gate_x(device: torch.device, dtype: torch.dtype = torch.complex128) -> torch.Tensor:
    return torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=dtype, device=device)


def gate_z(device: torch.device, dtype: torch.dtype = torch.complex128) -> torch.Tensor:
    return torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=dtype, device=device)


def gate_rx(theta: float, device: torch.device, dtype: torch.dtype = torch.complex128) -> torch.Tensor:
    c = math.cos(theta / 2.0)
    s = -1j * math.sin(theta / 2.0)
    return torch.tensor([[c, s], [s, c]], dtype=dtype, device=device)


def gate_ry(theta: float, device: torch.device, dtype: torch.dtype = torch.complex128) -> torch.Tensor:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return torch.tensor([[c, -s], [s, c]], dtype=dtype, device=device)


def gate_rz(theta: float, device: torch.device, dtype: torch.dtype = torch.complex128) -> torch.Tensor:
    e_neg = complex(math.cos(theta / 2.0), -math.sin(theta / 2.0))
    e_pos = complex(math.cos(theta / 2.0), math.sin(theta / 2.0))
    return torch.tensor([[e_neg, 0.0], [0.0, e_pos]], dtype=dtype, device=device)


def gate_cnot(device: torch.device, dtype: torch.dtype = torch.complex128) -> torch.Tensor:
    return torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=dtype,
        device=device,
    )


def gate_swap(device: torch.device, dtype: torch.dtype = torch.complex128) -> torch.Tensor:
    return torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=dtype,
        device=device,
    )


class MatrixProductState:
    """Bounded-bond-dimension MPS quantum simulator with SVD truncation tracking."""

    def __init__(
        self,
        num_qubits: int,
        max_bond_dim: int = 32,
        sv_cutoff: float = 1e-12,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.complex128,
    ) -> None:
        if num_qubits < 2:
            raise ValueError("num_qubits must be >= 2")
        self.n = num_qubits
        self.max_bond_dim = max_bond_dim
        self.sv_cutoff = sv_cutoff
        self.device = device or get_device(prefer_cuda=True, bond_dim=max_bond_dim)
        self.dtype = dtype

        # Initialize |00...0> product state: each tensor has shape (1, 2, 1)
        self.tensors: List[torch.Tensor] = []
        for _ in range(num_qubits):
            t = torch.zeros((1, 2, 1), dtype=self.dtype, device=self.device)
            t[0, 0, 0] = 1.0 + 0.0j
            self.tensors.append(t)

        self.cumulative_trunc_error: float = 0.0
        self.svd_steps: int = 0

    @property
    def bond_dims(self) -> List[int]:
        return [int(self.tensors[i].shape[2]) for i in range(self.n - 1)]

    def apply_1q(self, gate: torch.Tensor, q: int) -> None:
        """Apply a 2x2 single-qubit operator on site q (exact, O(chi^2))."""
        g = gate.to(device=self.device, dtype=self.dtype)
        # tensors[q]: (l, s, r) -> contract s with g[s', s]
        self.tensors[q] = torch.einsum("ps,lsr->lpr", g, self.tensors[q])

    def apply_2q_adjacent(self, gate_4x4: torch.Tensor, q: int, normalize: bool = False) -> float:
        """Apply a 4x4 two-qubit operator on (q, q+1) via SVD truncation."""
        if not (0 <= q < self.n - 1):
            raise ValueError(f"Adjacent pair ({q}, {q+1}) out of range")

        A = self.tensors[q]      # (l, 2, m)
        B = self.tensors[q + 1]  # (m, 2, r)
        l_dim, _, _ = A.shape
        _, _, r_dim = B.shape

        U_gate = gate_4x4.to(device=self.device, dtype=self.dtype).reshape(2, 2, 2, 2)
        # Contract A[l, s1, m] * B[m, s2, r] -> theta[l, s1, s2, r]
        theta = torch.einsum("lam,mbr->labr", A, B)
        # Apply U_gate[p1, p2, s1, s2] -> theta_out[l, p1, p2, r]
        theta = torch.einsum("pqab,labr->lpqr", U_gate, theta)

        mat = theta.reshape(l_dim * 2, 2 * r_dim)
        # cuSOLVER small-matrix SVD has high launch overhead; run small SVDs on CPU when faster
        if mat.is_cuda and max(mat.shape) <= 128:
            U_c, S_c, Vh_c = torch.linalg.svd(mat.cpu(), full_matrices=False)
            U_svd, S, Vh = U_c.to(self.device), S_c.to(self.device), Vh_c.to(self.device)
        else:
            U_svd, S, Vh = torch.linalg.svd(mat, full_matrices=False)

        total_sq = float(torch.sum(S * S).item())
        if total_sq == 0.0:
            total_sq = 1.0

        keep_mask = S > self.sv_cutoff
        k_nz = int(torch.sum(keep_mask).item())
        k = max(1, min(self.max_bond_dim, k_nz))

        kept_sq = float(torch.sum(S[:k] * S[:k]).item())
        step_err = max(0.0, 1.0 - kept_sq / total_sq)
        self.cumulative_trunc_error += step_err
        self.svd_steps += 1

        S_keep = S[:k]
        if normalize:
            norm_s = torch.linalg.norm(S_keep)
            if norm_s > 0:
                S_keep = S_keep / norm_s
        elif step_err > 0.0:
            # Preserve Frobenius norm of theta across SVD truncation for unitary gates
            norm_s = torch.linalg.norm(S_keep)
            if norm_s > 0:
                S_keep = S_keep * (math.sqrt(total_sq) / norm_s)

        sqrt_s = torch.sqrt(S_keep).to(dtype=self.dtype)
        A_new = (U_svd[:, :k] * sqrt_s.unsqueeze(0)).reshape(l_dim, 2, k)
        B_new = (sqrt_s.unsqueeze(1) * Vh[:k, :]).reshape(k, 2, r_dim)
        self.tensors[q] = A_new
        self.tensors[q + 1] = B_new
        return step_err

    def apply_2q(self, gate_4x4: torch.Tensor, q1: int, q2: int) -> None:
        """Apply arbitrary 2-qubit gate on (q1, q2) using SWAP routing if non-adjacent."""
        if q1 == q2:
            raise ValueError("q1 and q2 must be distinct")
        if abs(q1 - q2) == 1:
            if q1 < q2:
                self.apply_2q_adjacent(gate_4x4, q1)
            else:
                swap = gate_swap(self.device, self.dtype)
                self.apply_2q_adjacent(swap @ gate_4x4.to(self.device, self.dtype) @ swap, q2)
            return

        swap = gate_swap(self.device, self.dtype)
        flipped = q1 > q2
        lo, hi = (q2, q1) if flipped else (q1, q2)
        # Swap lo upward to hi - 1
        for pos in range(lo, hi - 1):
            self.apply_2q_adjacent(swap, pos)

        g = gate_4x4.to(self.device, self.dtype)
        if flipped:
            g = swap @ g @ swap
        self.apply_2q_adjacent(g, hi - 1)

        # Un-swap back down
        for pos in range(hi - 2, lo - 1, -1):
            self.apply_2q_adjacent(swap, pos)

    def normalize(self) -> None:
        """Left-to-right QR canonicalization normalizing global state norm to 1."""
        for i in range(self.n - 1):
            A = self.tensors[i]
            l_dim, _, r_dim = A.shape
            Q, R = torch.linalg.qr(A.reshape(l_dim * 2, r_dim), mode="reduced")
            new_r = Q.shape[1]
            self.tensors[i] = Q.reshape(l_dim, 2, new_r)
            self.tensors[i + 1] = torch.einsum("ij,jsr->isr", R, self.tensors[i + 1])

        last = self.tensors[-1]
        nrm = torch.linalg.norm(last)
        if nrm > 0:
            self.tensors[-1] = last / nrm

    def entanglement_entropy(self, cut_bond: int) -> float:
        """Exact bipartite von Neumann entropy S(rho_A) across bond (cut_bond, cut_bond+1)."""
        if not (0 <= cut_bond < self.n - 1):
            raise ValueError("cut_bond out of range")

        # Work on shallow clones so state tensors stay consistent
        work = [t.clone() for t in self.tensors]

        # Left-canonicalize 0 .. cut_bond - 1
        for i in range(cut_bond):
            l_d, _, r_d = work[i].shape
            Q, R = torch.linalg.qr(work[i].reshape(l_d * 2, r_d), mode="reduced")
            work[i] = Q.reshape(l_d, 2, Q.shape[1])
            work[i + 1] = torch.einsum("ij,jsr->isr", R, work[i + 1])

        # Right-canonicalize n-1 .. cut_bond + 2
        for i in range(self.n - 1, cut_bond + 1, -1):
            l_d, _, r_d = work[i].shape
            Q, R = torch.linalg.qr(work[i].reshape(l_d, 2 * r_d).T, mode="reduced")
            work[i] = Q.T.reshape(Q.shape[1], 2, r_d)
            work[i - 1] = torch.einsum("lsr,rj->lsj", work[i - 1], R.T)

        # Contract bond (cut_bond, cut_bond+1) and run SVD for exact Schmidt values
        A = work[cut_bond]
        B = work[cut_bond + 1]
        theta = torch.einsum("lam,mbr->labr", A, B).reshape(A.shape[0] * 2, 2 * B.shape[2])
        S = torch.linalg.svdvals(theta)
        norm_s = torch.linalg.norm(S)
        if norm_s == 0:
            return 0.0
        probs = (S / norm_s) ** 2
        probs = probs[probs > 1e-15]
        return float(-torch.sum(probs * torch.log2(probs)).item())

    def expectation_1q(self, op: torch.Tensor, q: int) -> float:
        """Exact single-site expectation <psi| O_q |psi> / <psi|psi> in O(N * chi^3)."""
        op_dev = op.to(device=self.device, dtype=self.dtype)
        env = torch.ones((1, 1), dtype=self.dtype, device=self.device)
        env_n = torch.ones((1, 1), dtype=self.dtype, device=self.device)
        for i in range(self.n):
            A = self.tensors[i]
            env_n = torch.einsum("ab,asr,bsp->rp", env_n, A.conj(), A)
            if i == q:
                A_op = torch.einsum("ps,lsr->lpr", op_dev, A)
                env = torch.einsum("ab,asr,bsp->rp", env, A.conj(), A_op)
            else:
                env = torch.einsum("ab,asr,bsp->rp", env, A.conj(), A)
        denom = max(float(env_n[0, 0].real.item()), 1e-30)
        return float(env[0, 0].real.item()) / denom

    def expectation_2q_zz(self, q1: int, q2: int) -> float:
        """Exact two-site <psi| Z_{q1} Z_{q2} |psi> / <psi|psi> for any N (even N=100)."""
        Z = gate_z(self.device, self.dtype)
        env = torch.ones((1, 1), dtype=self.dtype, device=self.device)
        env_n = torch.ones((1, 1), dtype=self.dtype, device=self.device)
        for i in range(self.n):
            A = self.tensors[i]
            env_n = torch.einsum("ab,asr,bsp->rp", env_n, A.conj(), A)
            if i == q1 or i == q2:
                A_op = torch.einsum("ps,lsr->lpr", Z, A)
                env = torch.einsum("ab,asr,bsp->rp", env, A.conj(), A_op)
            else:
                env = torch.einsum("ab,asr,bsp->rp", env, A.conj(), A)
        denom = max(float(env_n[0, 0].real.item()), 1e-30)
        return float(env[0, 0].real.item()) / denom

    def to_statevector(self) -> torch.Tensor:
        """Contract full MPS into 2^N vector (only for small N <= 16 cross-verification)."""
        if self.n > 18:
            raise ValueError("Refusing to expand MPS to 2^N statevector for N > 18")
        psi = self.tensors[0]  # (1, 2, r)
        for i in range(1, self.n):
            psi = torch.einsum("...r,rsq->...sq", psi, self.tensors[i])
        return psi.reshape(-1)


class ExactStatevectorRef:
    """Independent 2^N dense statevector simulator used solely to verify MPS fidelity."""

    def __init__(self, num_qubits: int, device: Optional[torch.device] = None) -> None:
        self.n = num_qubits
        self.device = device or get_device(prefer_cuda=True, bond_dim=max_bond_dim)
        self.dtype = torch.complex128
        self.state = torch.zeros(1 << num_qubits, dtype=self.dtype, device=self.device)
        self.state[0] = 1.0 + 0.0j

    def apply_1q(self, gate: torch.Tensor, q: int) -> None:
        g = gate.to(self.device, self.dtype)
        psi = self.state.reshape([2] * self.n)
        psi = torch.movedim(psi, q, 0)
        rest = psi.shape[1:]
        psi = (g @ psi.reshape(2, -1)).reshape((2,) + rest)
        self.state = torch.movedim(psi, 0, q).reshape(-1)

    def apply_2q(self, gate_4x4: torch.Tensor, q1: int, q2: int) -> None:
        g = gate_4x4.to(self.device, self.dtype)
        psi = self.state.reshape([2] * self.n)
        axes = [q1, q2] + [i for i in range(self.n) if i not in (q1, q2)]
        inv = np.argsort(axes).tolist()
        psi_perm = psi.permute(axes)
        rest = psi_perm.shape[2:]
        psi_perm = (g @ psi_perm.reshape(4, -1)).reshape((2, 2) + rest)
        self.state = psi_perm.permute(inv).reshape(-1)


def exact_tfim_thermodynamic_energy_per_site(J: float, h: float) -> float:
    """Exact Onsager/Pfeuty 1D Transverse-Field Ising Model E_0/N in thermodynamic limit."""
    k = np.linspace(-np.pi, np.pi, 4096, endpoint=False)
    disp = np.sqrt(J ** 2 + h ** 2 + 2.0 * J * h * np.cos(k))
    return float(-np.mean(disp))


def run_tfim_tebd_50q(
    num_qubits: int = 50,
    J: float = 1.0,
    h: float = 0.5,
    max_bond_dim: int = 32,
    steps: int = 40,
    dtau: float = 0.08,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """2nd-order Suzuki-Trotter Imaginary-Time TEBD for 1D TFIM ground state."""
    dev = device or get_device(prefer_cuda=True, bond_dim=max_bond_dim)
    mps = MatrixProductState(num_qubits=num_qubits, max_bond_dim=max_bond_dim, device=dev)

    # Start in |+>^N product state
    H_gate = gate_h(dev)
    for q in range(num_qubits):
        mps.apply_1q(H_gate, q)

    # Single-site transverse-field operator exp(+dtau/2 * h * X)
    X_np = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    ZZ_np = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)

    # Two-site ZZ gate: exp(+dtau * J * Z_i Z_{i+1})
    zz_vals = np.exp(dtau * J * np.diag(ZZ_np))
    U_zz = torch.tensor(np.diag(zz_vals), dtype=torch.complex128, device=dev)

    # Half-step field gate: cosh(dtau*h/2)*I + sinh(dtau*h/2)*X
    ch = math.cosh(0.5 * dtau * h)
    sh = math.sinh(0.5 * dtau * h)
    U_x_half = torch.tensor(ch * np.eye(2) + sh * X_np, dtype=torch.complex128, device=dev)

    X_op = gate_x(dev)
    energies_per_site: List[float] = []

    for _ in range(steps):
        for q in range(num_qubits):
            mps.apply_1q(U_x_half, q)
        for q in range(0, num_qubits - 1, 2):
            mps.apply_2q_adjacent(U_zz, q, normalize=True)
        for q in range(1, num_qubits - 1, 2):
            mps.apply_2q_adjacent(U_zz, q, normalize=True)
        for q in range(num_qubits):
            mps.apply_1q(U_x_half, q)
        mps.normalize()

    # Measure total TFIM Hamiltonian expectation <H> = -J sum Z_i Z_{i+1} - h sum X_i
    zz_sum = sum(mps.expectation_2q_zz(q, q + 1) for q in range(num_qubits - 1))
    x_sum = sum(mps.expectation_1q(X_op, q) for q in range(num_qubits))
    total_e = -J * zz_sum - h * x_sum
    e_per_site = total_e / num_qubits
    energies_per_site.append(e_per_site)

    # Mid-chain entanglement entropy & bond dims
    mid_entropy = mps.entanglement_entropy(num_qubits // 2 - 1)
    exact_inf = exact_tfim_thermodynamic_energy_per_site(J, h)
    return {
        "num_qubits": num_qubits,
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
        "max_bond_dim_used": max(mps.bond_dims),
        "tebd_energy_per_site": e_per_site,
        "exact_thermodynamic_e_per_site": exact_inf,
        "midchain_entropy_bits": mid_entropy,
        "cumulative_trunc_error": mps.cumulative_trunc_error,
    }
