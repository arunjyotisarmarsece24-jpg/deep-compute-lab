"""Online Three-Factor Reward-Modulated Spike-Timing-Dependent Plasticity (R-STDP).

Adapts neuromorphic readout synapses online without backpropagation:
    x_pre[t]  = exp(-dt/tau_pre) * x_pre[t-1] + S_pre[t]
    y_post[t] = exp(-dt/tau_post) * y_post[t-1] + S_post[t]
    e_ij[t]   = exp(-dt/tau_e) * e_ij[t-1] + A_plus * outer(S_post, x_pre) - A_minus * outer(y_post, S_pre)
    dW_ij     = eta * reward * e_ij - decay * W_ij
"""

from __future__ import annotations

from typing import List

import numpy as np


class ThreeFactorRSTDP:
    """Online Three-Factor R-STDP plastic synapse controller."""

    def __init__(
        self,
        n_pre: int = 64,
        n_post: int = 10,
        lr: float = 0.015,
        tau_pre: float = 12.0,
        tau_post: float = 12.0,
        tau_elig: float = 25.0,
        a_plus: float = 1.0,
        a_minus: float = 0.75,
        weight_decay: float = 0.002,
        w_min: float = -1.5,
        w_max: float = 1.5,
        seed: int = 42,
    ):
        self.n_pre = n_pre
        self.n_post = n_post
        self.lr = lr
        self.decay_pre = float(np.exp(-1.0 / tau_pre))
        self.decay_post = float(np.exp(-1.0 / tau_post))
        self.decay_elig = float(np.exp(-1.0 / tau_elig))
        self.a_plus = a_plus
        self.a_minus = a_minus
        self.weight_decay = weight_decay
        self.w_min = w_min
        self.w_max = w_max

        rng = np.random.default_rng(seed)
        self.weights = rng.uniform(-0.15, 0.35, size=(n_post, n_pre)).astype(np.float64)
        self.x_pre = np.zeros(n_pre, dtype=np.float64)
        self.y_post = np.zeros(n_post, dtype=np.float64)
        self.eligibility = np.zeros((n_post, n_pre), dtype=np.float64)

        self.weight_norm_history: List[float] = []
        self.reward_history: List[float] = []

    def step(
        self,
        pre_spikes: np.ndarray,
        post_spikes: np.ndarray,
        reward: float,
    ) -> np.ndarray:
        """Update pre/post traces, eligibility tensor, and synaptic weights."""
        s_pre = np.asarray(pre_spikes, dtype=np.float64).reshape(self.n_pre)
        s_post = np.asarray(post_spikes, dtype=np.float64).reshape(self.n_post)

        self.x_pre = self.decay_pre * self.x_pre + s_pre
        self.y_post = self.decay_post * self.y_post + s_post

        # Hebbian coincidence detection
        ltp = self.a_plus * np.outer(s_post, self.x_pre)
        ltd = self.a_minus * np.outer(self.y_post, s_pre)
        self.eligibility = self.decay_elig * self.eligibility + (ltp - ltd)

        # Third-factor reward modulation
        delta_w = self.lr * float(reward) * self.eligibility - self.weight_decay * self.weights
        self.weights = np.clip(self.weights + delta_w, self.w_min, self.w_max)

        self.weight_norm_history.append(float(np.linalg.norm(self.weights)))
        self.reward_history.append(float(reward))
        return self.weights

    def modulate_dispatch(self, pre_spikes: np.ndarray, qaoa_bits: np.ndarray) -> np.ndarray:
        """Combine QAOA optimal dispatch bitstring with online R-STDP reserve trim."""
        s_pre = np.asarray(pre_spikes, dtype=np.float64).reshape(self.n_pre)
        bits = np.asarray(qaoa_bits, dtype=np.float64)
        # Modulate only QAOA-committed units without overriding shut-off bottlenecks
        trim = 0.12 * np.tanh(self.weights @ s_pre / max(1.0, np.sqrt(self.n_pre)))
        return np.clip(bits * (1.0 + trim), 0.0, 1.0)
