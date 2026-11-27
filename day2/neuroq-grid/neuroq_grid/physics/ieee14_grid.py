"""IEEE 14-Bus Nonlinear Swing-Equation Power Grid & Cascading Blackout Simulator.

Models an interconnected 14-bus transmission network (per-unit 100 MVA base, 60 Hz nominal)
with 5 generation/storage units, 20 transmission branches, renewable intermittency,
hyperscaler AI data-center step-load surges, and thermal cascading line trips.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np


# Standard IEEE 14-Bus Topology: (from_bus, to_bus, reactance_pu, thermal_limit_pu)
# Bus indices are 0-based (0..13 corresponding to IEEE buses 1..14).
IEEE14_BRANCHES: List[Tuple[int, int, float, float]] = [
    (0, 1, 0.05917, 1.85),   # 1-2
    (0, 4, 0.22304, 1.15),   # 1-5
    (1, 2, 0.19797, 1.10),   # 2-3
    (1, 3, 0.17632, 1.05),   # 2-4
    (1, 4, 0.17388, 1.05),   # 2-5
    (2, 3, 0.17103, 0.95),   # 3-4
    (3, 4, 0.04211, 1.25),   # 4-5
    (3, 6, 0.20912, 0.95),   # 4-7
    (3, 8, 0.55618, 0.70),   # 4-9
    (4, 5, 0.25202, 0.95),   # 5-6
    (5, 10, 0.19890, 0.75),  # 6-11
    (5, 11, 0.25581, 0.65),  # 6-12
    (5, 12, 0.13027, 0.85),  # 6-13
    (6, 7, 0.17615, 0.95),   # 7-8
    (6, 8, 0.11001, 1.05),   # 7-9
    (8, 9, 0.08450, 0.80),   # 9-10
    (8, 13, 0.27038, 0.78),  # 9-14
    (9, 10, 0.19207, 0.65),  # 10-11
    (11, 12, 0.19988, 0.60), # 12-13
    (12, 13, 0.34802, 0.72), # 13-14
]

# Bus metadata: inertia M_i (s), damping D_i (pu), base mechanical/load power P_base (pu, +gen / -load),
# carbon_intensity (kg CO2 / MWh-eq), bus_type
IEEE14_BUSES: List[Dict[str, object]] = [
    {"id": 0, "name": "Bus-01 HydroSlack", "M": 5.5, "D": 1.6, "P_base": 0.90, "carbon": 0.02, "type": "gen"},
    {"id": 1, "name": "Bus-02 GasPeaker", "M": 4.2, "D": 1.3, "P_base": 0.45, "carbon": 0.48, "type": "gen"},
    {"id": 2, "name": "Bus-03 WindFarm",   "M": 2.4, "D": 1.1, "P_base": 0.35, "carbon": 0.01, "type": "gen"},
    {"id": 3, "name": "Bus-04 MetroLoad",  "M": 1.5, "D": 1.2, "P_base": -0.48, "carbon": 0.0, "type": "load"},
    {"id": 4, "name": "Bus-05 HubLoad",    "M": 1.5, "D": 1.2, "P_base": -0.15, "carbon": 0.0, "type": "load"},
    {"id": 5, "name": "Bus-06 SolarBESS",  "M": 2.2, "D": 1.1, "P_base": 0.42, "carbon": 0.03, "type": "gen"},
    {"id": 6, "name": "Bus-07 SubStation", "M": 1.2, "D": 0.9, "P_base": 0.00, "carbon": 0.0, "type": "tie"},
    {"id": 7, "name": "Bus-08 Nuclear",    "M": 6.0, "D": 1.5, "P_base": 0.68, "carbon": 0.01, "type": "gen"},
    {"id": 8, "name": "Bus-09 CloudHub",   "M": 1.6, "D": 1.2, "P_base": -0.35, "carbon": 0.0, "type": "load"},
    {"id": 9, "name": "Bus-10 CityEast",   "M": 1.3, "D": 1.0, "P_base": -0.18, "carbon": 0.0, "type": "load"},
    {"id": 10, "name": "Bus-11 IndPark",   "M": 1.3, "D": 1.0, "P_base": -0.12, "carbon": 0.0, "type": "load"},
    {"id": 11, "name": "Bus-12 EdgeDC",    "M": 1.2, "D": 1.0, "P_base": -0.14, "carbon": 0.0, "type": "load"},
    {"id": 12, "name": "Bus-13 BioGrid",   "M": 1.4, "D": 1.0, "P_base": -0.22, "carbon": 0.0, "type": "load"},
    {"id": 13, "name": "Bus-14 AI-Hyperscaler", "M": 1.5, "D": 1.1, "P_base": -0.36, "carbon": 0.0, "type": "ai_dc"},
]


@dataclass
class GridScenario:
    """Configuration for a grid contingency or cyber-physical stress scenario."""

    name: str
    description: str
    duration_s: float = 6.0
    dt_s: float = 0.01
    fault_time_s: float = 1.0
    ai_surge_pu: float = 0.0       # Extra AI data-center load step at Bus 14 & Bus 9
    solar_drop_pu: float = 0.0     # Sudden solar/wind generation drop at Bus 3 & Bus 6
    tripped_branches: List[int] = field(default_factory=list)
    fdia_attack: bool = False      # False-Data-Injection cyber attack on telemetry
    seed: int = 42


@dataclass
class GridSnapshot:
    """Instantaneous telemetry state of the IEEE 14-bus network."""

    time_s: float
    freq_hz: np.ndarray            # (14,) bus frequencies in Hz (nominal 60.0)
    delta_rad: np.ndarray          # (14,) voltage phase angles in rad
    omega_pu: np.ndarray           # (14,) angular frequency deviations (rad/s)
    rocof_hz_s: np.ndarray         # (14,) Rate of Change of Frequency (Hz/s)
    line_flows_pu: np.ndarray      # (20,) active power flow on each branch
    line_loading: np.ndarray       # (20,) |flow| / thermal_limit
    branch_active: np.ndarray      # (20,) bool mask of non-tripped lines
    p_net_pu: np.ndarray           # (14,) net mechanical/load injection
    max_freq_dev_hz: float
    max_line_loading: float
    blackout_flag: bool
    carbon_rate_kg_s: float
    active_trips: int


def build_scenario(kind: str = "ai_surge_cascade") -> GridScenario:
    """Construct canonical stress-test scenarios for the AI-era clean power grid."""
    if kind == "ai_surge_cascade":
        return GridScenario(
            name="AI Hyperscaler Surge + Renewable Drop (N-1)",
            description=(
                "At t=1.0s, an AI training cluster triggers a +0.85 pu (+85 MW) step surge "
                "at Buses 9 & 14 while cloud cover drops solar/wind output by -0.45 pu and "
                "Branch 0-4 trips."
            ),
            duration_s=6.0,
            dt_s=0.01,
            fault_time_s=1.0,
            ai_surge_pu=0.85,
            solar_drop_pu=0.45,
            tripped_branches=[1],
            fdia_attack=False,
        )
    if kind == "n2_blackout":
        return GridScenario(
            name="Severe N-2 Corridor Fault + Cascading Trip",
            description=(
                "At t=1.0s, twin transmission corridors (Branches 0-1 and 3-6) suffer faults "
                "under peak AI data-center demand (+0.72 pu) and renewable drop (-0.35 pu)."
            ),
            duration_s=6.0,
            dt_s=0.01,
            fault_time_s=1.0,
            ai_surge_pu=0.72,
            solar_drop_pu=0.35,
            tripped_branches=[0, 7],
            fdia_attack=False,
        )
    if kind == "fdia_cyber":
        return GridScenario(
            name="Cyber-Physical FDIA Telemetry Spoofing + Load Swing",
            description=(
                "False Data Injection Attack spoofs PMU frequency readings while inducing "
                "oscillatory AI load spikes."
            ),
            duration_s=6.0,
            dt_s=0.01,
            fault_time_s=1.0,
            ai_surge_pu=0.35,
            solar_drop_pu=0.15,
            tripped_branches=[],
            fdia_attack=True,
        )
    raise ValueError(f"Unknown scenario kind: {kind}")


class IEEE14GridSimulator:
    """Coupled Nonlinear Swing-Equation + Cascading Branch Trip Simulator."""

    # 10 controllable binary dispatch levers mapped directly to 10 QAOA qubits:
    # q0..q4: Fast BESS / Clean Reserve Dispatch (+P_gen boost at controllable buses)
    # q5..q7: Flexible AI Workload / Demand Response Load-Shedding (-P_load relief)
    # q8..q9: Dynamic Grid Re-Routing / HVDC Phase-Shifter Compensation
    CONTROL_UNITS: List[Dict[str, object]] = [
        {"qubit": 0, "bus": 0, "delta_p": +0.18, "cost": 0.10, "carbon": 0.02, "label": "Hydro Fast Reserve"},
        {"qubit": 1, "bus": 1, "delta_p": +0.25, "cost": 0.55, "carbon": 0.48, "label": "Gas Peaker Boost"},
        {"qubit": 2, "bus": 2, "delta_p": +0.16, "cost": 0.14, "carbon": 0.01, "label": "Wind BESS-A"},
        {"qubit": 3, "bus": 5, "delta_p": +0.24, "cost": 0.12, "carbon": 0.02, "label": "Solar BESS-B"},
        {"qubit": 4, "bus": 7, "delta_p": +0.15, "cost": 0.18, "carbon": 0.01, "label": "Nuclear Gov Trim"},
        {"qubit": 5, "bus": 8, "delta_p": +0.18, "cost": 0.22, "carbon": 0.00, "label": "CloudHub Deferral"},
        {"qubit": 6, "bus": 13, "delta_p": +0.26, "cost": 0.20, "carbon": 0.00, "label": "AI-DC Batch Pause"},
        {"qubit": 7, "bus": 3, "delta_p": +0.14, "cost": 0.35, "carbon": 0.00, "label": "Metro Flex DR"},
        {"qubit": 8, "bus": 6, "delta_p": +0.12, "cost": 0.16, "carbon": 0.01, "label": "SubStation STATCOM"},
        {"qubit": 9, "bus": 12, "delta_p": +0.14, "cost": 0.24, "carbon": 0.01, "label": "BioGrid Micro-Dispatch"},
    ]

    def __init__(self, nominal_hz: float = 60.0):
        self.nominal_hz = nominal_hz
        self.omega_0 = 2.0 * np.pi * nominal_hz
        self.n_buses = len(IEEE14_BUSES)
        self.n_branches = len(IEEE14_BRANCHES)

        self.M = np.array([float(b["M"]) for b in IEEE14_BUSES], dtype=float)
        self.D = np.array([float(b["D"]) for b in IEEE14_BUSES], dtype=float) * 2.5
        self.p_base = np.array([float(b["P_base"]) for b in IEEE14_BUSES], dtype=float)
        # Re-balance baseline power exactly so steady-state sum(p_base) == 0
        self.p_base[0] -= float(np.sum(self.p_base))
        self.carbon_coeff = np.array([float(b["carbon"]) for b in IEEE14_BUSES], dtype=float)

        self.from_bus = np.array([b[0] for b in IEEE14_BRANCHES], dtype=int)
        self.to_bus = np.array([b[1] for b in IEEE14_BRANCHES], dtype=int)
        self.reactance = np.array([b[2] for b in IEEE14_BRANCHES], dtype=float)
        self.susceptance = 1.0 / self.reactance
        self.thermal_limit = np.array([b[3] for b in IEEE14_BRANCHES], dtype=float)

        self.graph = self._build_networkx_graph()
        self.reset()

    def _build_networkx_graph(self) -> nx.Graph:
        g = nx.Graph()
        for bus in IEEE14_BUSES:
            g.add_node(int(bus["id"]), **{k: v for k, v in bus.items() if k != "id"})
        for idx, (u, v, x, lim) in enumerate(IEEE14_BRANCHES):
            g.add_edge(u, v, branch_id=idx, reactance=x, thermal_limit=lim)
        return g

    def reset(self) -> GridSnapshot:
        """Initialize grid at equilibrium angle solution."""
        self.time_s = 0.0
        self.branch_active = np.ones(self.n_branches, dtype=bool)
        self.overload_timer = np.zeros(self.n_branches, dtype=float)
        self.control_action = np.zeros(len(self.CONTROL_UNITS), dtype=float)

        # Solve initial DC power flow angles so simulation starts in smooth equilibrium
        B_mat = self.build_b_matrix(self.branch_active)
        # Ground bus 0 as slack reference for DC linear solve
        theta = np.zeros(self.n_buses, dtype=float)
        theta[1:] = np.linalg.solve(B_mat[1:, 1:], self.p_base[1:])
        self.delta = theta
        self.omega = np.zeros(self.n_buses, dtype=float)
        self.prev_omega = np.zeros(self.n_buses, dtype=float)
        self.blackout_triggered = False
        self._fault_applied = False
        return self.snapshot(self.p_base.copy())

    def build_b_matrix(self, active_mask: np.ndarray) -> np.ndarray:
        """Construct 14x14 nodal susceptance matrix B_bus."""
        B = np.zeros((self.n_buses, self.n_buses), dtype=float)
        for idx in range(self.n_branches):
            if not active_mask[idx]:
                continue
            u, v = self.from_bus[idx], self.to_bus[idx]
            b = self.susceptance[idx]
            B[u, u] += b
            B[v, v] += b
            B[u, v] -= b
            B[v, u] -= b
        return B

    def _compute_electrical_power(self, delta: np.ndarray, active_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute nonlinear AC power injection P_e and branch flows F_ij."""
        d_diff = delta[self.from_bus] - delta[self.to_bus]
        flows = np.where(active_mask, self.susceptance * np.sin(d_diff), 0.0)
        p_elec = np.zeros(self.n_buses, dtype=float)
        np.add.at(p_elec, self.from_bus, flows)
        np.add.at(p_elec, self.to_bus, -flows)
        return p_elec, flows

    def apply_dispatch_bitstring(self, bitstring: np.ndarray) -> None:
        """Apply a 10-qubit binary (or continuous [0,1]) control vector to grid units."""
        arr = np.asarray(bitstring, dtype=float).reshape(-1)
        if arr.shape[0] != len(self.CONTROL_UNITS):
            raise ValueError(f"Expected {len(self.CONTROL_UNITS)} control bits, got {arr.shape[0]}")
        self.control_action = np.clip(arr, 0.0, 1.0)

    def _scenario_power_injection(self, scenario: GridScenario, t: float, rng: np.random.Generator) -> np.ndarray:
        p = self.p_base.copy()
        if t >= scenario.fault_time_s:
            # Hyperscaler AI surge hits Bus 14 (70%) and Bus 9 (30%)
            p[13] -= 0.70 * scenario.ai_surge_pu
            p[8] -= 0.30 * scenario.ai_surge_pu
            # Renewable cloud/wind drop hits Bus 3 and Bus 6
            p[2] -= 0.45 * scenario.solar_drop_pu
            p[5] -= 0.55 * scenario.solar_drop_pu
            if scenario.fdia_attack:
                p[13] -= 0.15 * np.sin(8.0 * (t - scenario.fault_time_s))
                p[8] += 0.10 * np.cos(6.0 * (t - scenario.fault_time_s))

        # Apply active NeuroQ-Grid dispatch
        for idx, unit in enumerate(self.CONTROL_UNITS):
            p[int(unit["bus"])] += float(unit["delta_p"]) * float(self.control_action[idx])

        # Small stochastic renewable turbulence
        p[2] += float(rng.normal(0.0, 0.008))
        p[5] += float(rng.normal(0.0, 0.008))
        return p

    def step(self, scenario: GridScenario, rng: Optional[np.random.Generator] = None) -> GridSnapshot:
        """Advance grid physics by one dt_s step using RK2 (Heun) integration."""
        if rng is None:
            rng = np.random.default_rng(scenario.seed + int(self.time_s * 1000))

        dt = scenario.dt_s
        # Trigger scripted line trips synchronously at fault_time_s
        if (not self._fault_applied) and (self.time_s + 1e-9 >= scenario.fault_time_s):
            self._fault_applied = True
            for b_idx in scenario.tripped_branches:
                if 0 <= b_idx < self.n_branches:
                    self.branch_active[b_idx] = False

        p_net = self._scenario_power_injection(scenario, self.time_s + dt, rng)

        # Automatic governor primary droop on slack bus (Bus 0) & nuclear (Bus 7)
        # Standard ~5% frequency droop: -20 * (df / f0)
        # 4-substep RK4 integration for unconditional electromechanical numerical stability
        n_sub = 4
        sub_dt = dt / n_sub
        inv_2h = 1.0 / (2.0 * self.M)

        def rhs(d_vec: np.ndarray, w_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            f_dev = w_vec / self.omega_0
            p_g = np.zeros(self.n_buses, dtype=float)
            p_g[0] = np.clip(-14.0 * f_dev[0], -0.25, 0.25)
            p_g[7] = np.clip(-10.0 * f_dev[7], -0.12, 0.12)
            p_e, _ = self._compute_electrical_power(d_vec, self.branch_active)
            dw = self.omega_0 * inv_2h * (p_net + p_g - p_e - self.D * f_dev)
            return w_vec, dw

        self.prev_omega = self.omega.copy()
        d_cur = self.delta
        w_cur = self.omega
        for _ in range(n_sub):
            k1_d, k1_w = rhs(d_cur, w_cur)
            k2_d, k2_w = rhs(d_cur + 0.5 * sub_dt * k1_d, w_cur + 0.5 * sub_dt * k1_w)
            k3_d, k3_w = rhs(d_cur + 0.5 * sub_dt * k2_d, w_cur + 0.5 * sub_dt * k2_w)
            k4_d, k4_w = rhs(d_cur + sub_dt * k3_d, w_cur + sub_dt * k3_w)
            d_cur = d_cur + (sub_dt / 6.0) * (k1_d + 2.0 * k2_d + 2.0 * k3_d + k4_d)
            w_cur = w_cur + (sub_dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)

        self.delta = d_cur
        self.omega = w_cur
        self.time_s += dt

        # Check branch thermal overloads -> cascading line trips
        _, flows = self._compute_electrical_power(self.delta, self.branch_active)
        loading = np.abs(flows) / self.thermal_limit
        for b_idx in range(self.n_branches):
            if self.branch_active[b_idx] and loading[b_idx] > 1.25:
                self.overload_timer[b_idx] += dt
                if self.overload_timer[b_idx] >= 0.18:
                    self.branch_active[b_idx] = False
            else:
                self.overload_timer[b_idx] = max(0.0, self.overload_timer[b_idx] - 0.5 * dt)

        # Blackout / UFLS condition (NERC Stage-1 Under-Frequency Load Shedding < 59.3 Hz or > 4 tripped lines)
        freq_dev_hz = np.abs(self.omega / (2.0 * np.pi))
        if np.max(freq_dev_hz) > 0.70 or int(np.sum(~self.branch_active)) >= 5:
            self.blackout_triggered = True

        return self.snapshot(p_net, dt=dt)

    def snapshot(self, p_net: np.ndarray, dt: float = 0.01) -> GridSnapshot:
        """Capture current grid telemetry snapshot."""
        _, flows = self._compute_electrical_power(self.delta, self.branch_active)
        loading = np.abs(flows) / self.thermal_limit
        freq_dev_hz = self.omega / (2.0 * np.pi)
        freq_hz = self.nominal_hz + freq_dev_hz
        rocof = (self.omega - self.prev_omega) / (2.0 * np.pi * max(dt, 1e-6))

        # Carbon rate proportional to dispatched dirty vs clean generation (kg CO2/s)
        gen_positive = np.maximum(p_net, 0.0)
        carbon_rate = float(np.sum(gen_positive * self.carbon_coeff) * 28.0)

        return GridSnapshot(
            time_s=float(self.time_s),
            freq_hz=freq_hz,
            delta_rad=self.delta.copy(),
            omega_pu=self.omega.copy(),
            rocof_hz_s=rocof,
            line_flows_pu=flows,
            line_loading=loading,
            branch_active=self.branch_active.copy(),
            p_net_pu=p_net.copy(),
            max_freq_dev_hz=float(np.max(np.abs(freq_dev_hz))),
            max_line_loading=float(np.max(loading)),
            blackout_flag=bool(self.blackout_triggered),
            carbon_rate_kg_s=carbon_rate,
            active_trips=int(np.sum(~self.branch_active)),
        )
