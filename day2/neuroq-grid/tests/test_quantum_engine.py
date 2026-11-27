import math
import torch

from neuroq_grid.quantum.statevector_engine import (
    QuantumStatevectorCircuit,
    bipartite_entanglement_entropy,
    pauli_expectation,
)


def test_bell_state_entropy_and_correlations():
    circ = QuantumStatevectorCircuit(n_qubits=2)
    circ.h(0).cnot(0, 1)
    probs = circ.probabilities().cpu().numpy()
    assert abs(probs[0] - 0.5) < 1e-6
    assert abs(probs[3] - 0.5) < 1e-6
    assert abs(sum(probs) - 1.0) < 1e-6

    entropy = bipartite_entanglement_entropy(circ.state, n_qubits=2)
    assert abs(entropy - 1.0) < 1e-5

    zz = pauli_expectation(circ.state, 2, {0: "Z", 1: "Z"})
    xx = pauli_expectation(circ.state, 2, {0: "X", 1: "X"})
    assert abs(zz - 1.0) < 1e-5
    assert abs(xx - 1.0) < 1e-5


def test_autograd_through_rotation_gates():
    theta = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    circ = QuantumStatevectorCircuit(n_qubits=1)
    circ.ry(0, theta)
    # <0|Ry(th)^dagger Z Ry(th)|0> = cos(th)
    probs = circ.probabilities()
    exp_z = probs[0] - probs[1]
    exp_z.backward()
    assert abs(float(exp_z.item()) - math.cos(0.7)) < 1e-6
    assert abs(float(theta.grad.item()) - (-math.sin(0.7))) < 1e-6
