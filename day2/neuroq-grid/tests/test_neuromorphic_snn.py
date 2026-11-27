import numpy as np

from neuroq_grid.neuromorphic.neuro_quantum_bridge import NeuroQuantumCoProcessor
from neuroq_grid.neuromorphic.spiking_core import DaleALIFReservoir, DeltaSpikeEncoder


def test_dales_law_and_delta_encoder():
    res = DaleALIFReservoir(n_inputs=16, n_hidden=40)
    w_rec = res.effective_w_rec().detach().numpy()
    n_exc = int(0.8 * 40)
    # Excitatory columns >= 0, Inhibitory columns <= 0, diagonal == 0
    assert np.all(w_rec[:, :n_exc] >= 0.0)
    assert np.all(w_rec[:, n_exc:] <= 0.0)
    assert np.allclose(np.diag(w_rec), 0.0)

    enc = DeltaSpikeEncoder(n_features=4, thresholds=np.full(4, 0.1))
    seq = np.zeros((10, 4), dtype=np.float32)
    seq[5:, 0] = 0.25
    spikes = enc.encode_sequence(seq)
    assert spikes.shape == (10, 8)
    assert np.sum(spikes[:5]) == 0.0
    assert np.sum(spikes[5]) > 0.0


def test_closed_loop_neuroq_stabilizes_grid_and_saves_energy():
    coproc = NeuroQuantumCoProcessor(n_hidden=32, n_qaoa_layers=3, seed=42)
    assert coproc.snn_train_losses[-1] < coproc.snn_train_losses[0]

    ep = coproc.run_episode(scenario_kind="ai_surge_cascade", qaoa_steps=25)
    assert ep.energy_telemetry.energy_reduction_factor > 5.0
    assert ep.qaoa_warm_result.approx_ratio > 0.70
    # NeuroQ-Grid should achieve strictly higher minimum frequency than uncontrolled collapse
    assert np.min(ep.neuroq_freq_hz) > np.min(ep.uncontrolled_freq_hz)


def test_live_research_session_learns_across_epochs():
    from neuroq_grid.neuromorphic.live_session import LiveResearchSession

    sess = LiveResearchSession(n_hidden=32, n_qaoa_layers=3, seed=42)
    ep1 = sess.run_next_epoch(scenario_kind="ai_surge_cascade", noise_p=0.02)
    ep2 = sess.run_next_epoch(scenario_kind="ai_surge_cascade", noise_p=0.02)
    ep3 = sess.run_next_epoch(scenario_kind="ai_surge_cascade", noise_p=0.02)

    assert ep1["epoch"] == 1 and ep2["epoch"] == 2 and ep3["epoch"] == 3
    assert len(ep3["epoch_history"]) == 3
    assert ep3["bptt_loss_curve"][-1] < ep1["bptt_loss_curve"][0]
    assert ep3["warm_approx_ratio"] > 0.70


def test_continuous_infinite_stream_never_resets_and_learns():
    from neuroq_grid.neuromorphic.live_session import ContinuousNeuroQStream

    stream = ContinuousNeuroQStream(n_hidden=32, n_qaoa_layers=3, seed=42)
    c1 = stream.step_chunk(duration_s=2.0, noise_p=0.02)
    c2 = stream.step_chunk(duration_s=2.0, noise_p=0.02, inject="ai_surge")
    c3 = stream.step_chunk(duration_s=2.0, noise_p=0.02, inject="fdia")

    assert c1["frames_t"][0] > 0.0
    assert c2["frames_t"][0] > c1["frames_t"][-1]
    assert c3["frames_t"][0] > c2["frames_t"][-1]
    assert c3["bptt_loss"] < c1["bptt_loss"]
    assert c3["fdia_cyber_prob"] > 0.50
    assert len(c3["learn_history"]) == 3


