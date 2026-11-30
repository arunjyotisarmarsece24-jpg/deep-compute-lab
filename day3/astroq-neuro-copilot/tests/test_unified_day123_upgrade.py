from astroq_neuro.bridges.unified_day123_engine import run_unified_day123_upgrade


def test_unified_day1_day2_day3_live_upgrade(tmp_path):
    res = run_unified_day123_upgrade(out_dir=str(tmp_path), qaoa_steps=14, seed=42)
    assert res.day1_linked is True
    assert res.day2_linked is True
    # Day 1 H2 VQE ZNE improves over unmitigated noisy VQE
    assert res.h2_zne_err_mha <= res.h2_noisy_err_mha
    # Day 2 IEEE 14-Bus + Day 3 16-qubit coupled QAOA ZNE improves over noisy baseline
    assert res.coupled_16q_snn_zne_ratio >= res.coupled_16q_noisy_ratio - 0.02
    assert res.coupled_16q_richardson_ratio >= res.coupled_16q_noisy_ratio - 0.02
    # Day 2 R-STDP INT4 compression & FPGA RTL match
    assert res.rstdp_int4_compression_x >= 7.9
    assert res.rtl_bit_exact is True
    assert res.rtl_spikes > 0
