from astroq_neuro.agent.agent_harness import AstroQAgentHarness
from astroq_neuro.web_dashboard.app import create_app


def test_agent_harness_break_and_heal_and_web_api():
    harness = AstroQAgentHarness(seed=42)
    rep = harness.run_break_and_heal_mission(fault_kind="cosmic_seu_spike", qaoa_qubits=10)
    assert len(rep.steps) == 5
    assert [s.phase for s in rep.steps] == ["INSPECT", "BREAK", "DETECT", "MITIGATE", "VERIFY"]
    assert rep.all_invariants_passed is True
    assert abs(rep.attitude_recovered_deg) < 1.2

    app = create_app()
    client = app.test_client()
    r = client.get("/api/step")
    assert r.status_code == 200
    data = r.get_json()
    assert len(data["mri_anatomy"]) == 6
    assert len(data["activation_2d"]) == 6
    assert len(data["voxels"]) > 100
    assert len(data["raster"]) > 10
    assert data["grid"]["linked"] is True
    assert "grid_hz" in data["telemetry"]
    assert data["day1_h2"]["cut_pct"] >= 0.0
