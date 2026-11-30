import numpy as np

from astroq_neuro.neuromorphic.volumetric_brain import BRAIN_REGIONS, VolumetricBrainEngine


def test_volumetric_brain_slices_and_region_activation():
    brain = VolumetricBrainEngine(n_slices=6, grid_size=24, seed=42)
    snap_calm = brain.step(
        t_sec=0.25,
        telemetry_vec=np.zeros(6, dtype=np.float32),
        cosmic_rad=0.05,
        zne_gain=0.1,
        control_effort=0.0,
    )
    assert snap_calm.slices_2d.shape == (6, 24, 24)
    assert set(snap_calm.region_activations.keys()) == set(BRAIN_REGIONS)
    assert len(snap_calm.voxel_points) > 100

    # Inject high cosmic radiation storm -> radiation_amygdala must elevate
    for k in range(10):
        snap_storm = brain.step(
            t_sec=1.0 + k * 0.25,
            telemetry_vec=np.array([0.5, 0.7, -0.5, 0.8, 0.4, 0.95], dtype=np.float32),
            cosmic_rad=0.95,
            zne_gain=0.85,
            control_effort=0.7,
        )
    assert snap_storm.region_activations["radiation_amygdala"] > snap_calm.region_activations["radiation_amygdala"]
    assert float(np.sum(snap_storm.spikes)) >= 0.0
