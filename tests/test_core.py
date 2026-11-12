"""Numerical and interface checks using generated tensors only."""
from __future__ import annotations

import subprocess
import sys
import os
from pathlib import Path

import numpy as np
import torch

from renoir.boiling.training import train_bubble_phi_case7_exact_tau as case7
from renoir.boiling.training.train_bubble_phi_archive6transport_case import make_features_for_history


def test_phase_history_and_static_features():
    history = [np.full((8, 9), i, dtype=np.float32) for i in range(21)]
    static = np.full((5, 8, 9), 99, dtype=np.float32)
    x = make_features_for_history(history, static, history_k=20)
    assert x.shape == (46, 8, 9)
    np.testing.assert_array_equal(x[:21, 0, 0], np.arange(21))
    np.testing.assert_array_equal(x[21:41], 1)
    np.testing.assert_array_equal(x[41:], 99)


def test_periodic_resolvent_satisfies_discrete_equation():
    torch.manual_seed(12)
    current = torch.randn(2, 1, 9, 11) * 0.3
    forcing = torch.randn_like(current) * 0.1
    alpha, beta = 0.0928317766723, 0.0464158883361
    prediction = case7.case7_step(current, forcing, alpha, beta)
    laplacian = sum(torch.roll(prediction, shift, dim) for shift, dim in
                    ((1, -1), (-1, -1), (1, -2), (-1, -2))) - 4 * prediction
    expected = current + forcing - beta * (current**3 - current)
    torch.testing.assert_close(prediction - alpha * laplacian, expected, rtol=2e-6, atol=3e-7)


def test_native_case7_forward_is_finite():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        model = case7.Case7TauUNet(46, base_channels=4, out_channels=3, activation="gelu")
        with torch.inference_mode():
            value = model(torch.zeros(1, 46, 258, 35))
        assert value.shape == (1, 3, 258, 35)
        assert torch.isfinite(value).all()
    finally:
        torch.set_num_threads(old_threads)


def test_strict_detector_uses_native_8_connected_components():
    from analysis.ablations.nucleation import detect_nucleation
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[3:5, 3:5] = 1
    mask[5:7, 5:7] = 1
    regions = detect_nucleation.extract_components(mask, frame=7, min_area=4)
    assert len(regions) == 1
    assert regions[0].area == 8 and regions[0].frame == 7


def test_poiseuille_reference_initial_and_steady_limits():
    from renoir_studies.scientific_benchmarks.build_poiseuille_128 import poiseuille_exact_U
    y = np.linspace(0.0, 1.0, 11)
    np.testing.assert_array_equal(poiseuille_exact_U(0.0, y), np.zeros_like(y))
    np.testing.assert_allclose(poiseuille_exact_U(100.0, y), 1.5 * (1.0 - (2*y - 1)**2), atol=1e-10)


def test_pipeline_help_without_external_inputs():
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(root / "src"), str(root)))
    for stage in ("tr", "thermal", "interpolation"):
        result = subprocess.run([sys.executable, "-m", "renoir_pipeline", stage, "--help"],
                                capture_output=True, text=True, timeout=30, env=env)
        assert result.returncode == 0, result.stderr
        assert "usage:" in result.stdout.lower()


def test_interpolation_uses_supplied_coordinates():
    from renoir_pipeline.interpolation import interpolation_weight

    assert interpolation_weight(10.0, 30.0, 15.0) == 0.25


def test_net_heat_flux_uses_supplied_reference(tmp_path):
    from renoir_pipeline.models.thermal.heat_flux import read_aligned_net_heat_flux

    path = tmp_path / "field.csv"
    np.savetxt(path, np.full((216, 46), 2000.0), delimiter=",")
    result = read_aligned_net_heat_flux(path, reference_flux=13.0)
    assert result.shape == (258, 35)
    np.testing.assert_allclose(result, 11.0)
