"""Tests for the two units of a flux file.

A flux file in ph_per_s_per_keV_per_sr is the source term itself. The same
spectrum given as the fluence at a reference distance d (source term = file ×
d²) must give the same result, and a reference distance next to it is an
error, since it would be ignored.
"""
from pathlib import Path

import numpy as np
import pytest

from xrf_model.config import load_config
from xrf_model.io import load_flux_data
from xrf_model.pipeline import run_one_grid

ROOT = Path(__file__).resolve().parents[1]
TUBE_FILE = ROOT / "data" / "flux" / "spectrum_xraytube.txt"   # ph/cm²/s/keV at 0.56 cm


def base_config(tmp_path) -> dict:
    cfg = load_config(ROOT / "configs" / "lab_xrf.yml")
    local = ("tube", "detector_response", "mca_calibration", "mca_channels")
    cfg = {k: v for k, v in cfg.items() if k not in local}
    cfg.update(grid_n_x=1, grid_n_y=1)
    cfg["paths"] = dict(cfg["paths"], output_dir=str(tmp_path))
    return cfg


def test_source_term_file_gives_the_same_result(tmp_path):
    energy, flux = load_flux_data(str(TUBE_FILE))
    per_sr = tmp_path / "tube_per_sr.txt"
    np.savetxt(per_sr, np.column_stack([energy, flux * 0.56 ** 2]))   # ph/s/keV/sr

    cfg = base_config(tmp_path)
    sample = cfg["samples"][0]
    a = run_one_grid(TUBE_FILE, dict(cfg, src_reference_distance_cm=0.56))[sample]
    b = run_one_grid(per_sr, dict(cfg, flux_units="ph_per_s_per_keV_per_sr"))[sample]
    for key in ("spectrum", "I_coherent", "I_incoherent"):
        np.testing.assert_allclose(b[key], a[key], rtol=1e-12, err_msg=key)


def test_reference_distance_with_a_source_term_file_is_an_error(tmp_path):
    cfg = dict(base_config(tmp_path), flux_units="ph_per_s_per_keV_per_sr",
               src_reference_distance_cm=100.0)
    with pytest.raises(ValueError, match="src_reference_distance_cm"):
        run_one_grid(TUBE_FILE, cfg)
