"""
tests/test_output_manager.py — Unit tests for OutputManager.

Uses tmp_path fixtures to avoid writing to the real filesystem.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from deeplense_agent.models import (
    ModelConfig,
    SimulationParameters,
    SubstructureType,
)
from deeplense_agent.output_manager import OutputManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_params(tmp_path: Path, **overrides) -> SimulationParameters:
    defaults = dict(
        model_config_name="Model_I",
        substructure_type="no_sub",
        n_images=1,
        z_halo=0.5,
        z_gal=1.0,
        halo_mass=1e12,
        output_dir=str(tmp_path),
    )
    defaults.update(overrides)
    return SimulationParameters(**defaults)


def _make_raw_results(
    n: int = 1,
    shape: tuple[int, ...] = (150, 150),
    success: bool = True,
) -> list[dict]:
    results = []
    for i in range(n):
        if success:
            results.append({
                "success": True,
                "image_index": i,
                "image_array": np.random.rand(*shape).astype(np.float64),
                "image_shape": shape,
                "simulation_time_s": 1.5 + i * 0.1,
                "image_size_px": shape[0],
                "pixel_scale_arcsec_per_px": 0.05,
                "error_message": None,
            })
        else:
            results.append({
                "success": False,
                "image_index": i,
                "image_array": None,
                "image_shape": None,
                "simulation_time_s": 0.1,
                "image_size_px": shape[0],
                "pixel_scale_arcsec_per_px": 0.05,
                "error_message": f"RuntimeError: test failure on image {i}",
            })
    return results


# ---------------------------------------------------------------------------
# File creation tests
# ---------------------------------------------------------------------------

class TestSaveBatchFileCreation:
    def test_single_image_creates_png_npy_json(self, tmp_path):
        params  = _make_params(tmp_path)
        raw     = _make_raw_results(n=1)
        manager = OutputManager()
        result  = manager.save_batch(raw, params)

        assert result.n_completed == 1
        assert result.n_failed    == 0
        assert len(result.results) == 1

        r = result.results[0]
        assert Path(r.png_file_path).exists()
        assert Path(r.npy_file_path).exists()
        assert Path(result.metadata_json_path).exists()

    def test_multiple_images_create_separate_files(self, tmp_path):
        params  = _make_params(tmp_path, n_images=3)
        raw     = _make_raw_results(n=3)
        manager = OutputManager()
        result  = manager.save_batch(raw, params)

        assert result.n_completed == 3
        assert len(result.results) == 3

        png_paths = {r.png_file_path for r in result.results}
        npy_paths = {r.npy_file_path for r in result.results}
        assert len(png_paths) == 3  # all unique
        assert len(npy_paths) == 3

    def test_output_dir_created_if_missing(self, tmp_path):
        nested = tmp_path / "deep" / "nested" / "dir"
        params  = _make_params(tmp_path, output_dir=str(nested))
        raw     = _make_raw_results(n=1)
        manager = OutputManager()
        result  = manager.save_batch(raw, params)

        assert nested.exists()
        assert result.n_completed == 1


# ---------------------------------------------------------------------------
# npy correctness
# ---------------------------------------------------------------------------

class TestNpySaving:
    def test_npy_roundtrip_preserves_data(self, tmp_path):
        params  = _make_params(tmp_path)
        image   = np.random.rand(150, 150).astype(np.float64)
        raw     = [{
            "success": True,
            "image_index": 0,
            "image_array": image,
            "image_shape": (150, 150),
            "simulation_time_s": 1.0,
            "image_size_px": 150,
            "pixel_scale_arcsec_per_px": 0.05,
            "error_message": None,
        }]
        manager = OutputManager()
        result  = manager.save_batch(raw, params)

        loaded = np.load(result.results[0].npy_file_path)
        np.testing.assert_array_equal(loaded, image)

    def test_npy_shape_matches_result_metadata(self, tmp_path):
        params  = _make_params(tmp_path, model_config_name="Model_II")
        raw     = _make_raw_results(n=1, shape=(64, 64))
        manager = OutputManager()
        result  = manager.save_batch(raw, params)

        loaded = np.load(result.results[0].npy_file_path)
        assert loaded.shape == (64, 64)
        assert result.results[0].image_shape == (64, 64)


# ---------------------------------------------------------------------------
# Metadata JSON correctness
# ---------------------------------------------------------------------------

class TestMetadataJson:
    def test_json_is_valid_and_parseable(self, tmp_path):
        params  = _make_params(tmp_path)
        raw     = _make_raw_results(n=1)
        manager = OutputManager()
        result  = manager.save_batch(raw, params)

        with open(result.metadata_json_path, "r") as f:
            meta = json.load(f)

        assert meta["n_requested"]  == 1
        assert meta["n_completed"]  == 1
        assert meta["n_failed"]     == 0
        assert meta["parameters"]["model_config_name"] == "Model_I"
        assert meta["parameters"]["substructure_type"]  == "no_sub"

    def test_json_contains_known_limitations(self, tmp_path):
        params  = _make_params(tmp_path)
        raw     = _make_raw_results(n=1)
        manager = OutputManager()
        result  = manager.save_batch(raw, params)

        with open(result.metadata_json_path, "r") as f:
            meta = json.load(f)

        assert "known_limitations" in meta
        assert len(meta["known_limitations"]) >= 1

    def test_json_records_errors_for_failed_images(self, tmp_path):
        params  = _make_params(tmp_path, n_images=2)
        good    = _make_raw_results(n=1, success=True)
        bad     = _make_raw_results(n=1, success=False)
        bad[0]["image_index"] = 1
        raw     = good + bad

        manager = OutputManager()
        result  = manager.save_batch(raw, params)

        assert result.n_completed == 1
        assert result.n_failed    == 1
        assert len(result.errors) == 1
        assert "test failure" in result.errors[0]

        with open(result.metadata_json_path, "r") as f:
            meta = json.load(f)
        assert meta["n_failed"] == 1
        assert len(meta["errors"]) == 1

    def test_json_records_axion_mass(self, tmp_path):
        params  = _make_params(
            tmp_path,
            substructure_type="axion",
            axion_mass=1e-23,
        )
        raw     = _make_raw_results(n=1)
        manager = OutputManager()
        result  = manager.save_batch(raw, params)

        with open(result.metadata_json_path, "r") as f:
            meta = json.load(f)

        assert meta["parameters"]["axion_mass"] == pytest.approx(1e-23)


# ---------------------------------------------------------------------------
# BatchSimulationResult fields
# ---------------------------------------------------------------------------

class TestBatchResult:
    def test_summary_message_contains_key_info(self, tmp_path):
        params  = _make_params(tmp_path, n_images=3)
        raw     = _make_raw_results(n=3)
        manager = OutputManager()
        result  = manager.save_batch(raw, params)

        assert "3/3"      in result.summary_message
        assert "Model_I"  in result.summary_message
        assert "no_sub"   in result.summary_message
        assert str(tmp_path) in result.summary_message

    def test_total_time_is_sum_of_individual_times(self, tmp_path):
        params  = _make_params(tmp_path, n_images=2)
        raw     = _make_raw_results(n=2)
        manager = OutputManager()
        result  = manager.save_batch(raw, params)

        expected = sum(r["simulation_time_s"] for r in raw)
        assert result.total_time_s == pytest.approx(expected, abs=0.01)

    def test_result_output_dir_matches_params(self, tmp_path):
        params  = _make_params(tmp_path)
        raw     = _make_raw_results(n=1)
        manager = OutputManager()
        result  = manager.save_batch(raw, params)

        assert result.output_dir == str(tmp_path)

    def test_all_failed_batch(self, tmp_path):
        params  = _make_params(tmp_path, n_images=2)
        raw     = _make_raw_results(n=2, success=False)
        manager = OutputManager()
        result  = manager.save_batch(raw, params)

        assert result.n_completed == 0
        assert result.n_failed    == 2
        assert len(result.results) == 0
        assert len(result.errors)  == 2
        # No PNG/npy files should be created
        assert not list(tmp_path.glob("*.png"))
        assert not list(tmp_path.glob("*.npy"))

    def test_single_image_result_metadata_correct(self, tmp_path):
        params  = _make_params(
            tmp_path,
            model_config_name="Model_II",
            substructure_type="cdm",
            z_halo=0.3,
            z_gal=2.0,
        )
        raw     = _make_raw_results(n=1, shape=(64, 64))
        manager = OutputManager()
        result  = manager.save_batch(raw, params)

        r = result.results[0]
        assert r.model_config_name == ModelConfig.MODEL_II
        assert r.substructure_type == SubstructureType.CDM
        assert r.z_halo == pytest.approx(0.3)
        assert r.z_gal  == pytest.approx(2.0)
        assert r.halo_mass == pytest.approx(1e12)
        assert r.image_size_px == 64
