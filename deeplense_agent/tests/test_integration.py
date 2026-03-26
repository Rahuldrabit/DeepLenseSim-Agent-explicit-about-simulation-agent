"""
tests/test_integration.py — End-to-end integration tests.

These tests verify the full pipeline from SimulationParameters through
SimulationRunner and OutputManager, using mocked DeepLens objects so the
real lenstronomy/pyHalo stack is not required.

For tests involving the Pydantic AI Agent itself (which requires an LLM
API key), see the manual testing instructions in the project README.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest

from deeplense_agent.dependencies import AgentDependencies
from deeplense_agent.models import (
    ModelConfig,
    PartialParameters,
    SimulationParameters,
    SubstructureType,
)
from deeplense_agent.output_manager import OutputManager
from deeplense_agent.validators import validate_simulation_params_dict


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def deps(tmp_path):
    """Return standard AgentDependencies for testing."""
    return AgentDependencies(
        output_dir=str(tmp_path),
        max_images_per_run=100,
        max_clarifications=3,
    )


@pytest.fixture
def fake_runner(tmp_path):
    """Return a SimulationRunner with mocked DeepLens."""
    fake_deeplense_module = ModuleType("deeplense")
    fake_lens_module      = ModuleType("deeplense.lens")
    fake_DeepLens_cls     = MagicMock()
    fake_lens_module.DeepLens = fake_DeepLens_cls
    sys.modules["deeplense"]      = fake_deeplense_module
    sys.modules["deeplense.lens"] = fake_lens_module

    from deeplense_agent.simulator import SimulationRunner
    runner = SimulationRunner.__new__(SimulationRunner)
    runner._DeepLens = fake_DeepLens_cls
    return runner, fake_DeepLens_cls


# ---------------------------------------------------------------------------
# Full pipeline: parameters → validation → simulation → output
# ---------------------------------------------------------------------------

class TestFullPipelineModelI:
    """Model_I no_sub: parameters → validate → simulate → save."""

    def test_no_sub_pipeline(self, tmp_path, deps, fake_runner):
        runner, DeepLensCls = fake_runner

        # Mock DeepLens to return a 150×150 image
        fake_lens = MagicMock()
        fake_lens.image_real = np.random.rand(150, 150).astype(np.float64)
        DeepLensCls.return_value = fake_lens

        # Step 1: Build parameters
        params = SimulationParameters(
            model_config_name="Model_I",
            substructure_type="no_sub",
            n_images=2,
            output_dir=str(tmp_path),
        )

        # Step 2: Validate
        errors = validate_simulation_params_dict(params.model_dump(), deps)
        assert errors == []

        # Step 3: Simulate
        raw_results = runner.run_batch_model_I(params)
        assert len(raw_results) == 2
        assert all(r["success"] for r in raw_results)

        # Step 4: Save
        manager = OutputManager()
        result  = manager.save_batch(raw_results, params)

        assert result.n_completed == 2
        assert result.n_failed    == 0
        assert Path(result.metadata_json_path).exists()
        assert len(list(tmp_path.glob("*.png"))) == 2
        assert len(list(tmp_path.glob("*.npy"))) == 2

        # Verify metadata JSON
        with open(result.metadata_json_path) as f:
            meta = json.load(f)
        assert meta["n_completed"] == 2
        assert meta["parameters"]["model_config_name"] == "Model_I"

    def test_cdm_pipeline(self, tmp_path, deps, fake_runner):
        runner, DeepLensCls = fake_runner
        fake_lens = MagicMock()
        fake_lens.image_real = np.random.rand(150, 150).astype(np.float64)
        DeepLensCls.return_value = fake_lens

        params = SimulationParameters(
            model_config_name="Model_I",
            substructure_type="cdm",
            n_images=1,
            output_dir=str(tmp_path),
        )

        raw_results = runner.run_batch_model_I(params)
        assert raw_results[0]["success"]
        fake_lens.make_old_cdm.assert_called()

        result = OutputManager().save_batch(raw_results, params)
        assert result.n_completed == 1

    def test_axion_pipeline(self, tmp_path, deps, fake_runner):
        runner, DeepLensCls = fake_runner
        fake_lens = MagicMock()
        fake_lens.image_real = np.random.rand(150, 150).astype(np.float64)
        DeepLensCls.return_value = fake_lens

        params = SimulationParameters(
            model_config_name="Model_I",
            substructure_type="axion",
            axion_mass=1e-23,
            n_images=1,
            output_dir=str(tmp_path),
        )

        raw_results = runner.run_batch_model_I(params)
        assert raw_results[0]["success"]
        fake_lens.make_vortex.assert_called_once_with(3e10)

        result = OutputManager().save_batch(raw_results, params)
        assert result.results[0].axion_mass == pytest.approx(1e-23)


class TestFullPipelineModelII:
    """Model_II (Euclid): parameters → validate → simulate → save."""

    def test_euclid_no_sub_pipeline(self, tmp_path, deps, fake_runner):
        runner, DeepLensCls = fake_runner
        fake_lens = MagicMock()
        fake_lens.image_real = np.random.rand(64, 64).astype(np.float64)
        fake_lens.kwargs_single_band = {}
        DeepLensCls.return_value = fake_lens

        params = SimulationParameters(
            model_config_name="Model_II",
            substructure_type="no_sub",
            n_images=3,
            output_dir=str(tmp_path),
        )

        errors = validate_simulation_params_dict(params.model_dump(), deps)
        assert errors == []

        raw_results = runner.run_batch_model_II(params)
        assert len(raw_results) == 3
        assert all(r["success"] for r in raw_results)
        fake_lens.set_instrument.assert_called_with("Euclid")
        fake_lens.simple_sim_2.assert_called()

        result = OutputManager().save_batch(raw_results, params)
        assert result.n_completed == 3
        for r in result.results:
            assert r.image_size_px == 64
            assert r.model_config_name == ModelConfig.MODEL_II


# ---------------------------------------------------------------------------
# PartialParameters → SimulationParameters completion
# ---------------------------------------------------------------------------

class TestPartialParametersCompletion:
    def test_partial_with_all_required_completes(self):
        pp = PartialParameters(
            model_config_name=ModelConfig.MODEL_I,
            substructure_type=SubstructureType.NO_SUB,
        )
        full = pp.to_full_params_with_defaults()
        assert full.model_config_name == ModelConfig.MODEL_I
        assert full.n_images  == 1
        assert full.z_halo    == 0.5
        assert full.halo_mass == 1e12

    def test_partial_axion_with_mass_completes(self):
        pp = PartialParameters(
            model_config_name=ModelConfig.MODEL_II,
            substructure_type=SubstructureType.AXION,
            axion_mass=5e-23,
        )
        full = pp.to_full_params_with_defaults()
        assert full.axion_mass == pytest.approx(5e-23)

    def test_partial_with_custom_redshifts_completes(self):
        pp = PartialParameters(
            model_config_name=ModelConfig.MODEL_I,
            substructure_type=SubstructureType.CDM,
            z_halo=0.3,
            z_gal=2.0,
        )
        full = pp.to_full_params_with_defaults()
        assert full.z_halo == pytest.approx(0.3)
        assert full.z_gal  == pytest.approx(2.0)

    def test_minimal_partial_uses_all_defaults(self):
        """If nothing is provided, defaults to Model_I / no_sub."""
        pp = PartialParameters()
        full = pp.to_full_params_with_defaults()
        assert full.model_config_name == ModelConfig.MODEL_I
        assert full.substructure_type == SubstructureType.NO_SUB


# ---------------------------------------------------------------------------
# Validation integration
# ---------------------------------------------------------------------------

class TestValidationIntegration:
    def test_valid_params_pass(self, deps):
        params = {
            "model_config_name": "Model_I",
            "substructure_type": "no_sub",
        }
        errors = validate_simulation_params_dict(params, deps)
        assert errors == []

    def test_invalid_redshifts_caught(self, deps):
        params = {
            "model_config_name": "Model_I",
            "substructure_type": "no_sub",
            "z_halo": 2.0,
            "z_gal": 0.5,
        }
        errors = validate_simulation_params_dict(params, deps)
        assert any("z_gal" in e for e in errors)

    def test_missing_model_caught(self, deps):
        params = {"substructure_type": "cdm"}
        errors = validate_simulation_params_dict(params, deps)
        assert any("model_config_name" in e for e in errors)

    def test_axion_without_mass_caught(self, deps):
        params = {
            "model_config_name": "Model_I",
            "substructure_type": "axion",
        }
        errors = validate_simulation_params_dict(params, deps)
        assert any("axion_mass" in e for e in errors)

    def test_n_images_above_max_caught(self, deps):
        deps.max_images_per_run = 10
        params = {
            "model_config_name": "Model_I",
            "substructure_type": "no_sub",
            "n_images": 50,
        }
        errors = validate_simulation_params_dict(params, deps)
        assert any("n_images" in e for e in errors)

    def test_unsupported_model_caught(self, deps):
        """Model_III is known-but-limited: validator returns a descriptive HST error."""
        params = {
            "model_config_name": "Model_III",
            "substructure_type": "no_sub",
        }
        errors = validate_simulation_params_dict(params, deps)
        # Model_III should produce an error mentioning the HST no-op limitation
        assert len(errors) > 0
        assert any("Model_III" in e or "HST" in e or "no-op" in e for e in errors)

    def test_completely_unknown_model_caught(self, deps):
        """A model name not in supported_models or limited_support_models is rejected."""
        params = {
            "model_config_name": "Model_X",
            "substructure_type": "no_sub",
        }
        errors = validate_simulation_params_dict(params, deps)
        assert any("not recognised" in e or "not supported" in e for e in errors)


# ---------------------------------------------------------------------------
# Error handling in pipeline
# ---------------------------------------------------------------------------

class TestErrorHandling:
    def test_simulation_failure_produces_partial_output(self, tmp_path, fake_runner):
        """When some images fail, the pipeline should still save the successful ones."""
        runner, DeepLensCls = fake_runner

        call_count = [0]
        good_lens = MagicMock()
        good_lens.image_real = np.random.rand(150, 150).astype(np.float64)

        def factory(**kwargs):
            call_count[0] += 1
            if call_count[0] == 2:
                raise RuntimeError("sporadic failure")
            return good_lens

        DeepLensCls.side_effect = factory

        params      = SimulationParameters(
            model_config_name="Model_I",
            substructure_type="no_sub",
            n_images=3,
            output_dir=str(tmp_path),
        )
        raw_results = runner.run_batch_model_I(params)
        result      = OutputManager().save_batch(raw_results, params)

        assert result.n_completed == 2
        assert result.n_failed    == 1
        assert len(result.errors) == 1
        assert len(list(tmp_path.glob("*.png"))) == 2
        assert len(list(tmp_path.glob("*.npy"))) == 2
