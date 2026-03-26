"""
tests/test_simulator.py — Unit tests for SimulationRunner.

All tests use unittest.mock to replace DeepLens with a MagicMock, so the
real DeepLenseSim/pyHalo libraries are NOT imported during testing.  This
makes the tests fast, deterministic, and dependency-free.
"""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock, patch, call

import numpy as np
import pytest

from deeplense_agent.models import ModelConfig, SimulationParameters, SubstructureType
from deeplense_agent.simulator import SimulationConfigError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_params(**overrides) -> SimulationParameters:
    defaults = dict(
        model_config_name="Model_I",
        substructure_type="no_sub",
        n_images=1,
        z_halo=0.5,
        z_gal=1.0,
        halo_mass=1e12,
        output_dir="./test_outputs",
    )
    defaults.update(overrides)
    return SimulationParameters(**defaults)


def _make_fake_lens(image_shape=(150, 150)) -> MagicMock:
    """Return a MagicMock that mimics a DeepLens instance."""
    fake = MagicMock()
    fake.image_real = np.random.rand(*image_shape).astype(np.float64)
    # Ensure kwargs_single_band is present so set_instrument guard passes
    fake.kwargs_single_band = {}
    return fake


# ---------------------------------------------------------------------------
# Fixture: patch DeepLens import inside simulator.py
# ---------------------------------------------------------------------------

@pytest.fixture
def patched_runner(tmp_path):
    """Return a SimulationRunner whose _DeepLens is a MagicMock factory."""
    # Insert dummy modules so the `from deeplense.lens import DeepLens` import
    # inside SimulationRunner.__init__ succeeds without the real package.
    fake_deeplense_module = ModuleType("deeplense")
    fake_lens_module      = ModuleType("deeplense.lens")
    fake_DeepLens_cls     = MagicMock()
    fake_lens_module.DeepLens = fake_DeepLens_cls
    sys.modules.setdefault("deeplense", fake_deeplense_module)
    sys.modules.setdefault("deeplense.lens", fake_lens_module)

    from deeplense_agent.simulator import SimulationRunner  # noqa: PLC0415
    runner = SimulationRunner.__new__(SimulationRunner)      # bypass __init__
    runner._DeepLens = fake_DeepLens_cls
    return runner, fake_DeepLens_cls


# ---------------------------------------------------------------------------
# Model_I — no_sub
# ---------------------------------------------------------------------------

class TestModelINoSub:
    def test_calls_correct_methods(self, patched_runner):
        runner, DeepLensCls = patched_runner
        fake_lens = _make_fake_lens(image_shape=(150, 150))
        DeepLensCls.return_value = fake_lens

        params = _make_params(substructure_type="no_sub")
        image  = runner.run_single_model_I(params)

        fake_lens.make_single_halo.assert_called_once_with(1e12)
        fake_lens.make_no_sub.assert_called_once()
        fake_lens.make_source_light.assert_called_once()
        fake_lens.simple_sim.assert_called_once()
        assert image.shape == (150, 150)

    def test_returns_copy_not_reference(self, patched_runner):
        runner, DeepLensCls = patched_runner
        fake_lens = _make_fake_lens(image_shape=(150, 150))
        DeepLensCls.return_value = fake_lens

        params = _make_params(substructure_type="no_sub")
        image  = runner.run_single_model_I(params)

        # Modifying the returned copy should not affect the mock's attribute
        image[:] = 999
        assert fake_lens.image_real[0, 0] != 999


# ---------------------------------------------------------------------------
# Model_I — cdm
# ---------------------------------------------------------------------------

class TestModelICdm:
    def test_calls_make_old_cdm(self, patched_runner):
        runner, DeepLensCls = patched_runner
        fake_lens = _make_fake_lens()
        DeepLensCls.return_value = fake_lens

        params = _make_params(substructure_type="cdm")
        runner.run_single_model_I(params)

        fake_lens.make_old_cdm.assert_called_once()
        fake_lens.make_no_sub.assert_not_called()
        fake_lens.make_vortex.assert_not_called()


# ---------------------------------------------------------------------------
# Model_I — axion
# ---------------------------------------------------------------------------

class TestModelIAxion:
    def test_calls_make_vortex(self, patched_runner):
        runner, DeepLensCls = patched_runner
        fake_lens = _make_fake_lens()
        DeepLensCls.return_value = fake_lens

        params = _make_params(substructure_type="axion", axion_mass=1e-23)
        runner.run_single_model_I(params)

        fake_lens.make_vortex.assert_called_once_with(3e10)

    def test_passes_axion_mass_to_deeplens_constructor(self, patched_runner):
        runner, DeepLensCls = patched_runner
        DeepLensCls.return_value = _make_fake_lens()

        params = _make_params(substructure_type="axion", axion_mass=5e-23)
        runner.run_single_model_I(params)

        DeepLensCls.assert_called_once_with(
            axion_mass=pytest.approx(5e-23),
            z_halo=pytest.approx(0.5),
            z_gal=pytest.approx(1.0),
        )

    def test_missing_axion_mass_raises_config_error(self, patched_runner):
        """axion_mass=None should never reach run_single because SimulationParameters
        validation prevents it, but the simulator has a guard too."""
        runner, DeepLensCls = patched_runner
        DeepLensCls.return_value = _make_fake_lens()

        # Bypass Pydantic: manually create an invalid params object
        params = SimulationParameters.__new__(SimulationParameters)
        object.__setattr__(params, "model_config_name", ModelConfig.MODEL_I)
        object.__setattr__(params, "substructure_type", SubstructureType.AXION)
        object.__setattr__(params, "axion_mass", None)
        object.__setattr__(params, "n_images", 1)
        object.__setattr__(params, "halo_mass", 1e12)
        object.__setattr__(params, "z_halo", 0.5)
        object.__setattr__(params, "z_gal", 1.0)
        object.__setattr__(params, "output_dir", "./outputs")

        with pytest.raises(SimulationConfigError, match="axion_mass must be provided"):
            runner._apply_substructure(MagicMock(), params)


# ---------------------------------------------------------------------------
# Model_II
# ---------------------------------------------------------------------------

class TestModelII:
    def _make_model_II_lens(self):
        """Make a fake lens with kwargs_single_band present (required for guard)."""
        fake = _make_fake_lens(image_shape=(64, 64))
        fake.kwargs_single_band = {"some": "config"}
        return fake

    def test_calls_euclid_instrument(self, patched_runner):
        runner, DeepLensCls = patched_runner
        DeepLensCls.return_value = self._make_model_II_lens()

        params = _make_params(model_config_name="Model_II", substructure_type="no_sub")
        image  = runner.run_single_model_II(params)

        # Must use capital-E 'Euclid' — verified from Model_II source scripts
        DeepLensCls.return_value.set_instrument.assert_called_once_with("Euclid")
        DeepLensCls.return_value.make_source_light_mag.assert_called_once()
        DeepLensCls.return_value.simple_sim_2.assert_called_once()
        assert image.shape == (64, 64)

    def test_raises_config_error_if_kwargs_single_band_missing(self, patched_runner):
        """If set_instrument doesn't set kwargs_single_band (e.g. HST no-op),
        a SimulationConfigError must be raised before simple_sim_2 is called."""
        runner, DeepLensCls = patched_runner
        fake_lens = _make_fake_lens(image_shape=(64, 64))
        # Remove kwargs_single_band to simulate the HST no-op bug
        del fake_lens.kwargs_single_band
        DeepLensCls.return_value = fake_lens

        params = _make_params(model_config_name="Model_II", substructure_type="no_sub")
        with pytest.raises(SimulationConfigError, match="kwargs_single_band"):
            runner.run_single_model_II(params)

        fake_lens.simple_sim_2.assert_not_called()


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

class TestBatchRunner:
    def test_batch_returns_correct_count(self, patched_runner):
        runner, DeepLensCls = patched_runner
        DeepLensCls.return_value = _make_fake_lens()

        params  = _make_params(n_images=5, substructure_type="no_sub")
        results = runner.run_batch_model_I(params)

        assert len(results) == 5
        assert all(r["success"] for r in results)

    def test_batch_continues_after_failure(self, patched_runner):
        """A failure on image N should not abort images N+1, N+2, ..."""
        runner, DeepLensCls = patched_runner

        good_lens = _make_fake_lens()
        bad_lens  = MagicMock()
        bad_lens.make_single_halo.side_effect = RuntimeError("lenstronomy crash")

        call_count = [0]

        def lens_factory(**kwargs):
            call_count[0] += 1
            # Fail on the 2nd call only
            return bad_lens if call_count[0] == 2 else good_lens

        DeepLensCls.side_effect = lens_factory

        params  = _make_params(n_images=3, substructure_type="no_sub")
        results = runner.run_batch_model_I(params)

        assert len(results) == 3
        assert results[0]["success"] is True
        assert results[1]["success"] is False
        assert "lenstronomy crash" in results[1]["error_message"]
        assert results[2]["success"] is True

    def test_batch_records_simulation_time(self, patched_runner):
        runner, DeepLensCls = patched_runner
        DeepLensCls.return_value = _make_fake_lens()

        params  = _make_params(n_images=2)
        results = runner.run_batch_model_I(params)

        for r in results:
            assert r["simulation_time_s"] >= 0.0

    def test_batch_model_I_metadata(self, patched_runner):
        runner, DeepLensCls = patched_runner
        DeepLensCls.return_value = _make_fake_lens()

        params  = _make_params(n_images=1)
        results = runner.run_batch_model_I(params)

        r = results[0]
        assert r["image_size_px"] == 150
        assert r["pixel_scale_arcsec_per_px"] == pytest.approx(0.05)

    def test_batch_model_II_metadata(self, patched_runner):
        runner, DeepLensCls = patched_runner
        fake = _make_fake_lens(image_shape=(64, 64))
        fake.kwargs_single_band = {}
        DeepLensCls.return_value = fake

        params  = _make_params(model_config_name="Model_II", n_images=1)
        results = runner.run_batch_model_II(params)

        r = results[0]
        assert r["image_size_px"] == 64
        assert r["pixel_scale_arcsec_per_px"] == pytest.approx(0.1)

    def test_all_failed_batch_still_returns_all_records(self, patched_runner):
        runner, DeepLensCls = patched_runner
        DeepLensCls.side_effect = RuntimeError("always fails")

        params  = _make_params(n_images=4)
        results = runner.run_batch_model_I(params)

        assert len(results) == 4
        assert all(not r["success"] for r in results)
        assert all(r["image_array"] is None for r in results)
