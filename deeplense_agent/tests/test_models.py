"""
tests/test_models.py — Unit tests for Pydantic model validation logic.

These tests ensure SimulationParameters enforces all constraints, that
PartialParameters can be completed with defaults, and that enum coercion
works for string inputs from the LLM.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from deeplense_agent.models import (
    ModelConfig,
    PartialParameters,
    SimulationParameters,
    SubstructureType,
)


# ---------------------------------------------------------------------------
# Valid construction
# ---------------------------------------------------------------------------

class TestSimulationParametersValid:
    def test_minimal_model_I_no_sub(self):
        p = SimulationParameters(
            model_config_name="Model_I",
            substructure_type="no_sub",
        )
        assert p.model_config_name == ModelConfig.MODEL_I
        assert p.substructure_type == SubstructureType.NO_SUB
        assert p.n_images    == 1
        assert p.halo_mass   == 1e12
        assert p.z_halo      == 0.5
        assert p.z_gal       == 1.0
        assert p.axion_mass  is None
        assert p.output_dir  == "./outputs"

    def test_minimal_model_II_cdm(self):
        p = SimulationParameters(
            model_config_name="Model_II",
            substructure_type="cdm",
        )
        assert p.model_config_name == ModelConfig.MODEL_II
        assert p.substructure_type == SubstructureType.CDM

    def test_axion_with_valid_mass(self):
        p = SimulationParameters(
            model_config_name="Model_I",
            substructure_type="axion",
            axion_mass=1e-23,
        )
        assert p.axion_mass == pytest.approx(1e-23)

    def test_axion_mass_at_lower_boundary(self):
        # 1e-24 is the minimum valid value
        p = SimulationParameters(
            model_config_name="Model_I",
            substructure_type="axion",
            axion_mass=1e-24,
        )
        assert p.axion_mass == pytest.approx(1e-24)

    def test_axion_mass_at_upper_boundary(self):
        p = SimulationParameters(
            model_config_name="Model_I",
            substructure_type="axion",
            axion_mass=1e-22,
        )
        assert p.axion_mass == pytest.approx(1e-22)

    def test_custom_n_images(self):
        p = SimulationParameters(
            model_config_name="Model_I",
            substructure_type="no_sub",
            n_images=50,
        )
        assert p.n_images == 50

    def test_custom_redshifts(self):
        p = SimulationParameters(
            model_config_name="Model_II",
            substructure_type="cdm",
            z_halo=0.3,
            z_gal=2.0,
        )
        assert p.z_halo == pytest.approx(0.3)
        assert p.z_gal  == pytest.approx(2.0)

    def test_axion_mass_string_coercion(self):
        """LLM may pass axion_mass as a string like '1e-23'."""
        p = SimulationParameters(
            model_config_name="Model_I",
            substructure_type="axion",
            axion_mass="1e-23",  # type: ignore[arg-type]
        )
        assert p.axion_mass == pytest.approx(1e-23)

    def test_enum_from_string(self):
        """model_config_name and substructure_type accept string values."""
        p = SimulationParameters(
            model_config_name="Model_II",
            substructure_type="cdm",
        )
        assert isinstance(p.model_config_name, ModelConfig)
        assert isinstance(p.substructure_type, SubstructureType)


# ---------------------------------------------------------------------------
# Cross-field validators
# ---------------------------------------------------------------------------

class TestSimulationParametersCrossFieldValidators:
    def test_z_gal_must_exceed_z_halo(self):
        with pytest.raises(ValidationError, match="z_gal.*must be strictly greater"):
            SimulationParameters(
                model_config_name="Model_I",
                substructure_type="no_sub",
                z_halo=1.0,
                z_gal=0.5,
            )

    def test_z_gal_equal_to_z_halo_is_invalid(self):
        with pytest.raises(ValidationError, match="z_gal.*must be strictly greater"):
            SimulationParameters(
                model_config_name="Model_I",
                substructure_type="no_sub",
                z_halo=0.5,
                z_gal=0.5,
            )

    def test_axion_requires_axion_mass(self):
        with pytest.raises(ValidationError, match="axion_mass is required"):
            SimulationParameters(
                model_config_name="Model_I",
                substructure_type="axion",
                # axion_mass intentionally omitted
            )

    def test_axion_mass_below_minimum(self):
        with pytest.raises(ValidationError):
            SimulationParameters(
                model_config_name="Model_I",
                substructure_type="axion",
                axion_mass=1e-30,   # below 1e-24
            )

    def test_axion_mass_above_maximum(self):
        with pytest.raises(ValidationError):
            SimulationParameters(
                model_config_name="Model_I",
                substructure_type="axion",
                axion_mass=1e-20,   # above 1e-22
            )

    def test_n_images_at_maximum(self):
        """100 is the allowed ceiling."""
        p = SimulationParameters(
            model_config_name="Model_I",
            substructure_type="no_sub",
            n_images=100,
        )
        assert p.n_images == 100

    def test_n_images_above_maximum(self):
        with pytest.raises(ValidationError):
            SimulationParameters(
                model_config_name="Model_I",
                substructure_type="no_sub",
                n_images=101,
            )

    def test_n_images_zero_invalid(self):
        with pytest.raises(ValidationError):
            SimulationParameters(
                model_config_name="Model_I",
                substructure_type="no_sub",
                n_images=0,
            )

    def test_halo_mass_below_minimum(self):
        with pytest.raises(ValidationError):
            SimulationParameters(
                model_config_name="Model_I",
                substructure_type="no_sub",
                halo_mass=1e9,   # below 1e10
            )

    def test_halo_mass_above_maximum(self):
        with pytest.raises(ValidationError):
            SimulationParameters(
                model_config_name="Model_I",
                substructure_type="no_sub",
                halo_mass=1e16,  # above 1e15
            )

    def test_z_halo_below_minimum(self):
        with pytest.raises(ValidationError):
            SimulationParameters(
                model_config_name="Model_I",
                substructure_type="no_sub",
                z_halo=0.05,   # below 0.1
                z_gal=1.0,
            )

    def test_z_gal_above_maximum(self):
        with pytest.raises(ValidationError):
            SimulationParameters(
                model_config_name="Model_I",
                substructure_type="no_sub",
                z_halo=0.5,
                z_gal=6.0,   # above 5.0
            )


# ---------------------------------------------------------------------------
# PartialParameters
# ---------------------------------------------------------------------------

class TestPartialParameters:
    def test_completely_empty(self):
        pp = PartialParameters()
        assert pp.model_config_name is None
        assert pp.missing_fields == []

    def test_to_full_params_all_defaults(self):
        pp = PartialParameters(
            model_config_name=ModelConfig.MODEL_I,
            substructure_type=SubstructureType.NO_SUB,
        )
        p = pp.to_full_params_with_defaults()
        assert p.model_config_name == ModelConfig.MODEL_I
        assert p.n_images  == 1
        assert p.z_halo    == pytest.approx(0.5)
        assert p.z_gal     == pytest.approx(1.0)
        assert p.halo_mass == pytest.approx(1e12)

    def test_to_full_params_preserves_explicit_values(self):
        pp = PartialParameters(
            model_config_name=ModelConfig.MODEL_II,
            substructure_type=SubstructureType.CDM,
            n_images=7,
            z_halo=0.3,
            z_gal=2.0,
        )
        p = pp.to_full_params_with_defaults()
        assert p.model_config_name == ModelConfig.MODEL_II
        assert p.n_images  == 7
        assert p.z_halo    == pytest.approx(0.3)
        assert p.z_gal     == pytest.approx(2.0)

    def test_to_full_params_axion_propagates_mass(self):
        pp = PartialParameters(
            model_config_name=ModelConfig.MODEL_I,
            substructure_type=SubstructureType.AXION,
            axion_mass=5e-23,
        )
        p = pp.to_full_params_with_defaults()
        assert p.axion_mass == pytest.approx(5e-23)

    def test_to_full_params_axion_missing_mass_raises(self):
        pp = PartialParameters(
            model_config_name=ModelConfig.MODEL_I,
            substructure_type=SubstructureType.AXION,
            # axion_mass missing
        )
        with pytest.raises(ValidationError, match="axion_mass is required"):
            pp.to_full_params_with_defaults()
