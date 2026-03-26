"""
models.py — Pydantic models for the DeepLenseSim Agent.

Defines all input/output/intermediate data structures used across the pipeline.

Hierarchical config models (CosmologyConfig, SubstructureConfig, ImagingConfig)
follow the architecture described in the specification.  They are optional
components of SimulationParameters — if omitted, sensible defaults apply.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class SubstructureType(str, Enum):
    """Dark matter substructure type."""
    NO_SUB = "no_sub"
    CDM    = "cdm"
    AXION  = "axion"


class ModelConfig(str, Enum):
    """DeepLenseSim model configuration tier.

    Model_I   — 150×150 px, Gaussian PSF (FWHM=0.087"), pixel=0.05"/px,
                single Sersic source, simple_sim().
    Model_II  — 64×64 px, Euclid VIS instrument, magnitude-based Sersic,
                simple_sim_2().
    Model_III — HST instrument via simple_sim_2().  NOTE: set_instrument('hst')
                is a no-op in the current lens.py (line 329), so this model tier
                cannot produce valid output without an upstream fix.
    Model_IV  — 64×64 px, three-band (g/r/i) Euclid, real galaxy sources
                from Galaxy10_DECals.h5.  Requires the h5 dataset and uses a
                standalone pyHalo + lenstronomy pipeline (bypasses DeepLens class).
    """
    MODEL_I   = "Model_I"
    MODEL_II  = "Model_II"
    MODEL_III = "Model_III"
    MODEL_IV  = "Model_IV"


# ---------------------------------------------------------------------------
# Hierarchical config sub-models
# ---------------------------------------------------------------------------

class CosmologyConfig(BaseModel):
    """Global cosmological parameters passed to DeepLens and pyHalo.

    Defaults match the FlatLambdaCDM cosmology used in the DeepLenseSim scripts.
    Corresponds to the CosmologyConfig contract in the specification.
    """

    H0: float = Field(
        default=70.0,
        ge=50.0,
        le=100.0,
        description="Hubble constant in km/s/Mpc.",
    )
    Om0: float = Field(
        default=0.3,
        ge=0.1,
        le=0.9,
        description="Matter density parameter Omega_m at z=0.",
    )
    z_lens: float = Field(
        default=0.5,
        ge=0.1,
        le=2.0,
        description="Redshift of the lens (dark matter halo).",
    )
    z_source: float = Field(
        default=1.0,
        ge=0.2,
        le=5.0,
        description="Redshift of the source galaxy. Must exceed z_lens.",
    )

    @model_validator(mode="after")
    def validate_source_behind_lens(self) -> "CosmologyConfig":
        if self.z_source <= self.z_lens:
            raise ValueError(
                f"z_source ({self.z_source}) must be strictly greater than "
                f"z_lens ({self.z_lens}): the source must lie behind the lens."
            )
        return self


class SubstructureConfig(BaseModel):
    """Dark matter substructure parameters for the mass function rendering.

    Corresponds to the SubstructureConfig contract in the specification.
    Defaults match the values used in DeepLenseSim's draw_old_cdm_sub_masses().
    """

    dm_type: SubstructureType = Field(
        ...,
        description="Dark matter substructure model.",
    )
    m_low: float = Field(
        default=1e6,
        ge=1e4,
        le=1e10,
        description="Minimum subhalo mass in the SHMF sample (solar masses).",
    )
    m_high: float = Field(
        default=1e10,
        ge=1e6,
        le=1e12,
        description="Maximum subhalo mass in the SHMF sample (solar masses).",
    )
    sigma_sub: float = Field(
        default=25.0,
        ge=1.0,
        le=200.0,
        description="Mean number of subhalos in the field of view (Poisson mean).",
    )
    axion_mass: Optional[float] = Field(
        default=None,
        ge=1e-24,
        le=1e-22,
        description=(
            "Axion particle mass in eV. "
            "Required when dm_type == 'axion'. Range: [1e-24, 1e-22] eV."
        ),
    )

    @field_validator("axion_mass", mode="before")
    @classmethod
    def coerce_axion_scientific_notation(cls, v: object) -> object:
        """Accept string scientific notation from LLM (e.g. '1e-23')."""
        if isinstance(v, str):
            return float(v)
        return v

    @model_validator(mode="after")
    def validate_axion_mass_required(self) -> "SubstructureConfig":
        if self.dm_type == SubstructureType.AXION and self.axion_mass is None:
            raise ValueError(
                "axion_mass is required when dm_type is 'axion'. "
                "Provide a value in [1e-24, 1e-22] eV."
            )
        return self

    @model_validator(mode="after")
    def validate_mass_range_ordering(self) -> "SubstructureConfig":
        if self.m_low >= self.m_high:
            raise ValueError(
                f"m_low ({self.m_low:.2e}) must be less than m_high ({self.m_high:.2e})."
            )
        return self


class ImagingConfig(BaseModel):
    """Imaging and instrument parameters for the simulated observations.

    Corresponds to the ImagingConfig contract in the specification.
    When attached to a SimulationParameters, these override the model-tier defaults.
    """

    num_pixels: Optional[int] = Field(
        default=None,
        ge=32,
        le=512,
        description=(
            "Image size in pixels per axis. Defaults to model-tier standard: "
            "150 for Model_I, 64 for Model_II/III/IV."
        ),
    )
    pixel_scale: Optional[float] = Field(
        default=None,
        ge=0.01,
        le=1.0,
        description=(
            "Pixel scale in arcsec/pixel. Defaults to model-tier standard: "
            "0.05 for Model_I, 0.1 for Model_II/III/IV."
        ),
    )
    noise_rms: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Background noise RMS per pixel. "
            "Default (None) uses the model-tier value (1e-2 for Model_I). "
            "Only effective for Model_I (simple_sim)."
        ),
    )


# ---------------------------------------------------------------------------
# Primary simulation input model
# ---------------------------------------------------------------------------

class SimulationParameters(BaseModel):
    """Validated simulation configuration — single source of truth for a batch run.

    Supports two usage styles:
    1. Flat fields (backward compatible): specify z_halo, z_gal, substructure_type,
       axion_mass, etc. directly on this model.
    2. Hierarchical config (specification style): attach CosmologyConfig,
       SubstructureConfig, and/or ImagingConfig sub-models.  When sub-models are
       provided they take precedence over the corresponding flat fields.
    """

    # -- Required --
    model_config_name: ModelConfig = Field(
        ...,
        description="Which DeepLenseSim model configuration to use.",
    )
    substructure_type: SubstructureType = Field(
        ...,
        description="Dark matter substructure type.",
    )

    # -- Flat optional fields (backward compatible) --
    n_images: int = Field(
        default=1,
        ge=1,
        le=100,
        description="Number of images to generate in this batch.",
    )
    halo_mass: float = Field(
        default=1e12,
        ge=1e10,
        le=1e15,
        description="Main lens halo mass in solar masses.",
    )
    z_halo: float = Field(
        default=0.5,
        ge=0.1,
        le=2.0,
        description="Redshift of the lens (dark matter halo).",
    )
    z_gal: float = Field(
        default=1.0,
        ge=0.2,
        le=5.0,
        description="Redshift of the source (lensed galaxy). Must exceed z_halo.",
    )
    axion_mass: Optional[float] = Field(
        default=None,
        ge=1e-24,
        le=1e-22,
        description=(
            "Axion particle mass in eV. "
            "Required when substructure_type == 'axion'. "
            "Valid range: [1e-24, 1e-22] eV."
        ),
    )
    output_dir: str = Field(
        default="./outputs",
        description="Directory where simulation outputs (PNG, npy, JSON) are saved.",
    )
    galaxy10_path: Optional[str] = Field(
        default=None,
        description=(
            "Path to Galaxy10_DECals.h5 dataset for Model_IV. "
            "If not provided, defaults to ./data/Galaxy10_DECals.h5 and is auto-downloaded if missing."
        ),
    )

    # -- Hierarchical config sub-models (optional, override flat fields when set) --
    cosmology: Optional[CosmologyConfig] = Field(
        default=None,
        description=(
            "Optional CosmologyConfig sub-model.  When provided, z_halo and z_gal "
            "flat fields are updated from cosmology.z_lens and cosmology.z_source "
            "respectively (cosmology takes precedence)."
        ),
    )
    substructure_config: Optional[SubstructureConfig] = Field(
        default=None,
        description=(
            "Optional SubstructureConfig sub-model with fine-grained mass function "
            "parameters (m_low, m_high, sigma_sub).  When provided, substructure_type "
            "and axion_mass flat fields are overridden by the sub-model values."
        ),
    )
    imaging: Optional[ImagingConfig] = Field(
        default=None,
        description=(
            "Optional ImagingConfig sub-model for overriding num_pixels, pixel_scale, "
            "and noise_rms.  Model-tier defaults apply when not provided."
        ),
    )

    # -----------------------------------------------------------------------
    # Cross-field validators
    # -----------------------------------------------------------------------

    @field_validator("axion_mass", mode="before")
    @classmethod
    def coerce_scientific_notation(cls, v: object) -> object:
        """Accept string scientific notation from LLM extraction (e.g., '1e-23')."""
        if isinstance(v, str):
            return float(v)
        return v

    @model_validator(mode="after")
    def apply_hierarchical_overrides(self) -> "SimulationParameters":
        """Apply sub-model values over flat fields when sub-models are present.

        Priority: hierarchical config > flat fields.
        This preserves backward compatibility while supporting the spec's
        structured config approach.
        """
        if self.cosmology is not None:
            # CosmologyConfig overrides flat z_halo and z_gal
            object.__setattr__(self, "z_halo", self.cosmology.z_lens)
            object.__setattr__(self, "z_gal",  self.cosmology.z_source)
        if self.substructure_config is not None:
            # SubstructureConfig overrides flat substructure_type and axion_mass
            object.__setattr__(self, "substructure_type", self.substructure_config.dm_type)
            if self.substructure_config.axion_mass is not None:
                object.__setattr__(self, "axion_mass", self.substructure_config.axion_mass)
        return self

    @model_validator(mode="after")
    def validate_redshift_ordering(self) -> "SimulationParameters":
        if self.z_gal <= self.z_halo:
            raise ValueError(
                f"z_gal ({self.z_gal}) must be strictly greater than "
                f"z_halo ({self.z_halo}): the source must be behind the lens."
            )
        return self

    @model_validator(mode="after")
    def validate_axion_mass_required_for_axion(self) -> "SimulationParameters":
        if self.substructure_type == SubstructureType.AXION and self.axion_mass is None:
            raise ValueError(
                "axion_mass is required when substructure_type is 'axion'. "
                "Provide a value in the range [1e-24, 1e-22] eV."
            )
        return self


# ---------------------------------------------------------------------------
# Partial parameters — used mid-conversation before all fields are known
# ---------------------------------------------------------------------------

class PartialParameters(BaseModel):
    """Holds incompletely extracted simulation parameters.

    Returned by the extract_simulation_parameters tool before the full
    SimulationParameters can be constructed.  The agent uses missing_fields
    and ambiguous_fields to decide which clarifying questions to ask.
    """

    model_config_name: Optional[ModelConfig]      = None
    substructure_type: Optional[SubstructureType] = None
    n_images:          Optional[int]              = None
    halo_mass:         Optional[float]            = None
    z_halo:            Optional[float]            = None
    z_gal:             Optional[float]            = None
    axion_mass:        Optional[float]            = None
    output_dir:        Optional[str]              = None

    # Fields that could not be extracted from the user's request
    missing_fields:    list[str] = Field(default_factory=list)
    # Fields that were found but may be ambiguous (e.g. user said "high redshift")
    ambiguous_fields:  list[str] = Field(default_factory=list)

    def to_full_params_with_defaults(self) -> SimulationParameters:
        """Fill all missing optional fields with defaults and return a validated model.

        Raises ValueError if required fields (model_config_name, substructure_type)
        are still absent after applying defaults.
        """
        return SimulationParameters(
            model_config_name=self.model_config_name or ModelConfig.MODEL_I,
            substructure_type=self.substructure_type or SubstructureType.NO_SUB,
            n_images=self.n_images if self.n_images is not None else 1,
            halo_mass=self.halo_mass if self.halo_mass is not None else 1e12,
            z_halo=self.z_halo if self.z_halo is not None else 0.5,
            z_gal=self.z_gal if self.z_gal is not None else 1.0,
            axion_mass=self.axion_mass,
            output_dir=self.output_dir or "./outputs",
        )


# ---------------------------------------------------------------------------
# Per-image result
# ---------------------------------------------------------------------------

class SingleSimulationResult(BaseModel):
    """Metadata and file paths for a single successfully simulated image.

    Physical lensing metadata fields (theta_E, gamma_ext, kappa_sub) are
    extracted from the DeepLens object after simulation when available.
    """

    image_id:                  str
    image_shape:               tuple[int, ...]
    model_config_name:         ModelConfig
    substructure_type:         SubstructureType
    axion_mass:                Optional[float] = None
    halo_mass:                 float
    z_halo:                    float
    z_gal:                     float
    png_file_path:             str
    npy_file_path:             str
    simulation_time_s:         float
    pixel_scale_arcsec_per_px: float
    image_size_px:             int

    # Physical lensing metadata (extracted from simulation objects when available)
    theta_E:    Optional[float] = Field(
        default=None,
        description="Einstein radius of the main lens in arcseconds.",
    )
    kappa_sub:  Optional[float] = Field(
        default=None,
        description=(
            "Effective convergence contribution from substructure "
            "(approximated as n_subhalos / 100 for point masses)."
        ),
    )
    gamma_ext:  Optional[float] = Field(
        default=None,
        description="External shear magnitude sqrt(gamma1^2 + gamma2^2).",
    )


# ---------------------------------------------------------------------------
# Batch result — agent result_type
# ---------------------------------------------------------------------------

class BatchSimulationResult(BaseModel):
    """Aggregate output for a batch of simulations.

    This is the result_type of the Pydantic AI Agent.  The summary_message
    field is a human-readable string displayed in the CLI.
    """

    n_requested:        int
    n_completed:        int
    n_failed:           int
    results:            list[SingleSimulationResult] = Field(default_factory=list)
    metadata_json_path: str = ""
    total_time_s:       float = 0.0
    errors:             list[str] = Field(default_factory=list)
    output_dir:         str = "./outputs"
    summary_message:    str = ""


# ---------------------------------------------------------------------------
# Clarification request — returned by ask_clarifying_question tool
# ---------------------------------------------------------------------------

class ClarificationRequest(BaseModel):
    """A structured clarifying question the agent should present to the user.

    The ask_clarifying_question tool returns this; the agent uses the
    question_text and options fields to formulate its response to the user.
    question_text == 'USE_DEFAULT' signals that the max-question limit has
    been reached and the agent should fall back to defaults immediately.
    """

    parameter_name: str
    question_text:  str
    options:        Optional[list[str]] = None
    question_index: int = 1
    max_questions:  int = 3
