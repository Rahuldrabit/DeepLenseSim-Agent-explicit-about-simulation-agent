"""
validators.py — Pure validation functions for simulation parameters.

These functions operate on plain dicts (not Pydantic models) so that the
agent can validate parameters before constructing SimulationParameters.
They are completely stateless and dependency-free, making them easy to unit test.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deeplense_agent.dependencies import AgentDependencies


def validate_simulation_params_dict(
    params: dict,
    deps: "AgentDependencies",
) -> list[str]:
    """Validate a raw parameter dictionary against all DeepLenseSim constraints.

    Args:
        params: Dictionary of parameters (keys matching SimulationParameters fields).
        deps:   AgentDependencies providing runtime limits like max_images_per_run.

    Returns:
        List of human-readable error strings.  Empty list means the parameters
        are valid and SimulationParameters construction will succeed.
    """
    errors: list[str] = []

    # ------------------------------------------------------------------
    # Required: model_config_name
    # ------------------------------------------------------------------
    model_name = params.get("model_config_name")
    if not model_name:
        errors.append(
            "model_config_name is required. "
            f"Fully supported (without prerequisites): {deps.supported_models}. "
            f"Limited support (see notes): {deps.limited_support_models}"
        )
    elif model_name in deps.limited_support_models:
        # Model_III and Model_IV are now in supported_models (moved out of this branch)
        # This block handles any other unknown limited_support_models
        errors.append(
            f"model_config_name '{model_name}' has limited support and cannot "
            "be executed without additional setup."
        )
    elif model_name not in deps.supported_models:
        errors.append(
            f"model_config_name '{model_name}' is not recognised. "
            f"Fully supported: {deps.supported_models}. "
            f"Known-but-limited: {deps.limited_support_models}"
        )

    # ------------------------------------------------------------------
    # Required: substructure_type
    # ------------------------------------------------------------------
    sub_type = params.get("substructure_type")
    valid_sub_types = ["no_sub", "cdm", "axion"]
    if not sub_type:
        errors.append(
            "substructure_type is required. "
            f"Choose from: {valid_sub_types}"
        )
    elif sub_type not in valid_sub_types:
        errors.append(
            f"substructure_type '{sub_type}' is not valid. "
            f"Choose from: {valid_sub_types}"
        )

    # ------------------------------------------------------------------
    # axion_mass: required and in range when substructure_type == axion
    # ------------------------------------------------------------------
    if sub_type == "axion":
        axion_mass = params.get("axion_mass")
        if axion_mass is None:
            errors.append(
                "axion_mass is required when substructure_type is 'axion'. "
                "Provide a value in the range [1e-24, 1e-22] eV."
            )
        else:
            try:
                am_float = float(axion_mass)
                if not (1e-24 <= am_float <= 1e-22):
                    errors.append(
                        f"axion_mass {axion_mass:.2e} is out of the valid range "
                        "[1e-24, 1e-22] eV."
                    )
            except (TypeError, ValueError):
                errors.append(
                    f"axion_mass '{axion_mass}' cannot be converted to a float."
                )

    # ------------------------------------------------------------------
    # Redshift ordering: z_gal must be strictly greater than z_halo
    # ------------------------------------------------------------------
    z_halo = params.get("z_halo", 0.5)
    z_gal  = params.get("z_gal",  1.0)
    try:
        if float(z_gal) <= float(z_halo):
            errors.append(
                f"z_gal ({z_gal}) must be strictly greater than z_halo ({z_halo}): "
                "the source galaxy must be behind the lensing halo."
            )
    except (TypeError, ValueError):
        errors.append("z_halo and z_gal must be numeric values.")

    # ------------------------------------------------------------------
    # n_images ceiling
    # ------------------------------------------------------------------
    n_images = params.get("n_images", 1)
    try:
        n_int = int(n_images)
        if n_int < 1:
            errors.append("n_images must be at least 1.")
        elif n_int > deps.max_images_per_run:
            errors.append(
                f"n_images ({n_int}) exceeds the maximum of {deps.max_images_per_run} "
                "images per run."
            )
    except (TypeError, ValueError):
        errors.append(f"n_images '{n_images}' cannot be converted to an integer.")

    # ------------------------------------------------------------------
    # Cosmological range checks (non-fatal — same ranges as Field constraints)
    # ------------------------------------------------------------------
    range_checks = [
        ("z_halo", z_halo, 0.1, 2.0),
        ("z_gal",  z_gal,  0.2, 5.0),
    ]
    for name, value, lo, hi in range_checks:
        try:
            v = float(value)
            if not (lo <= v <= hi):
                errors.append(
                    f"{name} ({v}) is outside the supported range [{lo}, {hi}]."
                )
        except (TypeError, ValueError):
            pass  # Already caught above

    halo_mass = params.get("halo_mass", 1e12)
    try:
        hm = float(halo_mass)
        if not (1e10 <= hm <= 1e15):
            errors.append(
                f"halo_mass ({hm:.2e}) is outside the supported range "
                "[1e10, 1e15] solar masses."
            )
    except (TypeError, ValueError):
        errors.append(f"halo_mass '{halo_mass}' cannot be converted to a float.")

    return errors


def describe_missing_required_fields(partial: dict, sub_type: str | None) -> list[str]:
    """Return a list of field names that are still required but absent.

    Used by the agent to decide how many clarifying questions remain.
    """
    missing = []
    if not partial.get("model_config_name"):
        missing.append("model_config_name")
    if not partial.get("substructure_type"):
        missing.append("substructure_type")
    if sub_type == "axion" and not partial.get("axion_mass"):
        missing.append("axion_mass")
    return missing
