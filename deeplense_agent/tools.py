"""
tools.py — Pydantic AI tool functions for the DeepLenseSim Agent.

All tools receive a RunContext[AgentDependencies] as their first argument,
giving them access to runtime dependencies (output path, limits, counters).

Architecture note:
  In pydantic-ai, the LLM calls tools by providing JSON-serializable arguments.
  The Python body executes locally and returns a result (also serializable)
  back to the LLM.  Because numpy arrays cannot traverse the LLM boundary,
  the simulation run AND save are combined into a single tool.

Tool workflow (as specified in agent.py system prompt):
  1. extract_simulation_parameters  — LLM provides extracted fields → dict
  2. ask_clarifying_question        — per missing required field (≤ max)
  3. validate_parameters            — check all constraints → (bool, errors)
  4. run_and_save_simulation        — execute batch + write PNG/npy/JSON → dict
"""

from __future__ import annotations

import importlib
import os
from typing import Optional

from pydantic_ai import RunContext

from deeplense_agent.dependencies import AgentDependencies
from deeplense_agent.models import (
    BatchSimulationResult,
    ClarificationRequest,
    ModelConfig,
    PartialParameters,
    SimulationParameters,
    SubstructureType,
)
from deeplense_agent.output_manager import OutputManager
from deeplense_agent.simulator import SimulationRunner
from deeplense_agent.validators import validate_simulation_params_dict


# ---------------------------------------------------------------------------
# Tool 0: prepare_environment
# ---------------------------------------------------------------------------

async def prepare_environment(
    ctx: RunContext[AgentDependencies],
) -> dict:
    """Check that all required packages and repository paths are available.

    Call this tool first when starting a new session to verify the simulation
    environment is correctly configured.  It does NOT install anything —
    it reports the availability of each dependency and path so the user can
    take corrective action if something is missing.

    Checks performed:
    - Required Python packages: pydantic_ai, lenstronomy, numpy, astropy,
      matplotlib, h5py, PIL (Pillow)
    - Optional packages: colossus (used by pyHalo internally)
    - DeepLenseSim repository path (lens.py presence)
    - pyHalo repository path
    - Galaxy10_DECals.h5 dataset path (required only for Model_IV)

    Args:
        ctx: RunContext carrying AgentDependencies.

    Returns:
        Dictionary with:
          all_required_ok (bool)  — True if all required deps are present
          packages (dict)         — package_name -> 'ok' | 'missing'
          paths (dict)            — path_name -> 'ok' | 'missing'
          summary (str)           — human-readable status
    """
    required_packages = [
        "pydantic_ai", "lenstronomy", "numpy", "astropy",
        "matplotlib", "h5py", "PIL",
    ]
    optional_packages = ["colossus", "pyHalo"]

    pkg_status: dict[str, str] = {}
    for pkg in required_packages:
        import_name = "PIL" if pkg == "PIL" else pkg
        try:
            importlib.import_module(import_name)
            pkg_status[pkg] = "ok"
        except ImportError:
            pkg_status[pkg] = "missing"

    for pkg in optional_packages:
        import_name = "pyHalo" if pkg == "pyHalo" else pkg
        try:
            importlib.import_module(import_name)
            pkg_status[f"{pkg} (optional)"] = "ok"
        except ImportError:
            pkg_status[f"{pkg} (optional)"] = "missing"

    # Check filesystem paths
    deeplensesim_lens = os.path.join(ctx.deps.deeplensesim_path, "deeplense", "lens.py")
    path_status: dict[str, str] = {
        "DeepLenseSim repo": "ok" if os.path.isfile(deeplensesim_lens) else "missing",
        "pyHalo repo":       "ok" if os.path.isdir(ctx.deps.pyhalo_path) else "missing",
        "Galaxy10_DECals.h5 (Model_IV only)": (
            "ok" if ctx.deps.galaxy10_path and os.path.isfile(ctx.deps.galaxy10_path)
            else "missing (not needed for Model_I/II)"
        ),
    }

    required_ok = (
        all(v == "ok" for v in pkg_status.values() if "(optional)" not in k
            for k in [v]  # noqa: B023
        )
        and path_status["DeepLenseSim repo"] == "ok"
        and path_status["pyHalo repo"] == "ok"
    )
    # Simpler check without the generator complexity
    missing_required = [
        f"{k}: {v}" for k, v in pkg_status.items()
        if v == "missing" and "(optional)" not in k
    ]
    missing_paths = [
        f"{k}: {v}" for k, v in path_status.items()
        if "missing" in v and "Model_IV only" not in v
    ]
    all_required_ok = not missing_required and not missing_paths

    if all_required_ok:
        summary = (
            "Environment is ready. All required packages are installed and "
            "both DeepLenseSim and pyHalo paths are accessible. "
            "Models I, II, and III can run immediately. "
            "Model IV will auto-download Galaxy10_DECals.h5 (~1 GB) on first run."
        )
    else:
        problems = missing_required + missing_paths
        summary = (
            f"Environment has {len(problems)} issue(s): " +
            "; ".join(problems[:3]) +
            ("." if len(problems) <= 3 else " (and more — see packages/paths dicts).")
        )

    return {
        "all_required_ok": all_required_ok,
        "packages": pkg_status,
        "paths": path_status,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Lazy runner cache — avoids re-importing DeepLens on every tool call
# ---------------------------------------------------------------------------

_runner_cache: Optional[SimulationRunner] = None


def _get_runner(deps: AgentDependencies) -> SimulationRunner:
    global _runner_cache
    if _runner_cache is None:
        _runner_cache = SimulationRunner(
            deeplensesim_path=deps.deeplensesim_path,
            pyhalo_path=deps.pyhalo_path,
        )
    return _runner_cache


# ---------------------------------------------------------------------------
# Tool 1: extract_simulation_parameters
# ---------------------------------------------------------------------------

async def extract_simulation_parameters(
    ctx: RunContext[AgentDependencies],
    model_config_name: Optional[str] = None,
    substructure_type: Optional[str] = None,
    n_images: Optional[int] = None,
    halo_mass: Optional[float] = None,
    z_halo: Optional[float] = None,
    z_gal: Optional[float] = None,
    axion_mass: Optional[float] = None,
    output_dir: Optional[str] = None,
) -> dict:
    """Extract and record simulation parameters from the user's request.

    The LLM should call this tool with every parameter it could identify
    from the user's natural-language prompt.  Pass None for any parameter
    the user did not mention.

    Parameter mapping guidance:
      "Model I / Model_I / model 1 / high-res"     → model_config_name="Model_I"
      "Model II / Model_II / Euclid / model 2"     → model_config_name="Model_II"
      "Model III / HST"                            → model_config_name="Model_III" (limited)
      "Model IV / real galaxies / DECaLS"          → model_config_name="Model_IV" (limited)
      "no substructure / smooth / control"          → substructure_type="no_sub"
      "CDM / cold dark matter / subhalos"           → substructure_type="cdm"
      "axion / ULDM / ultralight / vortex"          → substructure_type="axion"
      Numeric values for n_images, halo_mass, z_halo, z_gal, axion_mass.

    Args:
        ctx:               RunContext carrying AgentDependencies.
        model_config_name: One of Model_I/II (supported) or Model_III/IV (limited).
        substructure_type: "no_sub", "cdm", or "axion", or None if not specified.
        n_images:          Number of images to generate (1-100), or None.
        halo_mass:         Main halo mass in solar masses, or None.
        z_halo:            Lens redshift, or None.
        z_gal:             Source galaxy redshift, or None.
        axion_mass:        Axion particle mass in eV (required if axion), or None.
        output_dir:        Output directory path, or None.

    Returns:
        Dictionary with all extracted fields, plus 'missing_fields' listing
        any required fields that are still absent.
    """
    missing_fields: list[str] = []
    if not model_config_name:
        missing_fields.append("model_config_name")
    if not substructure_type:
        missing_fields.append("substructure_type")
    if substructure_type == "axion" and axion_mass is None:
        missing_fields.append("axion_mass")

    return {
        "model_config_name": model_config_name,
        "substructure_type": substructure_type,
        "n_images": n_images,
        "halo_mass": halo_mass,
        "z_halo": z_halo,
        "z_gal": z_gal,
        "axion_mass": axion_mass,
        "output_dir": output_dir or ctx.deps.output_dir,
        "missing_fields": missing_fields,
        "status": "complete" if not missing_fields else "incomplete",
    }


# ---------------------------------------------------------------------------
# Tool 2.5: confirm_simulation_plan  (approval gate)
# ---------------------------------------------------------------------------

async def confirm_simulation_plan(
    ctx: RunContext[AgentDependencies],
    model_config_name: str,
    substructure_type: str,
    n_images: int = 1,
    halo_mass: float = 1e12,
    z_halo: float = 0.5,
    z_gal: float = 1.0,
    axion_mass: Optional[float] = None,
    output_dir: Optional[str] = None,
) -> dict:
    """Present a summary of the planned simulation for user review before execution.

    This implements the Human-in-the-Loop (HITL) approval gate specified in the
    architecture.  Call this tool AFTER validate_parameters has returned is_valid=True
    and BEFORE calling run_and_save_simulation.

    The agent should present the returned confirmation_message to the user and
    stop its turn, waiting for the user's explicit approval (e.g. 'yes', 'go ahead',
    'confirm') before proceeding to run_and_save_simulation.

    Args:
        ctx:               RunContext carrying AgentDependencies.
        model_config_name: Validated model configuration name.
        substructure_type: Validated substructure type.
        n_images:          Number of images to generate.
        halo_mass:         Main halo mass in solar masses.
        z_halo:            Lens redshift.
        z_gal:             Source galaxy redshift.
        axion_mass:        Axion mass in eV (for axion substructure only).
        output_dir:        Directory where outputs will be saved.

    Returns:
        Dictionary with:
          confirmation_message (str) — present this to the user and await approval
          plan_summary (dict)        — structured summary of what will be executed
          estimated_time_note (str)  — rough time estimate for the user
    """
    effective_output_dir = output_dir or ctx.deps.output_dir

    # Rough per-image time estimates (seconds) based on observed performance
    time_per_image = {
        "Model_I":  15.0,  # ~5 s CDM init + ~10 s ray-tracing
        "Model_II": 12.0,  # Euclid SimAPI render
        "Model_III": 12.0,  # HST SimAPI render (same as Model_II)
        "Model_IV":  25.0,  # 3x band SimAPI renders + pyHalo CDM/ULDM realization
    }
    est_s = time_per_image.get(model_config_name, 15.0) * n_images
    if est_s < 60:
        time_note = f"approximately {est_s:.0f} seconds"
    else:
        time_note = f"approximately {est_s / 60:.1f} minutes"

    axion_note = f", axion mass: {axion_mass:.2e} eV" if axion_mass else ""
    plan = {
        "model_config_name": model_config_name,
        "substructure_type": substructure_type,
        "n_images": n_images,
        "halo_mass_msun": halo_mass,
        "z_halo": z_halo,
        "z_gal": z_gal,
        "axion_mass_eV": axion_mass,
        "output_dir": effective_output_dir,
    }
    msg = (
        f"Simulation plan ready for your approval:\n"
        f"  Model         : {model_config_name}\n"
        f"  Substructure  : {substructure_type}{axion_note}\n"
        f"  Images        : {n_images}\n"
        f"  Lens redshift : z_halo = {z_halo}\n"
        f"  Source redshift: z_gal = {z_gal}\n"
        f"  Halo mass     : {halo_mass:.2e} M☉\n"
        f"  Output dir    : {effective_output_dir}\n"
        f"  Estimated time: {time_note}\n"
        f"\nType 'yes' / 'go ahead' / 'confirm' to start the simulation, "
        f"or describe any changes you'd like to make."
    )
    return {
        "confirmation_message": msg,
        "plan_summary": plan,
        "estimated_time_note": time_note,
        "requires_user_approval": True,
    }


# ---------------------------------------------------------------------------
# Tool 3: validate_parameters
# ---------------------------------------------------------------------------

async def validate_parameters(
    ctx: RunContext[AgentDependencies],
    model_config_name: str,
    substructure_type: str,
    n_images: int = 1,
    halo_mass: float = 1e12,
    z_halo: float = 0.5,
    z_gal: float = 1.0,
    axion_mass: Optional[float] = None,
    output_dir: Optional[str] = None,
) -> dict:
    """Validate simulation parameters against all DeepLenseSim constraints.

    Call this tool after all required parameters have been collected
    (via extract_simulation_parameters and/or ask_clarifying_question).

    Checks performed:
    - model_config_name is "Model_I" or "Model_II"
    - substructure_type is "no_sub", "cdm", or "axion"
    - axion_mass in [1e-24, 1e-22] eV when substructure_type == "axion"
    - z_gal > z_halo (source behind lens)
    - n_images in [1, max_images_per_run]
    - halo_mass in [1e10, 1e15] solar masses

    Args:
        ctx:               RunContext carrying AgentDependencies.
        model_config_name: "Model_I" or "Model_II".
        substructure_type: "no_sub", "cdm", or "axion".
        n_images:          Number of images (default 1).
        halo_mass:         Halo mass in solar masses (default 1e12).
        z_halo:            Lens redshift (default 0.5).
        z_gal:             Source redshift (default 1.0).
        axion_mass:        Axion mass in eV (required for axion).
        output_dir:        Output directory path.

    Returns:
        Dictionary with 'is_valid' (bool) and 'errors' (list of strings).
    """
    params_dict = {
        "model_config_name": model_config_name,
        "substructure_type": substructure_type,
        "n_images": n_images,
        "halo_mass": halo_mass,
        "z_halo": z_halo,
        "z_gal": z_gal,
        "axion_mass": axion_mass,
    }
    errors = validate_simulation_params_dict(params_dict, ctx.deps)
    return {"is_valid": len(errors) == 0, "errors": errors}


# ---------------------------------------------------------------------------
# Tool 3: run_and_save_simulation
# ---------------------------------------------------------------------------

async def run_and_save_simulation(
    ctx: RunContext[AgentDependencies],
    model_config_name: str,
    substructure_type: str,
    n_images: int = 1,
    halo_mass: float = 1e12,
    z_halo: float = 0.5,
    z_gal: float = 1.0,
    axion_mass: Optional[float] = None,
    output_dir: Optional[str] = None,
) -> dict:
    """Execute simulations and save all outputs (PNG, npy, metadata JSON).

    This is the main execution tool. Call it ONLY after validate_parameters
    returned is_valid=True.

    It combines simulation execution and file saving into one step because
    intermediate numpy arrays cannot pass through the LLM boundary.

    For Model_I:  150×150 px, Gaussian PSF, Poisson+background noise.
    For Model_II: 64×64 px, Euclid VIS instrument, SimAPI-based.

    Each image that fails is recorded but does not abort the batch.
    All successful images are saved as PNG (log-scaled inferno) and npy.

    Args:
        ctx:               RunContext carrying AgentDependencies.
        model_config_name: "Model_I" or "Model_II".
        substructure_type: "no_sub", "cdm", or "axion".
        n_images:          Number of images to generate (1-100, default 1).
        halo_mass:         Main halo mass in solar masses (default 1e12).
        z_halo:            Lens redshift (default 0.5).
        z_gal:             Source galaxy redshift (default 1.0).
        axion_mass:        Axion mass in eV (only for axion substructure).
        output_dir:        Directory path for saving outputs.

    Returns:
        Dictionary containing:
          n_requested, n_completed, n_failed, total_time_s,
          output_dir, metadata_json_path, summary_message,
          errors (list of error strings),
          images (list of per-image metadata dicts with file paths).
    """
    effective_output_dir = output_dir or ctx.deps.output_dir

    # Build validated SimulationParameters
    try:
        params = SimulationParameters(
            model_config_name=model_config_name,
            substructure_type=substructure_type,
            n_images=n_images,
            halo_mass=halo_mass,
            z_halo=z_halo,
            z_gal=z_gal,
            axion_mass=axion_mass,
            output_dir=effective_output_dir,
        )
    except Exception as exc:
        return {
            "n_requested": n_images,
            "n_completed": 0,
            "n_failed": n_images,
            "total_time_s": 0.0,
            "errors": [f"Parameter validation failed: {exc}"],
            "output_dir": effective_output_dir,
            "metadata_json_path": "",
            "summary_message": f"Simulation aborted: {exc}",
            "images": [],
        }

    # Run simulation
    runner = _get_runner(ctx.deps)
    if params.model_config_name == ModelConfig.MODEL_I:
        raw_results = runner.run_batch_model_I(params)
    elif params.model_config_name == ModelConfig.MODEL_II:
        raw_results = runner.run_batch_model_II(params)
    elif params.model_config_name == ModelConfig.MODEL_III:
        raw_results = runner.run_batch_model_III(params)
    elif params.model_config_name == ModelConfig.MODEL_IV:
        raw_results = runner.run_batch_model_IV(params)
    else:
        return {
            "n_requested": n_images,
            "n_completed": 0,
            "n_failed": n_images,
            "total_time_s": 0.0,
            "errors": [f"Unsupported model: {model_config_name}"],
            "output_dir": effective_output_dir,
            "metadata_json_path": "",
            "summary_message": f"Unsupported model configuration: {model_config_name}",
            "images": [],
        }

    # Save outputs
    manager = OutputManager()
    batch_result = manager.save_batch(raw_results, params)

    # Convert to serializable dict for the LLM
    return {
        "n_requested": batch_result.n_requested,
        "n_completed": batch_result.n_completed,
        "n_failed": batch_result.n_failed,
        "total_time_s": batch_result.total_time_s,
        "errors": batch_result.errors,
        "output_dir": batch_result.output_dir,
        "metadata_json_path": batch_result.metadata_json_path,
        "summary_message": batch_result.summary_message,
        "images": [
            {
                "image_id": r.image_id,
                "image_shape": list(r.image_shape),
                "png_file_path": r.png_file_path,
                "npy_file_path": r.npy_file_path,
                "simulation_time_s": r.simulation_time_s,
                "pixel_scale_arcsec_per_px": r.pixel_scale_arcsec_per_px,
                "image_size_px": r.image_size_px,
                # Physical lensing metadata
                "theta_E": r.theta_E,
                "kappa_sub": r.kappa_sub,
                "gamma_ext": r.gamma_ext,
            }
            for r in batch_result.results
        ],
    }


# ---------------------------------------------------------------------------
# Tool 4: ask_clarifying_question
# ---------------------------------------------------------------------------

async def ask_clarifying_question(
    ctx: RunContext[AgentDependencies],
    parameter_name: str,
    question_text: str,
    options: Optional[list[str]] = None,
) -> dict:
    """Ask the user a clarifying question about a missing or ambiguous parameter.

    This tool increments the clarification counter.  When the counter exceeds
    max_clarifications, it returns question_text='USE_DEFAULT' to signal
    that the agent should apply default values and proceed.

    Rules:
    - Ask AT MOST ONE question per tool call.
    - ONLY ask about: model_config_name, substructure_type, or axion_mass.
    - NEVER ask about: n_images, z_halo, z_gal, halo_mass, output_dir.
    - After receiving the answer, proceed with the workflow; do NOT call
      this tool again for the same parameter.

    Args:
        ctx:            RunContext (mutates clarification_count on deps).
        parameter_name: Field name being clarified (e.g., 'model_config_name').
        question_text:  The question to present to the user.
        options:        Optional list of valid choices (e.g., ['Model_I', 'Model_II']).

    Returns:
        Dictionary with parameter_name, question_text, options, question_index,
        and max_questions.  If question_text == 'USE_DEFAULT', apply defaults.
    """
    ctx.deps.clarification_count += 1
    if ctx.deps.clarification_count > ctx.deps.max_clarifications:
        return {
            "parameter_name": parameter_name,
            "question_text": "USE_DEFAULT",
            "options": None,
            "question_index": ctx.deps.clarification_count,
            "max_questions": ctx.deps.max_clarifications,
        }
    return {
        "parameter_name": parameter_name,
        "question_text": question_text,
        "options": options,
        "question_index": ctx.deps.clarification_count,
        "max_questions": ctx.deps.max_clarifications,
    }
