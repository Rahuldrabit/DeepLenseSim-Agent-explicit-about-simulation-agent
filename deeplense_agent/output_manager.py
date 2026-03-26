"""
output_manager.py — Saves simulation outputs to disk.

For each successful image produces:
  - A PNG visualisation (log1p-scaled, inferno colormap, 150 dpi)
  - A .npy raw array file (full float64 precision)

For the complete batch produces:
  - A metadata JSON file with all parameters and per-image statistics.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# Use the non-interactive Agg backend to avoid requiring a display server.
# This import must happen before pyplot is imported.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 (after backend selection)

from deeplense_agent.models import (
    BatchSimulationResult,
    ModelConfig,
    SimulationParameters,
    SingleSimulationResult,
    SubstructureType,
)


class OutputManager:
    """Persists a batch of raw simulation results to disk."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_batch(
        self,
        raw_results: list[dict],
        params: SimulationParameters,
    ) -> BatchSimulationResult:
        """Save all simulation outputs for a batch run.

        Args:
            raw_results: Output from SimulationRunner.run_batch_model_*().
                         Each element is a dict with keys: success, image_index,
                         image_array, image_shape, simulation_time_s,
                         image_size_px, pixel_scale_arcsec_per_px, error_message.
            params:      The SimulationParameters used for this batch.

        Returns:
            BatchSimulationResult with file paths, counts, and a summary message.
        """
        output_path = Path(params.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_tag  = params.model_config_name.value.replace("_", "")   # e.g. "ModelI"
        sub_tag    = params.substructure_type.value                     # e.g. "cdm"

        completed_results: list[SingleSimulationResult] = []
        errors: list[str] = []
        total_time = 0.0

        for r in raw_results:
            total_time += r["simulation_time_s"]
            if not r["success"]:
                errors.append(f"Image {r['image_index']}: {r['error_message']}")
                continue

            image    = r["image_array"]
            idx      = r["image_index"]
            image_id = f"{model_tag}_{sub_tag}_{timestamp}_{idx:04d}"

            png_path = str(output_path / f"{image_id}.png")
            npy_path = str(output_path / f"{image_id}.npy")

            self._save_png(image, png_path)
            np.save(npy_path, image)

            completed_results.append(
                SingleSimulationResult(
                    image_id=image_id,
                    image_shape=tuple(image.shape),
                    model_config_name=params.model_config_name,
                    substructure_type=params.substructure_type,
                    axion_mass=params.axion_mass,
                    halo_mass=params.halo_mass,
                    z_halo=params.z_halo,
                    z_gal=params.z_gal,
                    png_file_path=png_path,
                    npy_file_path=npy_path,
                    simulation_time_s=r["simulation_time_s"],
                    pixel_scale_arcsec_per_px=r.get("pixel_scale_arcsec_per_px") or 0.0,
                    image_size_px=r.get("image_size_px") or image.shape[0],
                    # Physical lensing metadata — populated when available
                    theta_E=r.get("theta_E"),
                    kappa_sub=r.get("kappa_sub"),
                    gamma_ext=r.get("gamma_ext"),
                )
            )

        metadata_path = self._save_metadata(
            output_path=output_path,
            timestamp=timestamp,
            params=params,
            raw_results=raw_results,
            completed_results=completed_results,
            errors=errors,
            total_time=total_time,
        )

        n_completed = len(completed_results)
        n_failed    = len(raw_results) - n_completed
        summary     = self._build_summary(params, n_completed, n_failed, errors, str(output_path))

        return BatchSimulationResult(
            n_requested=params.n_images,
            n_completed=n_completed,
            n_failed=n_failed,
            results=completed_results,
            metadata_json_path=metadata_path,
            total_time_s=round(total_time, 3),
            errors=errors,
            output_dir=str(output_path),
            summary_message=summary,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _save_png(image: np.ndarray, path: str) -> None:
        """Save a numpy array as a PNG.

        For 2D grayscale images: use log1p scaling with inferno colormap.
        For 3D RGB images (64×64×3): normalize and save as RGB composite.
        """
        fig, ax = plt.subplots(figsize=(5, 5), dpi=150)

        if image.ndim == 3 and image.shape[2] == 3:
            # 3-channel RGB image (Model_IV)
            # Normalize each channel independently, clip negatives
            rgb = np.clip(image, 0, None)
            rgb_max = rgb.max()
            if rgb_max > 1e-9:
                rgb = rgb / rgb_max
            ax.imshow(rgb, origin="lower", interpolation="nearest")
        else:
            # 2D grayscale image (Models I/II/III)
            # log1p(clip≥0) gives good contrast for lensing images with wide dynamic range
            display = np.log1p(image.clip(min=0))
            ax.imshow(display, cmap="inferno", origin="lower", interpolation="nearest")

        ax.axis("off")
        plt.tight_layout(pad=0)
        fig.savefig(path, bbox_inches="tight", pad_inches=0)
        plt.close(fig)

    @staticmethod
    def _save_metadata(
        output_path: Path,
        timestamp: str,
        params: SimulationParameters,
        raw_results: list[dict],
        completed_results: list[SingleSimulationResult],
        errors: list[str],
        total_time: float,
    ) -> str:
        """Write a JSON metadata file for the batch."""
        metadata: dict[str, Any] = {
            "batch_timestamp": timestamp,
            "parameters": params.model_dump(mode="json"),
            "n_requested": params.n_images,
            "n_completed": len(completed_results),
            "n_failed": len(raw_results) - len(completed_results),
            "total_time_s": round(total_time, 3),
            "errors": errors,
            "known_limitations": [
                "Model_II: simple_sim_2() sets image_real = image_model + image_model "
                "(lens.py:313), doubling model flux instead of adding noise. "
                "This is an upstream bug — outputs are deterministic but noiseless.",
                "Every DeepLens instantiation calls CDM() regardless of substructure "
                "type, adding ~5 s latency per image (lens.py:46).",
            ],
            "images": [res.model_dump(mode="json") for res in completed_results],
        }
        meta_path = str(output_path / f"metadata_{timestamp}.json")
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2, default=str)
        return meta_path

    @staticmethod
    def _build_summary(
        params: SimulationParameters,
        n_completed: int,
        n_failed: int,
        errors: list[str],
        output_dir: str,
    ) -> str:
        """Build a concise human-readable summary string."""
        model_label = params.model_config_name.value
        sub_label   = params.substructure_type.value
        axion_note  = (
            f" (axion mass: {params.axion_mass:.2e} eV)"
            if params.axion_mass is not None
            else ""
        )
        status = "All succeeded." if n_failed == 0 else f"{n_failed} failed."
        error_note = ""
        if errors:
            first_two = "; ".join(errors[:2])
            error_note = f" First error(s): {first_two}"
        return (
            f"Completed {n_completed}/{params.n_images} {model_label} "
            f"({sub_label}{axion_note}) simulations. "
            f"{status}{error_note} "
            f"Output directory: {output_dir}"
        )
