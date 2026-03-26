"""
dependencies.py — AgentDependencies dataclass for Pydantic AI RunContext injection.

The AgentDependencies instance is created fresh for each agent.run() call
in main.py, ensuring the clarification counter resets between interactions.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field


@dataclass
class AgentDependencies:
    """Runtime dependencies injected into all agent tool functions via RunContext.

    Attributes:
        output_dir:             Directory where simulation outputs are saved.
        max_images_per_run:     Hard ceiling on n_images to prevent accidental
                                runaway batch jobs.
        supported_models:       Model tiers that are fully executable without
                                additional prerequisites (Model_I and Model_II).
        limited_support_models: Model tiers that exist in DeepLenseSim but
                                cannot run without upstream fixes or additional
                                datasets (Model_III and Model_IV).  The agent
                                surfaces a descriptive error rather than crashing.
        clarification_count:    Mutable counter incremented by ask_clarifying_question.
                                Starts at 0 each conversation turn.
        max_clarifications:     Maximum number of clarifying questions allowed before
                                the agent falls back to defaults.
        deeplensesim_path:      Path to the DeepLenseSim repository root.
        pyhalo_path:            Path to the pyHalo repository root.
        galaxy10_path:          Optional path to Galaxy10_DECals.h5 dataset.
                                Required for Model_IV simulations.
    """

    output_dir:             str       = "./outputs"
    max_images_per_run:     int       = 100
    # Fully executable model tiers
    supported_models:       list[str] = field(
        default_factory=lambda: ["Model_I", "Model_II", "Model_III", "Model_IV"]
    )
    # Known tiers that require upstream fixes or extra datasets (now empty)
    limited_support_models: list[str] = field(
        default_factory=lambda: []
    )
    # Mutable state: incremented by ask_clarifying_question tool
    clarification_count:    int       = 0
    max_clarifications:     int       = 3

    deeplensesim_path:      str       = r"d:\ML4SCI_Task\DeepLenseSim"
    pyhalo_path:            str       = r"d:\ML4SCI_Task\pyHalo"
    # Optional: path to Galaxy10_DECals.h5 for Model_IV (auto-downloaded if missing)
    galaxy10_path:          str       = "./data/Galaxy10_DECals.h5"

    def ensure_paths_on_sys_path(self) -> None:
        """Add DeepLenseSim and pyHalo to sys.path if not already present.

        Called once at startup by SimulationRunner so imports work correctly
        without needing a full editable install.
        """
        for path in (self.deeplensesim_path, self.pyhalo_path):
            if os.path.isdir(path) and path not in sys.path:
                sys.path.insert(0, path)

    def deeplensesim_available(self) -> bool:
        """Return True if the DeepLens class can be imported."""
        lens_file = os.path.join(self.deeplensesim_path, "deeplense", "lens.py")
        return os.path.isfile(lens_file)
