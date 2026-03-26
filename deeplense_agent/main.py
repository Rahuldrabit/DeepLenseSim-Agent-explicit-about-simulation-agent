"""
main.py — Interactive CLI entry point for the DeepLenseSim Agent.

Run with:
    python -m deeplense_agent.main
    or
    python main.py   (from the deeplense_agent/ directory)

Environment variables:
    AGENT_MODEL             — Pydantic AI model string (default: openai:gpt-4o)
    OPENAI_API_KEY          — Required for OpenAI-based models
    ANTHROPIC_API_KEY       — Required for Anthropic models (claude-*)
    DEEPLENSESIM_OUTPUT_DIR — Output directory (default: ./outputs)
    DEEPLENSESIM_PATH       — Path to DeepLenseSim repo (overrides default)
    PYHALO_PATH             — Path to pyHalo repo (overrides default)
    MAX_CLARIFICATIONS      — Max clarifying questions per turn (default: 3)
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

# Ensure UTF-8 output on Windows (cp1252 can't encode box-drawing characters)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Allow running as `python main.py` from within the deeplense_agent directory
_this_dir = Path(__file__).resolve().parent.parent
if str(_this_dir) not in sys.path:
    sys.path.insert(0, str(_this_dir))

# Load .env file if python-dotenv is available (graceful fallback if not)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from deeplense_agent.agent import create_agent
from deeplense_agent.dependencies import AgentDependencies

# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

BANNER = """
╔══════════════════════════════════════════════════════════════════════╗
║          DeepLenseSim Agent — Strong Gravitational Lensing           ║
║                  Powered by Pydantic AI                              ║
╠══════════════════════════════════════════════════════════════════════╣
║  Example prompts:                                                    ║
║    "Generate 5 Model_I images with CDM substructure"                 ║
║    "Simulate a Model_II axion lens with mass 1e-23 eV"               ║
║    "Create 2 HST images (Model_III) with no substructure"            ║
║    "Generate 3 Model_IV real galaxy lensing images"                  ║
║    "Run 5 no-substructure Euclid simulations at z_halo=0.3, z_gal=2" ║
╠══════════════════════════════════════════════════════════════════════╣
║  Type 'help' for guidance, 'quit' to exit.                           ║
╚══════════════════════════════════════════════════════════════════════╝
"""

HELP_TEXT = """
AVAILABLE MODEL CONFIGURATIONS:
  Model_I  — 150×150 px, Gaussian PSF, synthetic Sersic source
  Model_II — 64×64 px, Euclid VIS instrument, magnitude-based Sersic source
  Model_III — 64×64 px, HST WFC3/F160W, magnitude-based Sersic source
  Model_IV — 64×64 px (3-band), Euclid VIS (g/r/i), real galaxy sources from Galaxy10_DECals.h5

SUBSTRUCTURE TYPES:
  no_sub — No dark matter substructure (smooth halo)
  cdm    — Cold Dark Matter subhalos
  axion  — Ultralight Dark Matter vortex (requires axion_mass in [1e-24, 1e-22] eV)

KEY PARAMETERS (all optional except model + substructure):
  n_images  : 1–100           (default: 1)
  halo_mass : 1e10–1e15 Msun  (default: 1e12)
  z_halo    : 0.1–2.0         (default: 0.5)
  z_gal     : 0.2–5.0         (default: 1.0; must exceed z_halo)
  output_dir: any path         (default: ./outputs)

OUTPUT:
  Each run produces PNG images, .npy arrays, and a metadata JSON file.
  All files are saved to the output directory.

ENVIRONMENT VARIABLES:
  AGENT_MODEL             — e.g. 'openai:gpt-4o', 'anthropic:claude-3-5-sonnet-latest'
  OPENAI_API_KEY          — Required for OpenAI models
  ANTHROPIC_API_KEY       — Required for Anthropic models
  DEEPLENSESIM_OUTPUT_DIR — Override default output directory
"""


# ---------------------------------------------------------------------------
# Main interactive loop
# ---------------------------------------------------------------------------

async def run_interactive() -> None:
    """Run the interactive CLI conversation loop."""
    print(BANNER)

    agent = create_agent()

    output_dir = os.environ.get("DEEPLENSESIM_OUTPUT_DIR", "./outputs")
    deeplensesim_path = os.environ.get(
        "DEEPLENSESIM_PATH", r"d:\ML4SCI_Task\DeepLenseSim"
    )
    pyhalo_path = os.environ.get("PYHALO_PATH", r"d:\ML4SCI_Task\pyHalo")
    max_clarifications = int(os.environ.get("MAX_CLARIFICATIONS", "3"))

    print(f"  Output directory : {output_dir}")
    print(f"  DeepLenseSim     : {deeplensesim_path}")
    print(f"  Model            : {os.environ.get('AGENT_MODEL', 'openai:gpt-4o')}")
    print()

    while True:
        # ---------------------------------------------------------------
        # Read user input
        # ---------------------------------------------------------------
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q", ":q"):
            print("Goodbye.")
            break

        if user_input.lower() in ("help", "?", "h"):
            print(HELP_TEXT)
            continue

        # ---------------------------------------------------------------
        # Fresh dependencies per conversation turn (resets all counters)
        # ---------------------------------------------------------------
        deps = AgentDependencies(
            output_dir=output_dir,
            deeplensesim_path=deeplensesim_path,
            pyhalo_path=pyhalo_path,
            max_clarifications=max_clarifications,
            clarification_count=0,
        )

        # ---------------------------------------------------------------
        # Run the agent
        # ---------------------------------------------------------------
        try:
            print()
            result = await agent.run(user_input, deps=deps)
            data   = result.output

            print(f"\nAgent: {data.summary_message}\n")

            # Print per-image file list when ≤ 10 images
            if data.results and len(data.results) <= 10:
                print("  Generated files:")
                for r in data.results:
                    print(f"    [{r.image_id}]")
                    print(f"      PNG : {r.png_file_path}")
                    print(f"      npy : {r.npy_file_path}")
                    print(
                        f"      {r.image_size_px}×{r.image_size_px} px | "
                        f"{r.model_config_name.value} | "
                        f"{r.substructure_type.value} | "
                        f"{r.simulation_time_s:.1f} s"
                    )
                print(f"\n  Metadata JSON: {data.metadata_json_path}")

            elif data.results:
                print(f"  {len(data.results)} files saved to: {data.output_dir}")
                print(f"  Metadata JSON: {data.metadata_json_path}")

            if data.errors:
                print(f"\n  Warnings/errors ({len(data.errors)}):")
                for err in data.errors[:5]:
                    print(f"    - {err}")

            print()

        except KeyboardInterrupt:
            print("\n(Interrupted)\n")
        except Exception as exc:  # noqa: BLE001
            print(f"\nAgent error: {type(exc).__name__}: {exc}\n")
            import traceback
            traceback.print_exc()


def main() -> None:
    """Synchronous entry point for the CLI."""
    asyncio.run(run_interactive())


if __name__ == "__main__":
    main()
