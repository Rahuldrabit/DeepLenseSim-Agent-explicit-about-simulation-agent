# DeepLenseSim Agent

A Pydantic AI agentic workflow that wraps the [DeepLenseSim](https://github.com/mwt5345/DeepLenseSim) simulation pipeline to generate strong gravitational lensing images through natural language interaction.

## Overview

This agent accepts natural language prompts describing desired simulations (e.g., substructure type, number of images, redshifts), orchestrates the appropriate calls to DeepLenseSim, and returns generated images with structured metadata.

```
User: "Generate 5 Model_I images with CDM substructure at z_halo=0.3"

Agent: extract_parameters → validate → confirm (HITL) → [yes] → simulate + save
       → 5 PNG images + 5 npy arrays + metadata.json saved to ./outputs/
```

## Architecture

```
                        Natural Language Prompt
                                │
                    ┌───────────▼───────────┐
                    │   Pydantic AI Agent    │
                    │   (GPT-4o / Claude)    │
                    └───────────┬───────────┘
                                │
          ┌──────────┬──────────┼──────────┬──────────┐
          ▼          ▼          ▼          ▼          ▼
  ┌──────────────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌──────────────┐
  │prepare_env   │ │extract │ │clarify │ │validate│ │confirm_plan  │
  │(env check)   │ │(NLU)   │ │(HITL)  │ │(checks)│ │(HITL approve)│
  └──────────────┘ └────────┘ └────────┘ └────────┘ └──────────────┘
                                │ [approved]
                    ┌───────────▼───────────┐
                    │ run_and_save_simulation │
                    └───────────┬───────────┘
                                │
              ┌─────────────────┼─────────────────┐
              ▼                 ▼                  ▼
   ┌──────────────────┐ ┌────────────┐ ┌───────────────────┐
   │  SimulationRunner │ │OutputManager│ │  DeepLens (lens.py)│
   │  (batch executor) │ │(PNG/npy/JSON)│ │  + pyHalo + astropy│
   └──────────────────┘ └────────────┘ └───────────────────┘
```

### Model Configurations

| Config | Image Size | Instrument | Sim Method | Status |
|--------|-----------|------------|------------|--------|
| **Model_I** | 150×150 px | Gaussian PSF (FWHM=0.087") | `simple_sim()` | ✅ Fully supported |
| **Model_II** | 64×64 px | Euclid VIS (6-yr coadd) | `simple_sim_2()` | ✅ Fully supported |
| **Model_III** | 64×64 px | HST WFC3/F160W | `simple_sim_2()` with HST instrument config | ✅ Fully supported |
| **Model_IV** | 64×64 px (3-band) | Euclid VIS (g/r/i) | Standalone pyHalo + lenstronomy pipeline, real galaxy sources | ✅ Fully supported (auto-downloads Galaxy10_DECals.h5) |

### Substructure Types

| Type | Description | Extra Parameter |
|------|------------|-----------------|
| `no_sub` | Smooth halo, no substructure (control) | None |
| `cdm` | Cold Dark Matter point-mass subhalos from SHMF | None |
| `axion` | Ultralight Dark Matter vortex lattice | `axion_mass` in [1e-24, 1e-22] eV |

### Hierarchical Config Models

For advanced users, optional sub-models can be attached to a simulation request:

| Model | Fields | Purpose |
|-------|--------|---------|
| `CosmologyConfig` | `H0`, `Om0`, `z_lens`, `z_source` | Override flat `z_halo`/`z_gal` fields |
| `SubstructureConfig` | `dm_type`, `m_low`, `m_high`, `sigma_sub`, `axion_mass` | Fine-grained SHMF mass function control |
| `ImagingConfig` | `num_pixels`, `pixel_scale`, `noise_rms` | Override model-tier imaging defaults |

All three are optional — the flat parameter interface (`z_halo`, `z_gal`, etc.) remains fully supported.

## Project Structure

```
deeplense_agent/
├── __init__.py          # Package exports (incl. CosmologyConfig, SubstructureConfig, ImagingConfig)
├── models.py            # Pydantic models (SimulationParameters + 3 config sub-models)
├── validators.py        # Pure validation functions
├── dependencies.py      # AgentDependencies dataclass for RunContext injection
├── simulator.py         # SimulationRunner wrapping DeepLens + physical metadata extraction
├── output_manager.py    # PNG + npy + metadata JSON saving
├── tools.py             # 6 agent tool functions
├── agent.py             # Agent factory + system prompt
├── main.py              # Interactive CLI entry point
├── requirements.txt     # Python dependencies
├── .env                 # Environment variables (API keys, paths)
└── tests/
    ├── test_models.py           # 26 tests — Pydantic model validation
    ├── test_simulator.py        # 13 tests — DeepLens wrapper logic
    ├── test_output_manager.py   # 15 tests — file I/O correctness
    └── test_integration.py      # 15 tests — full pipeline end-to-end
```

## Setup

### Prerequisites

- Python 3.10+
- DeepLenseSim repository cloned locally
- pyHalo repository cloned locally
- An LLM API key (OpenAI or Anthropic)

### Installation

```bash
# Clone the repositories (if not already present)
git clone https://github.com/mwt5345/DeepLenseSim.git
git clone https://github.com/dangilman/pyHalo.git

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
# or: venv\Scripts\activate     # Windows

# Install DeepLenseSim and pyHalo
pip install -e DeepLenseSim/
pip install -e pyHalo/

# Install agent dependencies
pip install -r deeplense_agent/requirements.txt

# Configure environment variables
cp deeplense_agent/.env.example deeplense_agent/.env
# Edit .env with your API key and paths
```

## Usage

### Interactive CLI

```bash
python -m deeplense_agent.main
```

Example prompts:

```
You: Generate 5 Model_I images with CDM substructure
You: Simulate a Model_II axion lens with mass 1e-23 eV
You: Run 3 no-substructure Euclid simulations at z_halo=0.3, z_gal=2.0
You: Generate 10 Model_I axion images, save to ./my_data
```

### Programmatic Usage

```python
import asyncio
from deeplense_agent.agent import create_agent
from deeplense_agent.dependencies import AgentDependencies

async def main():
    agent = create_agent()
    deps = AgentDependencies(output_dir="./my_outputs")

    result = await agent.run(
        "Generate 3 Model_I CDM lensing images",
        deps=deps,
    )

    print(result.output.summary_message)
    for img in result.output.results:
        print(f"  {img.image_id}: {img.png_file_path}")

asyncio.run(main())
```

### Direct Simulation (No LLM Required)

```python
from deeplense_agent.models import SimulationParameters
from deeplense_agent.simulator import SimulationRunner
from deeplense_agent.output_manager import OutputManager

# Build parameters
params = SimulationParameters(
    model_config_name="Model_I",
    substructure_type="cdm",
    n_images=5,
    z_halo=0.3,
    z_gal=1.5,
    output_dir="./outputs",
)

# Run simulation
runner = SimulationRunner()
raw_results = runner.run_batch_model_I(params)

# Save outputs
manager = OutputManager()
batch = manager.save_batch(raw_results, params)
print(batch.summary_message)
```

## Agent Tools

The agent orchestrates 6 tools in a strict workflow:

| Step | Tool | Purpose |
|------|------|---------|
| 0 | `prepare_environment` | Check packages and repo paths are available (first session) |
| 1 | `extract_simulation_parameters` | LLM extracts parameter values from natural language |
| 2 | `ask_clarifying_question` | Asks user about missing required fields (max 3 questions) |
| 3 | `validate_parameters` | Checks all physical and range constraints |
| 4 | `confirm_simulation_plan` | Presents a formatted plan for user approval (HITL gate) |
| 5 | `run_and_save_simulation` | Executes DeepLens pipeline + saves PNG/npy/JSON |

### Human-in-the-Loop

The agent uses two HITL mechanisms:

**Clarification questions** — only asked for three fields:
1. **Model configuration** — "Which model? Model_I (150×150, Gaussian PSF) or Model_II (64×64, Euclid)?"
2. **Substructure type** — "What dark matter substructure? no_sub / cdm / axion?"
3. **Axion mass** — "What axion mass in eV? (range: 1e-24 to 1e-22)"

**Approval gate** — before every simulation, the agent presents a formatted plan (model, substructure, n_images, redshifts, halo mass, output dir, estimated time) and waits for the user to confirm ("yes", "go ahead", etc.) before running.

It never asks about optional parameters (`n_images`, `z_halo`, `z_gal`, `halo_mass`, `output_dir`) — these use sensible defaults. After 3 questions, it falls back to Model_I + no_sub defaults.

## Parameters

| Parameter | Type | Default | Range | Required |
|-----------|------|---------|-------|----------|
| `model_config_name` | str | — | `Model_I`, `Model_II`, `Model_III`, `Model_IV` | Yes |
| `substructure_type` | str | — | `no_sub`, `cdm`, `axion` | Yes |
| `n_images` | int | 1 | 1–100 | No |
| `halo_mass` | float | 1e12 | 1e10–1e15 Msun | No |
| `z_halo` | float | 0.5 | 0.1–2.0 | No |
| `z_gal` | float | 1.0 | 0.2–5.0 (must > z_halo) | No |
| `axion_mass` | float | None | 1e-24–1e-22 eV | Only for axion |
| `galaxy10_path` | str | `./data/Galaxy10_DECals.h5` | any path | Only for Model_IV |
| `output_dir` | str | `./outputs` | any path | No |

## Output

Each batch run produces:

- **Per image**: `{Model}_{sub}_{timestamp}_{idx}.png` + `.npy`
- **Per batch**: `metadata_{timestamp}.json`

### PNG Format
- **Model_I/II/III**: Log1p-scaled, inferno colormap, 150 dpi, no axes
- **Model_IV**: RGB composite (64×64×3), normalized and saved as 8-bit color image

### npy Format
- **Model_I**: 150×150 float64 array
- **Model_II/III**: 64×64 float64 array
- **Model_IV**: 64×64×3 float64 array (3 Euclid bands: g, r, i)

### Metadata JSON

```json
{
  "batch_timestamp": "20240315_143022",
  "parameters": {
    "model_config_name": "Model_I",
    "substructure_type": "cdm",
    "n_images": 5,
    "halo_mass": 1e12,
    "z_halo": 0.5,
    "z_gal": 1.0
  },
  "n_requested": 5,
  "n_completed": 5,
  "n_failed": 0,
  "total_time_s": 47.3,
  "known_limitations": ["..."],
  "images": [{"image_id": "...", "png_file_path": "...", "npy_file_path": "...", ...}]
}
```

## Testing

```bash
# Run all 69 tests
python -m pytest deeplense_agent/tests/ -v

# Run specific test module
python -m pytest deeplense_agent/tests/test_models.py -v
python -m pytest deeplense_agent/tests/test_simulator.py -v
python -m pytest deeplense_agent/tests/test_output_manager.py -v
python -m pytest deeplense_agent/tests/test_integration.py -v
```

All tests use mocked DeepLens objects, so they run without the real lenstronomy/pyHalo stack (~5 seconds total).

## Known Limitations

| Issue | Location | Impact |
|-------|----------|--------|
| `simple_sim_2()` doubles model flux instead of adding noise | `lens.py:313` | Model_II/III outputs are noiseless (morphology still accurate) |
| `CDM()` called in every `DeepLens.__init__` | `lens.py:46` | ~5s latency per image even for `no_sub` |
| Galaxy10_DECals.h5 requires ~1 GB download | External dataset | Model_IV auto-downloads on first run (one-time cost) |

These are upstream characteristics of DeepLenseSim — the agent documents them in metadata but does not modify the source.

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `AGENT_MODEL` | Pydantic AI model string | `openai:gpt-4o` |
| `OPENAI_API_KEY` | OpenAI API key | — |
| `ANTHROPIC_API_KEY` | Anthropic API key | — |
| `DEEPLENSESIM_OUTPUT_DIR` | Output directory | `./outputs` |
| `DEEPLENSESIM_PATH` | Path to DeepLenseSim repo | `d:\ML4SCI_Task\DeepLenseSim` |
| `PYHALO_PATH` | Path to pyHalo repo | `d:\ML4SCI_Task\pyHalo` |
| `MAX_CLARIFICATIONS` | Max clarifying questions | `3` |

## License

This agent wrapper follows the MIT license of the underlying DeepLenseSim repository.
