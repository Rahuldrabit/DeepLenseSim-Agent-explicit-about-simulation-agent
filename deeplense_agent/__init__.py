"""
deeplense_agent — Pydantic AI agent wrapping the DeepLenseSim simulation pipeline.

Quickstart:
    from deeplense_agent.agent import create_agent
    from deeplense_agent.dependencies import AgentDependencies

    agent = create_agent()
    deps  = AgentDependencies(output_dir="./my_outputs")
    result = await agent.run(
        "Generate 5 Model_I CDM lensing images", deps=deps
    )
    print(result.output.summary_message)
"""

from deeplense_agent.models import (
    BatchSimulationResult,
    ClarificationRequest,
    CosmologyConfig,
    ImagingConfig,
    ModelConfig,
    PartialParameters,
    SimulationParameters,
    SingleSimulationResult,
    SubstructureConfig,
    SubstructureType,
)
from deeplense_agent.dependencies import AgentDependencies
from deeplense_agent.agent import create_agent

__all__ = [
    "create_agent",
    "AgentDependencies",
    "SimulationParameters",
    "CosmologyConfig",
    "SubstructureConfig",
    "ImagingConfig",
    "PartialParameters",
    "BatchSimulationResult",
    "SingleSimulationResult",
    "ClarificationRequest",
    "ModelConfig",
    "SubstructureType",
]
