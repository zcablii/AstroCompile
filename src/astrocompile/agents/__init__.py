"""AstroCompile multi-agent closed-loop compiler, multimodal VLM client, and Harness Evolver."""

from __future__ import annotations

from astrocompile.agents.compiler_loop import (
    ClosedLoopCompiler,
    CompilationConfig,
    CompilationResult,
    TrajectoryStep,
    compute_composite_score,
)
from astrocompile.agents.harness_evolver import (
    DistillationReport,
    DistilledSkillCandidate,
    HarnessEvolver,
    PytestGateResult,
)
from astrocompile.agents.vlm_client import (
    VLMClient,
    VLMConfig,
    VLMPatchResult,
    anonymize_site_prompt_context,
    extract_reasoning_and_json,
)

__all__ = [
    "ClosedLoopCompiler",
    "CompilationConfig",
    "CompilationResult",
    "DistillationReport",
    "DistilledSkillCandidate",
    "HarnessEvolver",
    "PytestGateResult",
    "TrajectoryStep",
    "VLMClient",
    "VLMConfig",
    "VLMPatchResult",
    "anonymize_site_prompt_context",
    "compute_composite_score",
    "extract_reasoning_and_json",
]
