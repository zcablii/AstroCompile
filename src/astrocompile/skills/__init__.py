"""AstroCompile skill registries: base orbital primitives and Harness-Evolved Mars skills."""

from __future__ import annotations

from astrocompile.skills.base_skills import (
    BASE_SKILL_PROMPT_GUIDE,
    BASE_SKILL_REGISTRY,
    SkillMetadata,
    SkillRegistry,
    init_bare_dtm_world,
    init_naive_cv_world,
    suggest_boulder_cleanup_actions,
    suggest_soil_manifold_action,
)
from astrocompile.skills.evolved_mars_skills import (
    EVOLVED_SKILL_PROMPT_GUIDE,
    EVOLVED_SKILL_REGISTRY,
    EVOLVED_SKILLS_VERIFIED,
    EVOLVED_SKILLS_VERSION,
    apply_evolved_orbital_priors,
)


def get_skill_prompt_guide(tier: str = "base") -> str:
    """Return the system-prompt skill instructions for the requested skill tier."""
    if tier == "evolved":
        return f"{BASE_SKILL_PROMPT_GUIDE}\n\n{EVOLVED_SKILL_PROMPT_GUIDE}".strip()
    if tier == "base":
        return BASE_SKILL_PROMPT_GUIDE
    raise ValueError(f"Unknown skill tier '{tier}'; expected 'base' or 'evolved'")


def get_skill_registry(tier: str = "base") -> SkillRegistry:
    """Return a combined SkillRegistry for the requested tier ('base' or 'evolved')."""
    reg = SkillRegistry()
    for meta in BASE_SKILL_REGISTRY.list_skills():
        reg.register(meta)
    if tier == "evolved":
        for meta in EVOLVED_SKILL_REGISTRY.list_skills():
            reg.register(meta)
    elif tier != "base":
        raise ValueError(f"Unknown skill tier '{tier}'; expected 'base' or 'evolved'")
    return reg


__all__ = [
    "BASE_SKILL_PROMPT_GUIDE",
    "BASE_SKILL_REGISTRY",
    "EVOLVED_SKILL_PROMPT_GUIDE",
    "EVOLVED_SKILL_REGISTRY",
    "EVOLVED_SKILLS_VERIFIED",
    "EVOLVED_SKILLS_VERSION",
    "SkillMetadata",
    "SkillRegistry",
    "apply_evolved_orbital_priors",
    "get_skill_prompt_guide",
    "get_skill_registry",
    "init_bare_dtm_world",
    "init_naive_cv_world",
    "suggest_boulder_cleanup_actions",
    "suggest_soil_manifold_action",
]
