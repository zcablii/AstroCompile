"""Unit tests for AstroCompile agents, VLM client, closed-loop compiler, and skills."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from astrocompile.agents.compiler_loop import (
    ClosedLoopCompiler,
    CompilationConfig,
    TrajectoryStep,
    compute_composite_score,
)
from astrocompile.agents.harness_evolver import HarnessEvolver
from astrocompile.agents.vlm_client import (
    VLMClient,
    VLMConfig,
    anonymize_site_prompt_context,
    extract_reasoning_and_json,
)
from astrocompile.schemas import (
    GroundLeakageError,
    SiteSpec,
    TripleOracleReport,
    WorldSpec,
)
from astrocompile.skills import (
    BASE_SKILL_REGISTRY,
    get_skill_prompt_guide,
    get_skill_registry,
)


def _make_site(split: str = "train_evolve", seg_idx: int = 2) -> SiteSpec:
    return SiteSpec(
        site_id=f"jezero_s07_d1478_1830_sol0202" if seg_idx == 2 else f"jezero_seg_{seg_idx:02d}",
        body="mars",
        gravity_mps2=3.72076,
        center_lat_deg=18.4332,
        center_lon_deg=77.4420,
        size_xy_m=(100.0, 100.0),
        dtm_resolution_m=1.0,
        ortho_resolution_m=0.25,
        hirise_sun_azimuth_deg=267.37,
        hirise_sun_elevation_deg=42.42,
        segment_index=seg_idx,
        data_split=split,  # type: ignore[arg-type]
    )


def _make_synthetic_site_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create tiny synthetic PNG & dummy GeoTIFF-like files for offline compiler unit tests."""
    import rasterio
    from rasterio.transform import from_origin

    site_dir = tmp_path / "site_02"
    site_dir.mkdir(parents=True, exist_ok=True)
    dtm_path = site_dir / "dtm.tif"
    ortho_path = site_dir / "ortho.tif"

    dtm = np.zeros((100, 100), dtype=np.float32)
    ortho = np.full((400, 400), 120, dtype=np.uint8)
    # Place one crisp synthetic boulder + shadow along +X (shadow_az ~ 87 deg)
    ortho[195:205, 195:205] = 210
    ortho[195:205, 205:220] = 25

    with rasterio.open(
        dtm_path,
        "w",
        driver="GTiff",
        height=100,
        width=100,
        count=1,
        dtype="float32",
        transform=from_origin(0.0, 100.0, 1.0, 1.0),
    ) as dst:
        dst.write(dtm, 1)

    with rasterio.open(
        ortho_path,
        "w",
        driver="GTiff",
        height=400,
        width=400,
        count=1,
        dtype="uint8",
        transform=from_origin(0.0, 100.0, 0.25, 0.25),
    ) as dst:
        dst.write(ortho, 1)

    return site_dir, dtm_path, ortho_path


class _FakeOpenAIClient:
    """Deterministic fake OpenAI client verifying retry-on-validation-error and vision payload."""

    def __init__(self, responses: list[str], model_id: str = "Qwen/Qwen4-35B-A3B") -> None:
        self._responses = list(responses)
        self._idx = 0
        self.calls: list[dict[str, Any]] = []
        self.models = SimpleNamespace(
            list=lambda: SimpleNamespace(data=[SimpleNamespace(id=model_id)])
        )
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        text = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=text, reasoning_content="")
                )
            ],
            usage=SimpleNamespace(prompt_tokens=150, completion_tokens=60),
        )


def test_anonymize_site_prompt_context_scrubs_mission_identifiers() -> None:
    raw = (
        "Site jezero_s07_d1478_1830_sol0202 in South Séítah, Jezero Crater "
        "driven by Perseverance (M20) on Sol 202."
    )
    scrubbed = anonymize_site_prompt_context(raw, anonymous_site_id="mars_tile_02")
    lower = scrubbed.lower()
    for forbidden in ("jezero", "perseverance", "m20", "sol 202", "séítah", "seitah"):
        assert forbidden not in lower
    assert "mars_tile_02" in scrubbed


def test_extract_reasoning_and_json_handles_think_and_fences() -> None:
    raw = (
        "<think>\nObserved linear TAR troughs on the east side causing blue FP crescents.\n"
        "Should enable TAR FFT filter and stiffen regolith.\n</think>\n"
        "```json\n"
        '{"site_id": "mars_tile_02", "iteration": 1, "diagnosis": "TAR false boulders", '
        '"actions": [{"action": "enable_tar_fft_filter", "reason": "filter ripples"}]}\n'
        "```"
    )
    reasoning, obj = extract_reasoning_and_json(raw)
    assert "TAR troughs" in reasoning
    assert obj["diagnosis"] == "TAR false boulders"
    assert obj["actions"][0]["action"] == "enable_tar_fft_filter"


def test_vlm_client_retries_on_malformed_json_and_validates(tmp_path: Path) -> None:
    img_path = tmp_path / "residual.png"
    cv2.imwrite(str(img_path), np.full((64, 64, 3), 128, dtype=np.uint8))

    fake_openai = _FakeOpenAIClient(
        responses=[
            "<think>oops forgot braces</think> NOT JSON",
            '```json\n{"patch_id": "mars_tile_02_iter01", "site_id": "mars_tile_02", '
            '"iteration": 1, "author": "local_vlm", "diagnosis": "stiffen soil", '
            '"actions": [{"action_type": "adjust_soil_manifold", "target_unit": "cohesive_regolith", '
            '"stiffness_scale_lambda": 1.4, "friction_delta_deg": 2.0}]}\n```',
        ]
    )
    client = VLMClient(
        config=VLMConfig(base_url="http://127.0.0.1:8000/v1", model="auto", max_retries=3),
        openai_client=fake_openai,
    )
    assert client.resolve_model() == "Qwen/Qwen4-35B-A3B"

    res = client.propose_world_patch(
        anonymous_site_id="mars_tile_02",
        iteration=1,
        oracle_metrics={"orbital_shadow_iou": 0.19, "slip_longitudinal_mae": 0.16},
        world_summary={"n_boulders": 42},
        image_paths=[img_path],
        skill_prompt_guide=get_skill_prompt_guide("base"),
    )
    assert res.valid is True
    assert res.retries_used == 1
    assert res.patch_dict is not None
    assert res.patch_dict["actions"][0]["action_type"] == "adjust_soil_manifold"
    assert len(fake_openai.calls) == 2


def test_compiler_loop_best_checkpoint_and_rollback(tmp_path: Path) -> None:
    site_dir, dtm_path, ortho_path = _make_synthetic_site_files(tmp_path)
    site_spec = _make_site(split="train_evolve", seg_idx=2)

    # Synthetic evaluator: rewards tar_fft + stiffened cohesive_regolith, penalizes extra boulders
    def fake_evaluator(
        world_spec: WorldSpec,
        site_dir: Path,
        mode: str,
        out_dir: Path,
        iteration: int,
    ) -> tuple[TripleOracleReport, dict[str, Any]]:
        out_dir.mkdir(parents=True, exist_ok=True)
        png = out_dir / "orbital_shadow_diff.png"
        cv2.imwrite(str(png), np.full((64, 64, 3), 90, dtype=np.uint8))

        tar_on = bool(
            world_spec.metadata.get("tar_fft_enabled", False)
            or ("tar_fft" in world_spec.metadata)
        )
        n_b = len(world_spec.boulder_catalog.boulders)
        iou = 0.20 + (0.25 if tar_on else 0.0) - (0.15 if n_b > 5 else 0.0)
        iou = max(0.0, min(1.0, iou))
        stiffened = any(
            p.params.k_phi > 2.6e6 for p in world_spec.terramechanics_patches
        )
        slip_mae = 0.04 if stiffened else 0.16
        report = TripleOracleReport(
            site_id=world_spec.site.site_id,
            iteration=iteration,
            orbital_shadow_iou=iou,
            orbital_l1_reflectance=0.20,
            orbital_hotspots_xy=[(20.0, 30.0, "excess_boulder_shadow")],
            navcam_horizon_rmse_px=12.0 if mode == "train_evolve" else None,
            slip_longitudinal_mae=slip_mae if mode == "train_evolve" else None,
            pitch_rmse_deg=2.5 if mode == "train_evolve" else None,
            roll_rmse_deg=2.0 if mode == "train_evolve" else None,
            passed_all_gates=False,
        )
        return report, {"orbital_shadow_diff_png": str(png)}

    # Iter 1 improves both TAR + soil; Iter 2 adds 7 bad boulders (causes regression -> must rollback!)
    patches = [
        {
            "patch_id": "mars_tile_02_iter01",
            "site_id": "mars_tile_02",
            "iteration": 1,
            "author": "frontier_teacher",
            "diagnosis": "Enable TAR FFT filter and calibrate regolith stiffness.",
            "actions": [
                {"action_type": "enable_tar_fft_filter", "re_detect_boulders": True},
                {
                    "action_type": "adjust_soil_manifold",
                    "target_unit": "cohesive_regolith",
                    "stiffness_scale_lambda": 1.35,
                    "friction_delta_deg": 2.0,
                },
            ],
        },
        {
            "patch_id": "mars_tile_02_iter02",
            "site_id": "mars_tile_02",
            "iteration": 2,
            "author": "frontier_teacher",
            "diagnosis": "Hallucinate too many boulders (should regress and roll back).",
            "actions": [
                {
                    "action_type": "add_boulder",
                    "x_m": -30.0 + i * 8.0,
                    "y_m": 10.0,
                    "shadow_len_m": 2.0,
                    "major_axis_m": 1.5,
                    "yaw_deg": 0.0,
                }
                for i in range(7)
            ],
        },
    ]

    compiler = ClosedLoopCompiler(
        config=CompilationConfig(mode="teacher_replay", skill_tier="base", max_iters=2),
        evaluator=fake_evaluator,
    )
    res = compiler.compile_site(
        site_spec=site_spec,
        dtm_path=dtm_path,
        ortho_path=ortho_path,
        site_dir=site_dir,
        out_dir=tmp_path / "run_site_02",
        teacher_patches=patches,
    )
    assert res.best_iteration == 1
    assert res.best_metrics["orbital_shadow_iou"] > res.initial_metrics["orbital_shadow_iou"]
    assert res.best_metrics["slip_longitudinal_mae"] < res.initial_metrics["slip_longitudinal_mae"]

    # Verify trajectory logged both accepted iter 1 and rejected iter 2
    traj_lines = Path(res.trajectory_jsonl_path).read_text(encoding="utf-8").splitlines()
    assert len(traj_lines) == 3
    steps = [TrajectoryStep.model_validate(json.loads(ln)) for ln in traj_lines]
    assert steps[1].accepted_as_best is True
    assert steps[2].accepted_as_best is False

    # Verify HarnessEvolver extracts both TAR and soil skills from this trajectory
    evolver = HarnessEvolver(repo_root=tmp_path)
    loaded = evolver.load_trajectories([res.trajectory_jsonl_path], enforce_train_only=True)
    dist_rep = evolver.analyze_trajectories(loaded, source_files=[res.trajectory_jsonl_path])
    skill_names = {c.skill_name for c in dist_rep.distilled_skills}
    assert "tar_fft_ripple_filter_and_patch" in skill_names
    assert "crism_slope_terramechanics_prior" in skill_names


def test_blind_split_strictly_blocks_ground_leakage(tmp_path: Path) -> None:
    site_dir, dtm_path, ortho_path = _make_synthetic_site_files(tmp_path)
    blind_site = _make_site(split="blind_test", seg_idx=12)

    # A misbehaving evaluator that leaks slip_longitudinal_mae on blind_test MUST trigger GroundLeakageError
    def leaky_evaluator(
        world_spec: WorldSpec,
        site_dir: Path,
        mode: str,
        out_dir: Path,
        iteration: int,
    ) -> tuple[TripleOracleReport, dict[str, Any]]:
        report = TripleOracleReport(
            site_id=world_spec.site.site_id,
            iteration=iteration,
            orbital_shadow_iou=0.25,
            orbital_l1_reflectance=0.18,
            slip_longitudinal_mae=0.05,  # ILLEGAL on blind_test!
        )
        return report, {}

    compiler = ClosedLoopCompiler(
        config=CompilationConfig(mode="baseline_bare", max_iters=0),
        evaluator=leaky_evaluator,
    )
    with pytest.raises(GroundLeakageError):
        compiler.compile_site(
            site_spec=blind_site,
            dtm_path=dtm_path,
            ortho_path=ortho_path,
            site_dir=site_dir,
            out_dir=tmp_path / "blind_run",
        )

    # Also verify HarnessEvolver rejects any blind_test trajectory step
    bad_traj = tmp_path / "bad_traj.jsonl"
    bad_step = TrajectoryStep(
        site_id="jezero_seg_12",
        anonymous_site_id="mars_tile_12",
        segment_index=12,
        data_split="blind_test",
        mode="teacher_interactive",
        skill_tier="frontier_teacher",
        iteration=0,
        before_metrics={"composite_score": 0.1},
        after_metrics={"composite_score": 0.1},
        delta_metrics={},
    )
    bad_traj.write_text(bad_step.model_dump_json() + "\n", encoding="utf-8")
    evolver = HarnessEvolver(repo_root=tmp_path)
    with pytest.raises(GroundLeakageError):
        evolver.load_trajectories([bad_traj], enforce_train_only=True)


def test_skill_registry_and_composite_score() -> None:
    reg = get_skill_registry("base")
    assert "init_bare_dtm_world" in reg.names()
    assert "init_naive_cv_world" in reg.names()
    assert len(BASE_SKILL_REGISTRY.list_skills()) >= 4

    rep = TripleOracleReport(
        site_id="test_site",
        iteration=1,
        orbital_shadow_iou=0.45,
        orbital_l1_reflectance=0.20,
        navcam_horizon_rmse_px=10.0,
        slip_longitudinal_mae=0.04,
        pitch_rmse_deg=2.0,
        roll_rmse_deg=2.0,
    )
    sc_train = compute_composite_score(rep, mode="train_evolve")
    sc_blind = compute_composite_score(rep, mode="blind_test")
    assert sc_blind["oracle2_score"] == 0.0
    assert sc_blind["oracle3_score"] == 0.0
    assert sc_train["oracle3_score"] < 0.0
    assert sc_train["oracle1_score"] == sc_blind["oracle1_score"]


def test_evolved_mars_skills_orbital_priors_and_jpl_bounds(tmp_path: Path) -> None:
    from astrocompile.skills import (
        EVOLVED_SKILL_REGISTRY,
        EVOLVED_SKILLS_VERIFIED,
        apply_evolved_orbital_priors,
        init_bare_dtm_world,
    )
    from astrocompile.skills.evolved_mars_skills import (
        SCM_STABLE_MAX_K_PHI,
        crism_slope_scm_stable_soil_prior,
        prune_horizon_outlier_boulders,
    )

    assert EVOLVED_SKILLS_VERIFIED is True
    assert len(EVOLVED_SKILL_REGISTRY.list_skills()) >= 5
    evolved_reg = get_skill_registry("evolved")
    assert "tar_fft_orbital_boulder_filter" in evolved_reg.names()
    assert "crism_slope_scm_stable_soil_prior" in evolved_reg.names()

    site_dir, dtm_path, ortho_path = _make_synthetic_site_files(tmp_path)
    site_spec = _make_site(split="train_evolve", seg_idx=2)
    builder = init_bare_dtm_world(site_spec, dtm_path, ortho_path)

    # Test olivine CRISM -> SCM-stable fractured_pavement (never exposed_bedrock k_phi > 6e6!)
    res_ol = crism_slope_scm_stable_soil_prior(builder, crism_means={"OLINDEX3": 0.0825})
    assert res_ol["geologic_unit"] == "fractured_pavement"
    assert res_ol["k_phi"] <= SCM_STABLE_MAX_K_PHI
    assert res_ol["friction_deg"] == 42.0
    _ = builder.build_world_spec()  # Strictly validates JPL bounds

    # Test low-olivine moderate slope -> stiffened cohesive_regolith
    res_reg = crism_slope_scm_stable_soil_prior(builder, crism_means={"OLINDEX3": 0.01})
    assert res_reg["geologic_unit"] == "cohesive_regolith"
    assert res_reg["k_phi"] <= 3.5e6
    assert res_reg["friction_deg"] <= 38.0

    # Test full orbital pipeline on synthetic tile (zero ground truth accessed -> blind-test safe!)
    blind_site = _make_site(split="blind_test", seg_idx=15)
    blind_builder = init_bare_dtm_world(blind_site, dtm_path, ortho_path)
    summary = apply_evolved_orbital_priors(
        blind_builder, site_dir=site_dir, crism_stats={"OLINDEX3": 0.06}
    )
    assert summary["applied"] is True
    assert summary["verified"] is True
    ws = blind_builder.build_world_spec()
    assert ws.metadata.get("tar_fft_enabled") is True
    assert all(p.params.k_phi <= SCM_STABLE_MAX_K_PHI for p in ws.terramechanics_patches)

    # Test horizon outlier pruner removes unphysical 7m spike
    blind_builder.instantiate_boulder_from_shadow(
        x_m=0.0, y_m=0.0, shadow_len_m=8.0, major_axis_m=3.0, yaw_deg=0.0
    )
    blind_builder.instantiate_boulder_from_shadow(
        x_m=10.0, y_m=10.0, shadow_len_m=1.0, major_axis_m=1.0, yaw_deg=0.0
    )
    prune_res = prune_horizon_outlier_boulders(blind_builder, max_physical_height_m=3.8)
    assert prune_res["removed"] >= 1
    assert all(b.height_m <= 3.8 for b in blind_builder.build_world_spec().boulder_catalog.boulders)

