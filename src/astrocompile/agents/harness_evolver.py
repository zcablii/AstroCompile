"""Harness Evolver: structured trajectory analyzer, skill distiller, and pytest verification gate.

Ingests Frontier Teacher JSONL trajectories ONLY from `train_evolve` segments (1-10),
raises `GroundLeakageError` if any blind-test segment (11-20) appears, extracts recurring
positive-gain physical/geologic action patterns, and enforces an automated `pytest`
verification gate before freezing `src/astrocompile/skills/evolved_mars_skills.py`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from astrocompile.agents.compiler_loop import TrajectoryStep
from astrocompile.schemas import GroundLeakageError


class ActionStats(BaseModel):
    """Empirical gain attribution for a single WorldPatch action type across Teacher trajectories."""

    model_config = ConfigDict(extra="forbid")

    action_type: str
    n_total: int = 0
    n_accepted: int = 0
    n_rejected: int = 0
    acceptance_rate: float = 0.0
    sites_observed: list[str] = Field(default_factory=list)
    mean_delta_composite: float = 0.0
    mean_delta_shadow_iou: Optional[float] = None
    mean_delta_slip_mae: Optional[float] = None
    mean_delta_horizon_rmse_px: Optional[float] = None
    observed_params_samples: list[dict[str, Any]] = Field(default_factory=list)


class DistilledSkillCandidate(BaseModel):
    """Structured specification for a reusable Python skill distilled from Teacher trajectories."""

    model_config = ConfigDict(extra="forbid")

    skill_name: str
    source_action_types: list[str]
    trigger_symptom: str
    description: str
    supporting_sites: list[str]
    n_accepted_uses: int
    mean_delta_composite: float
    mean_delta_shadow_iou: Optional[float] = None
    mean_delta_slip_mae: Optional[float] = None
    calibrated_priors: dict[str, Any] = Field(default_factory=dict)


class PytestGateResult(BaseModel):
    """Result of running the automated pytest gate before freezing evolved skills."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    returncode: int
    command: list[str]
    duration_s: float
    stdout_tail: str
    stderr_tail: str
    evolved_skills_sha256: Optional[str] = None


class DistillationReport(BaseModel):
    """Complete auditable report produced by `HarnessEvolver`."""

    model_config = ConfigDict(extra="forbid")

    created_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    source_trajectory_files: list[str]
    train_sites_analyzed: list[str]
    total_steps_analyzed: int
    accepted_patch_steps: int
    rejected_patch_steps: int
    action_stats: list[ActionStats]
    distilled_skills: list[DistilledSkillCandidate]
    pytest_gate: Optional[PytestGateResult] = None


def _safe_mean(values: list[float]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


class HarnessEvolver:
    """Analyzes verified Frontier Teacher trajectories and gates evolved Mars skills."""

    def __init__(self, repo_root: Optional[str | Path] = None) -> None:
        self.repo_root: Path = (
            Path(repo_root)
            if repo_root is not None
            else Path(__file__).resolve().parents[3]
        )

    def load_trajectories(
        self,
        trajectory_paths: list[str | Path],
        *,
        enforce_train_only: bool = True,
    ) -> list[TrajectoryStep]:
        """Load JSONL trajectory steps while strictly blocking blind-test leakage."""
        steps: list[TrajectoryStep] = []
        for p_raw in trajectory_paths:
            p = Path(p_raw)
            if not p.exists():
                raise FileNotFoundError(f"Trajectory file not found: {p}")
            for line_no, raw_line in enumerate(
                p.read_text(encoding="utf-8").splitlines(), start=1
            ):
                line = raw_line.strip()
                if not line:
                    continue
                step = TrajectoryStep.model_validate(json.loads(line))
                if enforce_train_only:
                    if step.data_split == "blind_test" or (
                        step.segment_index is not None and 11 <= step.segment_index <= 20
                    ):
                        raise GroundLeakageError(
                            f"HarnessEvolver refused blind-split trajectory step in {p}:{line_no} "
                            f"(site_id={step.site_id}, data_split={step.data_split}, "
                            f"segment_index={step.segment_index})"
                        )
                steps.append(step)
        return steps

    def analyze_trajectories(
        self,
        steps: list[TrajectoryStep],
        source_files: Optional[list[str]] = None,
    ) -> DistillationReport:
        """Aggregate accepted vs. rejected Frontier Teacher patches into distilled skill candidates."""
        sites_seen: set[str] = set()
        accepted_steps = 0
        rejected_steps = 0

        # Track metrics by action type
        bucket: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "n_total": 0,
                "n_accepted": 0,
                "n_rejected": 0,
                "sites": set(),
                "d_comp": [],
                "d_iou": [],
                "d_slip": [],
                "d_hor": [],
                "params": [],
            }
        )

        for st in steps:
            sites_seen.add(st.site_id)
            if st.iteration == 0 or not st.patch_dict:
                continue
            actions = st.patch_dict.get("actions") or []
            if not actions:
                continue

            if st.accepted_as_best and st.patch_apply_ok:
                accepted_steps += 1
            else:
                rejected_steps += 1

            d_comp = st.delta_metrics.get("delta_composite_score")
            d_iou = st.delta_metrics.get("delta_orbital_shadow_iou")
            d_slip = st.delta_metrics.get("delta_slip_longitudinal_mae")
            d_hor = st.delta_metrics.get("delta_navcam_horizon_rmse_px")

            seen_in_step: set[str] = set()
            for act in actions:
                if not isinstance(act, dict):
                    continue
                kind = str(act.get("action_type") or act.get("action") or "unknown")
                b = bucket[kind]
                b["n_total"] += 1
                if st.accepted_as_best and st.patch_apply_ok:
                    b["n_accepted"] += 1
                    b["sites"].add(st.site_id)
                    if kind not in seen_in_step:
                        if d_comp is not None:
                            b["d_comp"].append(float(d_comp))
                        if d_iou is not None:
                            b["d_iou"].append(float(d_iou))
                        if d_slip is not None:
                            b["d_slip"].append(float(d_slip))
                        if d_hor is not None:
                            b["d_hor"].append(float(d_hor))
                        seen_in_step.add(kind)
                    compact = {
                        k: v
                        for k, v in act.items()
                        if k not in ("polygon_local_m", "reason")
                    }
                    b["params"].append(compact)
                else:
                    b["n_rejected"] += 1

        action_stats: list[ActionStats] = []
        for kind, b in sorted(bucket.items(), key=lambda kv: (-kv[1]["n_accepted"], kv[0])):
            n_tot = b["n_total"]
            n_acc = b["n_accepted"]
            action_stats.append(
                ActionStats(
                    action_type=kind,
                    n_total=n_tot,
                    n_accepted=n_acc,
                    n_rejected=b["n_rejected"],
                    acceptance_rate=round(n_acc / n_tot, 4) if n_tot > 0 else 0.0,
                    sites_observed=sorted(b["sites"]),
                    mean_delta_composite=_safe_mean(b["d_comp"]) or 0.0,
                    mean_delta_shadow_iou=_safe_mean(b["d_iou"]),
                    mean_delta_slip_mae=_safe_mean(b["d_slip"]),
                    mean_delta_horizon_rmse_px=_safe_mean(b["d_hor"]),
                    observed_params_samples=b["params"][:12],
                )
            )

        stats_by_action = {s.action_type: s for s in action_stats}
        candidates = self._synthesize_skill_candidates(stats_by_action)

        return DistillationReport(
            source_trajectory_files=list(source_files or []),
            train_sites_analyzed=sorted(sites_seen),
            total_steps_analyzed=len(steps),
            accepted_patch_steps=accepted_steps,
            rejected_patch_steps=rejected_steps,
            action_stats=action_stats,
            distilled_skills=candidates,
        )

    @staticmethod
    def _synthesize_skill_candidates(
        stats_by_action: dict[str, ActionStats],
    ) -> list[DistilledSkillCandidate]:
        """Map verified recurring Teacher action statistics into canonical distilled skills."""
        candidates: list[DistilledSkillCandidate] = []

        # Skill 1: TAR Megaripple FFT Filter + False Mega-Boulder Rejection
        tar_s = stats_by_action.get("enable_tar_fft_filter")
        del_s = stats_by_action.get("delete_boulders_in_roi")
        if (tar_s and tar_s.n_accepted > 0) or (del_s and del_s.n_accepted > 0):
            sites = sorted(
                set((tar_s.sites_observed if tar_s else []) + (del_s.sites_observed if del_s else []))
            )
            n_acc = (tar_s.n_accepted if tar_s else 0) + (del_s.n_accepted if del_s else 0)
            comp_vals = [
                s.mean_delta_composite for s in (tar_s, del_s) if s is not None and s.n_accepted > 0
            ]
            iou_vals = [
                s.mean_delta_shadow_iou
                for s in (tar_s, del_s)
                if s is not None and s.mean_delta_shadow_iou is not None
            ]
            candidates.append(
                DistilledSkillCandidate(
                    skill_name="tar_fft_ripple_filter_and_patch",
                    source_action_types=[
                        t for t in ("enable_tar_fft_filter", "delete_boulders_in_roi") if t in stats_by_action
                    ],
                    trigger_symptom="periodic_ripple_false_boulders_and_excess_fp_shadows",
                    description=(
                        "Run 2D windowed FFT TAR megaripple detection on HiRISE ortho before "
                        "boulder blob extraction, filtering elongated periodic ripple troughs "
                        "and auto-painting physically bounded `tar_megaripple` terramechanics patches."
                    ),
                    supporting_sites=sites,
                    n_accepted_uses=n_acc,
                    mean_delta_composite=_safe_mean(comp_vals) or 0.0,
                    mean_delta_shadow_iou=_safe_mean(iou_vals),
                )
            )

        # Skill 2: CRISM + Slope + TAR Orbital Terramechanics Initialization & Slip Calibration
        paint_s = stats_by_action.get("paint_soil_patch")
        man_s = stats_by_action.get("adjust_soil_manifold")
        if (paint_s and paint_s.n_accepted > 0) or (man_s and man_s.n_accepted > 0):
            sites = sorted(
                set(
                    (paint_s.sites_observed if paint_s else [])
                    + (man_s.sites_observed if man_s else [])
                )
            )
            n_acc = (paint_s.n_accepted if paint_s else 0) + (man_s.n_accepted if man_s else 0)
            comp_vals = [
                s.mean_delta_composite
                for s in (paint_s, man_s)
                if s is not None and s.n_accepted > 0
            ]
            slip_vals = [
                s.mean_delta_slip_mae
                for s in (paint_s, man_s)
                if s is not None and s.mean_delta_slip_mae is not None
            ]
            # Extract median observed manifold parameters per geologic unit
            unit_priors: dict[str, dict[str, list[float]]] = defaultdict(
                lambda: {"lambda": [], "delta_phi": []}
            )
            for s in (paint_s, man_s):
                if s is None:
                    continue
                for samp in s.observed_params_samples:
                    u = samp.get("target_unit") or samp.get("geologic_unit")
                    if u:
                        if "stiffness_scale_lambda" in samp:
                            unit_priors[str(u)]["lambda"].append(
                                float(samp["stiffness_scale_lambda"])
                            )
                        if "friction_delta_deg" in samp:
                            unit_priors[str(u)]["delta_phi"].append(
                                float(samp["friction_delta_deg"])
                            )
            calibrated = {
                u: {
                    "mean_lambda": _safe_mean(vals["lambda"]),
                    "mean_delta_phi": _safe_mean(vals["delta_phi"]),
                }
                for u, vals in unit_priors.items()
            }
            candidates.append(
                DistilledSkillCandidate(
                    skill_name="crism_slope_terramechanics_prior",
                    source_action_types=[
                        t for t in ("paint_soil_patch", "adjust_soil_manifold") if t in stats_by_action
                    ],
                    trigger_symptom="slip_longitudinal_mismatch_across_slope_and_mineral_units",
                    description=(
                        "Initialize spatially heterogeneous Bekker-Wong patches from CRISM SR "
                        "mineralogy + DTM slope + TAR mask, and apply JPL-bounded 2-DOF stiffness/"
                        "friction manifold calibration stratified by flat pavement vs. steep delta slopes."
                    ),
                    supporting_sites=sites,
                    n_accepted_uses=n_acc,
                    mean_delta_composite=_safe_mean(comp_vals) or 0.0,
                    mean_delta_slip_mae=_safe_mean(slip_vals),
                    calibrated_priors=calibrated,
                )
            )

        # Skill 3: Slope-Aware Missing Boulder Recall & Height Calibration
        add_s = stats_by_action.get("add_boulder")
        scale_s = stats_by_action.get("scale_boulder_heights")
        if (add_s and add_s.n_accepted > 0) or (scale_s and scale_s.n_accepted > 0):
            sites = sorted(
                set(
                    (add_s.sites_observed if add_s else [])
                    + (scale_s.sites_observed if scale_s else [])
                )
            )
            n_acc = (add_s.n_accepted if add_s else 0) + (scale_s.n_accepted if scale_s else 0)
            comp_vals = [
                s.mean_delta_composite
                for s in (add_s, scale_s)
                if s is not None and s.n_accepted > 0
            ]
            iou_vals = [
                s.mean_delta_shadow_iou
                for s in (add_s, scale_s)
                if s is not None and s.mean_delta_shadow_iou is not None
            ]
            candidates.append(
                DistilledSkillCandidate(
                    skill_name="slope_aware_boulder_shadow_refiner",
                    source_action_types=[
                        t for t in ("add_boulder", "scale_boulder_heights") if t in stats_by_action
                    ],
                    trigger_symptom="missing_fn_boulder_shadows_and_height_bias",
                    description=(
                        "Recover undetected shadow-casting boulders at FN hotspots using exact "
                        "slope-corrected shadow inversion and prune unphysically tall outlier blobs."
                    ),
                    supporting_sites=sites,
                    n_accepted_uses=n_acc,
                    mean_delta_composite=_safe_mean(comp_vals) or 0.0,
                    mean_delta_shadow_iou=_safe_mean(iou_vals),
                )
            )

        # Skill 4: Hapke Single-Scattering Albedo & Atmospheric Dust Photometric Calibration
        hapke_s = stats_by_action.get("tune_hapke")
        if hapke_s and hapke_s.n_accepted > 0:
            ws = [float(p["default_w"]) for p in hapke_s.observed_params_samples if "default_w" in p]
            bs = [float(p["default_b"]) for p in hapke_s.observed_params_samples if "default_b" in p]
            taus = [float(p["dust_tau"]) for p in hapke_s.observed_params_samples if "dust_tau" in p]
            candidates.append(
                DistilledSkillCandidate(
                    skill_name="hapke_albedo_dust_calibrator",
                    source_action_types=["tune_hapke"],
                    trigger_symptom="orbital_reflectance_l1_bias_or_navcam_contrast_drift",
                    description=(
                        "Match Hapke single-scattering albedo `w`, phase asymmetry `b`, and "
                        "Martian dust optical depth `tau` directly to local HiRISE ortho DN quantiles."
                    ),
                    supporting_sites=hapke_s.sites_observed,
                    n_accepted_uses=hapke_s.n_accepted,
                    mean_delta_composite=hapke_s.mean_delta_composite,
                    mean_delta_shadow_iou=hapke_s.mean_delta_shadow_iou,
                    calibrated_priors={
                        "mean_default_w": _safe_mean(ws),
                        "mean_default_b": _safe_mean(bs),
                        "mean_dust_tau": _safe_mean(taus),
                    },
                )
            )

        return candidates

    def verify_evolved_skills_gate(
        self,
        *,
        test_targets: Optional[list[str]] = None,
        python_exe: Optional[str] = None,
    ) -> PytestGateResult:
        """Run automated pytest verification gate before signing off evolved Mars skills."""
        exe = python_exe or sys.executable
        targets = test_targets or ["tests/test_agents_and_skills.py"]
        cmd = [exe, "-m", "pytest", *targets, "-v"]
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=str(self.repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        dur = round(time.perf_counter() - t0, 3)
        evolved_path = (
            self.repo_root / "src" / "astrocompile" / "skills" / "evolved_mars_skills.py"
        )
        sha = _sha256_file(evolved_path) if evolved_path.exists() else None
        return PytestGateResult(
            passed=(proc.returncode == 0),
            returncode=proc.returncode,
            command=cmd,
            duration_s=dur,
            stdout_tail="\n".join(proc.stdout.splitlines()[-30:]),
            stderr_tail="\n".join(proc.stderr.splitlines()[-20:]),
            evolved_skills_sha256=sha,
        )

    def write_distillation_artifacts(
        self,
        report: DistillationReport,
        out_dir: str | Path,
    ) -> tuple[Path, Path]:
        """Write `distillation_report.json` and human-readable `distillation_report.md` (pure LF)."""
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        json_path = out_p / "distillation_report.json"
        md_path = out_p / "distillation_report.md"

        json_path.write_text(
            report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
        )

        lines = [
            "# AstroCompile Harness Evolving — Skill Distillation Report",
            "",
            f"- **Created (UTC)**: `{report.created_utc}`",
            f"- **Train-Evolve Sites Analyzed** (`segments 1–10 ONLY`): `{', '.join(report.train_sites_analyzed)}`",
            f"- **Total Trajectory Steps**: `{report.total_steps_analyzed}` (`{report.accepted_patch_steps}` accepted patches, `{report.rejected_patch_steps}` rejected patches)",
        ]
        if report.pytest_gate is not None:
            status = "PASSED" if report.pytest_gate.passed else "FAILED"
            lines.append(
                f"- **Automated Pytest Gate**: **{status}** (`rc={report.pytest_gate.returncode}`, `{report.pytest_gate.duration_s}s`, `sha256={report.pytest_gate.evolved_skills_sha256}`)"
            )
        lines.extend(
            [
                "",
                "## Action Gain Attribution",
                "",
                "| Action Type | Accepted / Total | Accept Rate | Mean ΔComposite | Mean ΔShadow IoU | Mean ΔSlip MAE | Sites |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for s in report.action_stats:
            iou_s = f"{s.mean_delta_shadow_iou:+.4f}" if s.mean_delta_shadow_iou is not None else "—"
            slip_s = f"{s.mean_delta_slip_mae:+.4f}" if s.mean_delta_slip_mae is not None else "—"
            lines.append(
                f"| `{s.action_type}` | {s.n_accepted}/{s.n_total} | {s.acceptance_rate:.1%} | "
                f"{s.mean_delta_composite:+.4f} | {iou_s} | {slip_s} | {', '.join(s.sites_observed)} |"
            )

        lines.extend(["", "## Distilled Mars Skills", ""])
        for sk in report.distilled_skills:
            lines.append(f"### `{sk.skill_name}`")
            lines.append(f"- **Trigger**: `{sk.trigger_symptom}`")
            lines.append(f"- **Source Actions**: `{', '.join(sk.source_action_types)}` ({sk.n_accepted_uses} accepted uses across `{', '.join(sk.supporting_sites)}`)")
            lines.append(f"- **Description**: {sk.description}")
            if sk.calibrated_priors:
                lines.append(f"- **Calibrated Priors**: `{json.dumps(sk.calibrated_priors)}`")
            lines.append("")

        md_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
        return json_path, md_path
