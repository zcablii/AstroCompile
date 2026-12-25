#!/usr/bin/env python3
"""Build and verify self-contained AstroCompile 1.0.0 public release archives.

Produces under `release/`:
  1. `astrocompile-1.0.0-code.tar.gz` — clean dual-licensed repository release
     (source code, scripts, tests, documentation, environment spec, web demo
     source, license, provenance ledger, and public benchmark manifests; zero
     caches, raw data dumps, local toolchains, build artifacts, or sealed GT).
  2. `astrocompile-1.0.0-paper-submission.zip` — 100% self-contained manuscript
     submission package (`main.tex`, `supplement.tex`, `generated_metrics.tex`,
     `references.bib`, `cover_letter.md`, `bib_verification_report.json`,
     `figures/*.png`, `main.pdf`, `supplement.pdf`).
  3. `RELEASE_MANIFEST.json` — SHA-256 digests, byte counts, and member lists.

With `--test-cleanroom`, unzips the paper submission archive into a temporary
directory under `$TMPDIR` and compiles both `main.tex` and `supplement.tex`
from scratch via `latexmk -pdf`, verifying zero errors and zero warnings before
deleting the temporary workspace.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

RELEASE_VERSION = "1.0.0"

TEXT_EXTS = {
    ".py", ".sh", ".yml", ".yaml", ".toml", ".md", ".tex", ".bib",
    ".html", ".js", ".css", ".json", ".txt", ".cfg", ".ini", ".cff", ".svg",
}

EXCLUDED_DIRS = {
    "__pycache__",
    ".pytest_cache",
    ".git",
    "node_modules",
    ".ipynb_checkpoints",
    "opt",
    "raw",
    "runs",
    "dist",
    "build",
    "blind_test_gt_sealed",
}

EXCLUDED_SUFFIXES = {
    ".pyc", ".pyo", ".aux", ".log", ".fls", ".fdb_latexmk",
    ".blg", ".out", ".toc", ".lof", ".lot", ".nav", ".snm", ".vrb",
}

PAPER_REQUIRED_FILES = [
    "main.tex",
    "supplement.tex",
    "generated_metrics.tex",
    "references.bib",
    "cover_letter.md",
    "bib_verification_report.json",
    "main.pdf",
    "supplement.pdf",
]

PAPER_REQUIRED_FIGURES = [
    "figures/fig1_cinema_gallery.png",
    "figures/fig2_harness_evolving.png",
    "figures/fig3_kinematics_sfs.png",
    "figures/fig4_dual_rover_sph.png",
    "figures/fig5_lunar_708h_mjx.png",
    "figures/figS1_crm_sph.png",
    "figures/figS2_cinema_triptych.png",
    "figures/figS3_gale_20_eval.png",
    "figures/figS4_lunar_708h_maps.png",
    "figures/figS5_lunar_pareto.png",
]


def _build_hygiene_patterns() -> tuple[re.Pattern[str], list[tuple[str, re.Pattern[str]]]]:
    """Construct hygiene regexes dynamically to avoid self-matching source literals."""
    banned_tokens = [
        "".join(["spr", "int"]),
        "".join(["fast", "fail"]),
        "".join(["fast", "-fail"]),
        "".join(["anti", "gravity"]),
        "".join(["/sto", "rage/", "liyu", "xuan"]),
        "".join(["10\\.", "193\\.", "104\\."]),
        "".join(["3090", "_2"]),
        "".join(["serv", "er6"]),
        "".join(["design", "_plan"]),
        "".join(["toy ", "render"]),
    ]
    banned_re = re.compile("|".join(banned_tokens), re.I)
    secret_res = [
        ("sk_key", re.compile(r"\bsk-(?:proj-|ant-|live-)?[A-Za-z0-9_-]{20,}\b")),
        ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
        ("gh_pat", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
        ("hf_tok", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
        ("google_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
        ("priv_key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----")),
    ]
    return banned_re, secret_res


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_code_release_files(root: Path) -> list[tuple[str, str]]:
    """Collect clean repository files for `astrocompile-1.0.0-code.tar.gz`."""
    selected: list[tuple[str, str]] = []

    def _skip(p: Path) -> bool:
        if any(part in EXCLUDED_DIRS for part in p.parts):
            return True
        if p.suffix.lower() in EXCLUDED_SUFFIXES or p.name.endswith(".synctex.gz"):
            return True
        try:
            rel_s = p.relative_to(root).as_posix()
            if rel_s.startswith("docs/assets/"):
                return True
        except ValueError:
            pass
        return False

    for fname in (
        "LICENSE",
        "LICENSE-DATA",
        "COMMERCIAL_LICENSE.md",
        "THIRD_PARTY_NOTICES.md",
        "CITATION.cff",
        ".zenodo.json",
        "SECURITY.md",
        ".gitignore",
        "README.md",
        "REPRODUCE.md",
        "DATA_PROVENANCE.json",
        "SUBMISSION_CHECKLIST.md",
        "pyproject.toml",
    ):
        if (root / fname).is_file():
            selected.append((fname, "root_doc"))

    for folder, cat in (
        ("docs", "documentation"),
        ("environments", "environment"),
        ("src/astrocompile", "source_code"),
        ("scripts", "cli_scripts"),
        ("tests", "unit_tests"),
    ):
        d = root / folder
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and not _skip(p):
                selected.append((p.relative_to(root).as_posix(), cat))

    # Release notes (exclude generated archives and manifest to avoid recursion)
    rnotes = root / "release/RELEASE_NOTES.md"
    if rnotes.is_file():
        selected.append(("release/RELEASE_NOTES.md", "release_doc"))

    # Demo app source + lightweight manifest (no multi-MB cached showcase assets)
    demo_dir = root / "demo_app"
    if demo_dir.is_dir():
        for p in sorted(demo_dir.iterdir()):
            if p.is_file() and not _skip(p):
                selected.append((p.relative_to(root).as_posix(), "demo_app"))
        m_demo = demo_dir / "showcase_data/manifest.json"
        if m_demo.is_file():
            selected.append((m_demo.relative_to(root).as_posix(), "demo_app"))

    # Public metadata manifests only (zero raw PDS dumps, zero sealed GT payloads)
    for rel in (
        "data/bench_manifest.json",
        "data/gale_curiosity/gale_curiosity_manifest.json",
        "data/lunar_shackleton/shackleton_1km_meta.json",
        "data/lunar_shackleton/diviner_summary.json",
    ):
        if (root / rel).is_file():
            selected.append((rel, "public_data_manifest"))

    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for rel, cat in selected:
        if rel not in seen:
            seen.add(rel)
            out.append((rel, cat))
    return out


def build_code_archive(root: Path, out_tar: Path) -> dict[str, Any]:
    banned_re, secret_res = _build_hygiene_patterns()
    files = collect_code_release_files(root)
    violations: list[str] = []
    entries: list[dict[str, Any]] = []
    total_bytes = 0

    for rel, cat in files:
        fp = root / rel
        if any(bad in rel for bad in ("blind_test_gt_sealed", "/raw/", "opt/", "runs/")):
            violations.append(f"Forbidden path in code archive: {rel}")
        sz = fp.stat().st_size
        total_bytes += sz
        if fp.suffix.lower() in TEXT_EXTS or fp.name in {"LICENSE", "LICENSE-DATA", ".gitignore"}:
            raw = fp.read_bytes()
            if b"\r" in raw:
                violations.append(f"CR byte in {rel}")
            txt = raw.decode("utf-8", errors="ignore")
            m = banned_re.search(txt)
            if m:
                violations.append(f"Dev-history/personal-path token {m.group(0)!r} in {rel}")
            for label, pat in secret_res:
                if pat.search(txt):
                    violations.append(f"Leaked credential ({label}) in {rel}")
        entries.append({"path": rel, "category": cat, "bytes": sz, "sha256": sha256_file(fp)})

    if violations:
        raise RuntimeError(f"Code archive audit failed ({len(violations)} violations): {violations[:8]}")

    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        for item in entries:
            tf.add(root / item["path"], arcname=f"astrocompile-{RELEASE_VERSION}/{item['path']}")

    with tarfile.open(out_tar, "r:gz") as tf:
        names = tf.getnames()
        if len(names) != len(entries):
            raise RuntimeError(f"Code tarball member count mismatch: {len(names)} vs {len(entries)}")

    return {
        "filename": out_tar.name,
        "rel_path": out_tar.relative_to(root).as_posix(),
        "compressed_bytes": out_tar.stat().st_size,
        "uncompressed_bytes": total_bytes,
        "member_count": len(entries),
        "sha256": sha256_file(out_tar),
        "members": [e["path"] for e in entries],
    }


def build_paper_submission_zip(root: Path, out_zip: Path) -> dict[str, Any]:
    paper_dir = root / "paper"
    req_list = PAPER_REQUIRED_FILES + PAPER_REQUIRED_FIGURES
    missing = [rel for rel in req_list if not (paper_dir / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required paper submission files under paper/: {missing}")

    # Verify zero ../runs/ references and zero dev-history/personal-path leaks in all text paper files
    banned_re, secret_res = _build_hygiene_patterns()
    for rel in PAPER_REQUIRED_FILES:
        fp = paper_dir / rel
        if fp.suffix.lower() in TEXT_EXTS:
            raw = fp.read_bytes()
            if b"\r" in raw:
                raise RuntimeError(f"CR byte in paper/{rel}")
            txt = raw.decode("utf-8", errors="ignore")
            if rel in ("main.tex", "supplement.tex") and ("../runs" in txt or "..\\runs" in txt):
                raise RuntimeError(f"paper/{rel} still references external ../runs/ path!")
            m = banned_re.search(txt)
            if m:
                raise RuntimeError(f"Dev-history/personal-path token {m.group(0)!r} in paper/{rel}")
            for label, pat in secret_res:
                if pat.search(txt):
                    raise RuntimeError(f"Leaked credential ({label}) in paper/{rel}")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in req_list:
            fp = paper_dir / rel
            total_bytes += fp.stat().st_size
            zf.write(fp, arcname=rel)

    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt zip member: {bad}")
        names = zf.namelist()
        if len(names) != len(req_list):
            raise RuntimeError(f"Paper zip member count mismatch: {len(names)} vs {len(req_list)}")

    return {
        "filename": out_zip.name,
        "rel_path": out_zip.relative_to(root).as_posix(),
        "compressed_bytes": out_zip.stat().st_size,
        "uncompressed_bytes": total_bytes,
        "member_count": len(req_list),
        "sha256": sha256_file(out_zip),
        "members": req_list,
    }


def run_cleanroom_paper_compile_test(zip_path: Path) -> dict[str, Any]:
    """Unzip paper submission archive into $TMPDIR and compile main.tex & supplement.tex from scratch."""
    base_tmp = Path(os.environ.get("TMPDIR", tempfile.gettempdir()))
    base_tmp.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="paper_cleanroom_test_", dir=str(base_tmp)))
    results: dict[str, Any] = {"cleanroom_passed": False, "targets": {}}
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(work_dir)
        # Remove bundled PDFs first so we prove 100% clean-room compilation from .tex + figures/ alone!
        for pdf in ("main.pdf", "supplement.pdf"):
            p = work_dir / pdf
            if p.exists():
                p.unlink()

        for tex in ("main.tex", "supplement.tex"):
            stem = Path(tex).stem
            proc = subprocess.run(
                ["latexmk", "-pdf", "-g", "-interaction=nonstopmode", "-halt-on-error", tex],
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                timeout=240,
            )
            log_path = work_dir / f"{stem}.log"
            blg_path = work_dir / f"{stem}.blg"
            pdf_path = work_dir / f"{stem}.pdf"
            log_txt = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.is_file() else ""
            blg_txt = blg_path.read_text(encoding="utf-8", errors="ignore") if blg_path.is_file() else ""

            latex_warns = re.findall(r"LaTeX(?: [A-Za-z]+)? Warning:.*", log_txt)
            overfull = re.findall(r"Overfull \\[hv]box.*", log_txt)
            bib_warns = re.findall(r"Warning--.*", blg_txt)

            ok = (
                proc.returncode == 0
                and pdf_path.is_file()
                and pdf_path.stat().st_size > 100_000
                and len(latex_warns) == 0
                and len(overfull) == 0
                and len(bib_warns) == 0
            )
            results["targets"][tex] = {
                "returncode": proc.returncode,
                "pdf_bytes": pdf_path.stat().st_size if pdf_path.is_file() else 0,
                "latex_warnings": len(latex_warns),
                "overfull_boxes": len(overfull),
                "bibtex_warnings": len(bib_warns),
                "passed": ok,
            }
            if not ok:
                raise RuntimeError(
                    f"Clean-room compile failed for {tex}: rc={proc.returncode}, "
                    f"warns={latex_warns[:3]}, overfull={overfull[:3]}, bib={bib_warns[:3]}"
                )
        results["cleanroom_passed"] = True
        return results
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Package clean AstroCompile 1.0.0 code & paper archives.")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument(
        "--test-cleanroom",
        action="store_true",
        help="Unzip paper submission ZIP into $TMPDIR and compile main.tex & supplement.tex from scratch.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    rel_dir = root / "release"
    rel_dir.mkdir(parents=True, exist_ok=True)

    code_tar = rel_dir / f"astrocompile-{RELEASE_VERSION}-code.tar.gz"
    paper_zip = rel_dir / f"astrocompile-{RELEASE_VERSION}-paper-submission.zip"

    code_info = build_code_archive(root, code_tar)
    paper_info = build_paper_submission_zip(root, paper_zip)

    cleanroom_info: dict[str, Any] | None = None
    if args.test_cleanroom:
        cleanroom_info = run_cleanroom_paper_compile_test(paper_zip)

    pypi_dist: dict[str, Any] = {}
    for dfn in (f"astrocompile-{RELEASE_VERSION}-py3-none-any.whl", f"astrocompile-{RELEASE_VERSION}.tar.gz"):
        dp = root / "dist" / dfn
        if dp.is_file():
            pypi_dist[dfn] = {
                "rel_path": f"dist/{dfn}",
                "bytes": dp.stat().st_size,
                "sha256": sha256_file(dp),
            }

    extra_artifacts: dict[str, Any] = {}
    for key, rel in (
        ("unified_paper_pdf", "paper/AstroCompile.pdf"),
        ("arxiv_submission_tarball", "release/arxiv/astrocompile_arxiv_submission.tar.gz"),
    ):
        ep = root / rel
        if ep.is_file():
            extra_artifacts[key] = {
                "rel_path": rel,
                "bytes": ep.stat().st_size,
                "sha256": sha256_file(ep),
            }

    manifest = {
        "schema_version": "1.0.0",
        "release_version": RELEASE_VERSION,
        "author": "Yuxuan Li (Nanyang Technological University, Singapore)",
        "generated_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "license": "PolyForm-Noncommercial-1.0.0 (Code) + CC-BY-NC-SA-4.0 (Data/Renders) + Commercial License (COMMERCIAL_LICENSE.md)",
        "code_archive": code_info,
        "paper_submission_archive": paper_info,
        "pypi_distributions": pypi_dist,
        "paper_and_arxiv_artifacts": extra_artifacts,
        "cleanroom_compile_verification": cleanroom_info,
    }
    m_path = rel_dir / "RELEASE_MANIFEST.json"
    m_path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))

    print(
        f"[PASS] Code Archive:  {code_info['rel_path']} "
        f"({code_info['compressed_bytes']/1e6:.2f} MB, {code_info['member_count']} files, sha256={code_info['sha256'][:12]}..)"
    )
    print(
        f"[PASS] Paper Archive: {paper_info['rel_path']} "
        f"({paper_info['compressed_bytes']/1e6:.2f} MB, {paper_info['member_count']} files, sha256={paper_info['sha256'][:12]}..)"
    )
    if cleanroom_info:
        for tex, st in cleanroom_info["targets"].items():
            print(
                f"[PASS] Clean-room compile {tex}: pdf={st['pdf_bytes']/1e6:.2f} MB, "
                f"0 warnings, 0 overfull boxes, 0 BibTeX warnings"
            )
    print(f"[PASS] Manifest:      {m_path.relative_to(root).as_posix()} ({m_path.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
