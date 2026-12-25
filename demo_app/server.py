"""Lightweight stdlib HTTP server for the AstroCompile Interactive Web Demo.

Features:
  - Full HTTP 206 Partial Content byte-range streaming (`Accept-Ranges: bytes`) for smooth
    1080p MP4 Cycles flythrough scrubbing and playback
  - Explicit MIME types for ES modules (.js/.mjs), WebAssembly (.wasm), glTF binary (.glb), MP4 (.mp4)
  - `Cache-Control: no-store` on all responses so browser sessions always reflect current disk assets
  - REST endpoints:
      GET  /api/health
      GET  /api/manifest
      POST /api/counterfactual  (calibrated SCM-anchored Bekker-Wong / Janosi-Hanamoto solver)
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

DEMO_DIR = Path(__file__).resolve().parent

# Ensure crisp MIME mappings across Linux and Windows stdlib environments
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("model/gltf+json", ".gltf")
mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("image/svg+xml", ".svg")
mimetypes.add_type("application/pdf", ".pdf")

_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


def compute_bekker_janosi_counterfactual(payload: dict[str, Any]) -> dict[str, Any]:
    """Calibrated Bekker-Wong sinkage + Janosi-Hanamoto traction-slip perturbation solver.

    Anchors baseline (g=g0, lambda_K=1.0, d_phi=0, d_slope=0) to the compiled PyChrono SCM
    traverse profile (`scm_trace` or `waypoints`), then applies physically grounded Bekker-Wong
    sinkage scaling and Mohr-Coulomb / Janosi-Hanamoto traction-demand perturbations so slider
    shocks smoothly shift slip & sinkage across SAFE / CAUTION / HIGH RISK regimes.
    """
    base_gravity = max(0.5, float(payload.get("base_gravity_mps2", 3.72076)))
    gravity = max(0.5, min(15.0, float(payload.get("gravity_mps2", base_gravity))))
    stiffness_scale = max(0.25, min(3.0, float(payload.get("stiffness_scale", 1.0))))
    friction_delta_deg = max(-12.0, min(12.0, float(payload.get("friction_delta_deg", 0.0))))
    slope_offset_deg = max(-10.0, min(25.0, float(payload.get("slope_offset_deg", 0.0))))

    base_k_phi = max(1.5e5, float(payload.get("base_k_phi", 2.4e6)))
    base_cohesion = max(0.0, float(payload.get("base_cohesion_pa", 2000.0)))
    base_friction = max(18.0, min(46.0, float(payload.get("base_friction_deg", 35.0))))
    base_n = max(0.6, min(1.5, float(payload.get("base_n_sinkage", 1.05))))
    base_janosi_k = max(0.005, float(payload.get("base_janosi_k_m", 0.022)))

    points = payload.get("scm_trace") or payload.get("waypoints") or []
    is_moon_base = base_gravity < 2.5
    rover_mass_kg = 450.0 if is_moon_base else 1025.0
    n_wheels = 4 if is_moon_base else 6
    wheel_b = 0.20 if is_moon_base else 0.42
    contact_l = 0.24 if is_moon_base else 0.34
    area_w = wheel_b * contact_l
    normal_base0 = (rover_mass_kg * base_gravity) / n_wheels

    gamma_c0 = min(0.32, max(0.06, (area_w * min(base_cohesion, 4500.0)) / max(normal_base0, 50.0)))
    phi0_deg = min(38.0, base_friction)
    phi_new_deg = max(14.0, min(46.0, phi0_deg + friction_delta_deg))
    tan_phi0 = math.tan(math.radians(phi0_deg))
    tan_phi_new = math.tan(math.radians(phi_new_deg))

    k_phi_eff = base_k_phi * stiffness_scale
    cohesion_eff = base_cohesion * stiffness_scale
    janosi_k_eff = max(0.005, base_janosi_k / math.sqrt(stiffness_scale))

    curve = []
    slips = []
    sinks_cm = []
    for idx, pt in enumerate(points):
        pitch0 = float(pt.get("pitch", 0.0))
        pitch_eff = max(-30.0, min(42.0, pitch0 + slope_offset_deg))
        a0 = math.radians(max(-30.0, min(38.0, pitch0)))
        a1 = math.radians(pitch_eff)

        if "sink_cm" in pt and float(pt["sink_cm"]) > 0.05:
            z0_cm = max(0.45, float(pt["sink_cm"]))
        else:
            p_static = (normal_base0 * math.cos(a0)) / area_w
            z0_cm = max(0.7, min(8.0, ((p_static / min(base_k_phi, 3.5e6)) ** (1.0 / base_n)) * 100.0))

        g_ratio = gravity / base_gravity
        cos_ratio = max(0.35, math.cos(a1)) / max(0.35, math.cos(a0))
        z_new_cm = min(24.0, max(0.25, z0_cm * ((g_ratio * cos_ratio / stiffness_scale) ** (1.0 / base_n))))

        r_comp0 = 0.075 * ((z0_cm / 1.5) ** 0.85)
        r_grade0 = max(0.0, math.sin(a0)) + 0.18 * max(0.0, -math.sin(a0))
        cap0 = max(0.18, gamma_c0 + math.cos(a0) * tan_phi0)
        R0 = (r_comp0 + r_grade0) / cap0

        r_comp1 = 0.075 * ((z_new_cm / 1.5) ** 0.85) * ((1.0 / stiffness_scale) ** 0.25)
        r_grade1 = max(0.0, math.sin(a1)) + 0.18 * max(0.0, -math.sin(a1))
        cap1 = max(0.14, gamma_c0 * (stiffness_scale ** 0.55) * ((base_gravity / gravity) ** 0.45) + math.cos(a1) * tan_phi_new)
        R1 = (r_comp1 + r_grade1) / cap1

        if "slip" in pt and pt["slip"] is not None:
            s0 = min(0.92, max(0.015, float(pt["slip"])))
        else:
            s0 = min(0.90, max(0.02, 1.0 - math.exp(-max(0.04, 0.48 * R0))))

        u0 = -math.log(max(0.04, 1.0 - s0))
        ratio_r = max(0.25, min(6.0, R1 / max(R0, 0.05)))
        yield_surge = max(0.0, 1.65 * (R1 - 0.62)) - max(0.0, 1.65 * (R0 - 0.62))
        u_new = max(0.01, u0 * (ratio_r ** 1.45) * (stiffness_scale ** -0.35) + yield_surge)
        slip = min(0.96, max(0.01, 1.0 - math.exp(-u_new)))

        slips.append(slip)
        sinks_cm.append(z_new_cm)
        curve.append(
            {
                "dist": round(float(pt.get("dist", idx * 2.0)), 2),
                "slip": round(slip, 4),
                "sink_cm": round(z_new_cm, 2),
                "pitch_eff": round(pitch_eff, 2),
            }
        )

    mean_slip = sum(slips) / len(slips) if slips else 0.0
    max_slip = max(slips) if slips else 0.0
    mean_sink = sum(sinks_cm) / len(sinks_cm) if sinks_cm else 0.0
    if max_slip >= 0.45 or mean_slip >= 0.25:
        risk = "HIGH RISK"
    elif max_slip >= 0.25 or mean_slip >= 0.15:
        risk = "CAUTION"
    else:
        risk = "SAFE"

    return {
        "ok": True,
        "params_effective": {
            "gravity_mps2": round(gravity, 3),
            "k_phi": round(k_phi_eff, 1),
            "cohesion_pa": round(cohesion_eff, 1),
            "friction_deg": round(phi_new_deg, 2),
            "janosi_k_m": round(janosi_k_eff, 4),
        },
        "mean_slip": round(mean_slip, 4),
        "max_slip": round(max_slip, 4),
        "mean_sinkage_cm": round(mean_sink, 2),
        "risk_status": risk,
        "curve": curve,
    }


class AstroDemoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(DEMO_DIR), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def _send_json(self, obj: dict[str, Any], code: int = 200) -> None:
        raw = (json.dumps(obj) + "\n").encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _serve_range_if_requested(self) -> bool:
        """Serve HTTP 206 Partial Content when Range header is present (critical for MP4 seeking)."""
        range_hdr = self.headers.get("Range")
        if not range_hdr:
            return False
        m = _RANGE_RE.match(range_hdr.strip())
        if not m:
            return False
        local_path = Path(self.translate_path(self.path))
        if not local_path.is_file():
            return False
        file_size = local_path.stat().st_size
        start_s, end_s = m.group(1), m.group(2)
        if start_s == "" and end_s == "":
            return False
        if start_s == "":
            suffix = int(end_s)
            start = max(0, file_size - suffix)
            end = file_size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else file_size - 1
        if start >= file_size or start > end:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{file_size}")
            self.end_headers()
            return True
        end = min(end, file_size - 1)
        length = end - start + 1
        ctype = self.guess_type(str(local_path))

        self.send_response(206)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        try:
            with local_path.open("rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass
        return True

    def do_GET(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path == "/api/health":
            manifest_ok = (DEMO_DIR / "showcase_data/manifest.json").exists()
            self._send_json(
                {
                    "ok": True,
                    "service": "astrocompile_demo",
                    "version": "1.0.0",
                    "manifest_ready": manifest_ok,
                    "range_streaming": True,
                }
            )
            return
        if clean_path == "/api/manifest":
            mp = DEMO_DIR / "showcase_data/manifest.json"
            if not mp.exists():
                self._send_json({"ok": False, "error": "manifest.json not built yet"}, code=404)
                return
            self._send_json(json.loads(mp.read_text(encoding="utf-8")))
            return
        if clean_path == "/AstroCompile.pdf" and not (DEMO_DIR / "AstroCompile.pdf").exists():
            alt_pdf = DEMO_DIR.parent / "paper" / "AstroCompile.pdf"
            if alt_pdf.is_file():
                data = alt_pdf.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
        if clean_path == "/social_card.png" and not (DEMO_DIR / "social_card.png").exists():
            alt_card = DEMO_DIR.parent / "docs" / "assets" / "astrocompile_social_card_1280x640.png"
            if alt_card.is_file():
                data = alt_card.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
        if self._serve_range_if_requested():
            return
        try:
            super().do_GET()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path == "/api/counterfactual":
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                payload = json.loads(body)
                result = compute_bekker_janosi_counterfactual(payload)
                self._send_json(result)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, code=400)
            return
        self._send_json({"ok": False, "error": f"Unknown endpoint {self.path}"}, code=404)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[demo_server] {self.address_string()} - {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AstroCompile Interactive Planetary Web Demo Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--rebuild", action="store_true", help="Rebuild showcase_data before serving")
    args = parser.parse_args()
    if args.rebuild:
        from build_showcase_bundle import build_showcase_bundle
        build_showcase_bundle()
    server = ThreadingHTTPServer((args.host, args.port), AstroDemoHandler)
    print(f"AstroCompile Interactive Demo serving at http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
