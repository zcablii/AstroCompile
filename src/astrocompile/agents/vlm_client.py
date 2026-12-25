"""Unified OpenAI-compatible multimodal VLM client for AstroCompile Geo-Critic & Coder.

Supports:
  - Self-hosted local OpenAI-compatible Vision-Language servers (e.g., llama.cpp / vLLM)
    (e.g., Qwen4-35B-A3B / Qwen3.8-27B / Qwen3-VL via vLLM/SGLang/llama.cpp).
  - Base64 multi-panel residual PNG encoding with optional safe downscaling.
  - Extraction of `<think>...</think>` reasoning traces alongside strict JSON `WorldPatch` output.
  - Dynamic binding to `astrocompile.schemas.WorldPatch` with Pydantic validation & repair retries.
  - Anti-memorization prompt anonymization (Guardrail #2: Anony-Coords).
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
from pydantic import BaseModel, ConfigDict, Field, ValidationError

import astrocompile.schemas as ac_schemas


# --- Fallback WorldPatch schema used only if schemas.WorldPatch is not yet landed ---
class _FallbackWorldPatchAction(BaseModel):
    model_config = ConfigDict(extra="allow")

    action: Literal[
        "delete_boulders_in_roi",
        "add_boulder",
        "paint_soil_patch",
        "adjust_soil_manifold",
        "tune_hapke",
        "enable_tar_fft_filter",
        "scale_boulder_heights",
    ]
    reason: str = Field(default="")


class _FallbackWorldPatch(BaseModel):
    model_config = ConfigDict(extra="allow")

    site_id: Optional[str] = None
    iteration: int = Field(default=0, ge=0)
    diagnosis: str = Field(default="")
    actions: list[_FallbackWorldPatchAction] = Field(default_factory=list)


def get_world_patch_model() -> type[BaseModel]:
    """Return authoritative `astrocompile.schemas.WorldPatch` when present, else fallback."""
    model = getattr(ac_schemas, "WorldPatch", None)
    if model is not None and isinstance(model, type) and issubclass(model, BaseModel):
        return model
    return _FallbackWorldPatch


class VLMConfig(BaseModel):
    """Configuration for the OpenAI-compatible multimodal VLM client."""

    model_config = ConfigDict(extra="forbid")

    base_url: str = Field(
        default_factory=lambda: os.environ.get(
            "ASTROCOMPILE_VLM_BASE_URL",
            os.environ.get("ASTROCOMPILE_VLM_URL", os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8091/v1")),
        )
    )
    api_key: str = Field(
        default_factory=lambda: os.environ.get(
            "ASTROCOMPILE_VLM_API_KEY",
            os.environ.get("OPENAI_API_KEY", "local-qwen4"),
        )
    )
    model: str = Field(
        default_factory=lambda: os.environ.get("ASTROCOMPILE_VLM_MODEL", "auto")
    )
    temperature: float = Field(default=0.15, ge=0.0, le=2.0)
    max_tokens: int = Field(default=6144, ge=256, le=16384)
    enable_thinking: bool = True
    use_json_object_mode: bool = True
    timeout_s: float = Field(default=180.0, gt=1.0)
    max_retries: int = Field(default=3, ge=1, le=6)
    max_image_dim: int = Field(default=768, ge=256, le=4096)
    anonymize_prompts: bool = True


class VLMPatchResult(BaseModel):
    """Structured result of a single Geo-Critic VLM proposal call."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    patch_dict: Optional[dict[str, Any]] = None
    reasoning_trace: str = ""
    raw_text: str = ""
    model_used: str = ""
    retries_used: int = 0
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: Optional[str] = None


_ANONYMIZE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"jezero_s\d+_d\d+_\d+_sol\d+", re.IGNORECASE), "{anon_id}"),
    (re.compile(r"\b(?:jezero\s+crater|jezero)\b", re.IGNORECASE), "planetary_basin"),
    (re.compile(r"\b(?:south\s+)?s[eé][ií]tah\b", re.IGNORECASE), "aeolian_unit_a"),
    (re.compile(r"\b(?:m[aá]az|neretva|belva|shackleton)\b", re.IGNORECASE), "geologic_region"),
    (re.compile(r"\b(?:perseverance|curiosity|ingenuity|mars\s*2020|m20|msl)\b", re.IGNORECASE), "six_wheel_rover"),
    (re.compile(r"\bsol[\s_-]*\d+\b", re.IGNORECASE), "drive_epoch"),
)


def anonymize_site_prompt_context(text: str, anonymous_site_id: str = "mars_tile_00") -> str:
    """Scrub mission/place/Sol identifiers (Guardrail #2: Anony-Coords) before VLM prompting."""
    cleaned = text
    for pattern, repl in _ANONYMIZE_PATTERNS:
        target = repl.format(anon_id=anonymous_site_id)
        cleaned = pattern.sub(target, cleaned)
    return cleaned


def extract_reasoning_and_json(raw_text: str) -> tuple[str, dict[str, Any]]:
    """Extract optional `<think>...</think>` trace and parse the primary JSON object from VLM output."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty response text from VLM")

    think_blocks = re.findall(r"<think>(.*?)</think>", raw_text, flags=re.DOTALL | re.IGNORECASE)
    reasoning = "\n\n".join(b.strip() for b in think_blocks if b.strip())
    stripped = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    # Handle truncated unclosed <think> tag if model exhausted tokens mid-thought
    if "<think>" in stripped.lower() and "{" in stripped:
        pre, post = re.split(r"<think>", stripped, maxsplit=1, flags=re.IGNORECASE)
        if "{" in post:
            stripped = post[post.find("{") :]
            if pre.strip():
                reasoning = (reasoning + "\n" + pre.strip()).strip()

    # 1. Prefer fenced ```json ... ``` blocks
    fenced_matches = re.findall(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        stripped,
        flags=re.DOTALL | re.IGNORECASE,
    )
    candidates: list[str] = list(fenced_matches)

    # 2. Fallback to balanced brace scan from first '{' to matching '}'
    start_idx = stripped.find("{")
    if start_idx != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start_idx, len(stripped)):
            ch = stripped[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidates.append(stripped[start_idx : i + 1])
                        break

    last_err: Optional[Exception] = None
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return reasoning, obj
        except json.JSONDecodeError as exc:
            last_err = exc
            # Light repair for trailing commas before } or ]
            repaired = re.sub(r",\s*([}\]])", r"\1", cand)
            try:
                obj = json.loads(repaired)
                if isinstance(obj, dict):
                    return reasoning, obj
            except json.JSONDecodeError as exc2:
                last_err = exc2

    raise ValueError(
        f"Failed to parse a JSON object from VLM response (last error: {last_err}); "
        f"snippet={stripped[:240]!r}"
    )


def encode_image_b64(image_path: str | Path, max_dim: int = 1024) -> str:
    """Read an image file, safely downscale if larger than `max_dim`, and return PNG data URI."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Visual evidence PNG not found: {path}")

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raw_bytes = path.read_bytes()
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return f"data:image/png;base64,{b64}"

    h, w = img.shape[:2]
    longest = max(h, w)
    if longest > max_dim:
        scale = max_dim / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"OpenCV failed to PNG-encode image: {path}")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_schema_prompt_block(patch_model: type[BaseModel]) -> str:
    """Serialize compact authoritative WorldPatch JSON schema + example for the VLM prompt."""
    schema_dict = patch_model.model_json_schema()
    schema_str = json.dumps(schema_dict, indent=2)
    example_str = json.dumps(
        {
            "patch_id": "mars_tile_02_iter01",
            "site_id": "mars_tile_02",
            "iteration": 1,
            "author": "local_vlm",
            "diagnosis": "Observed blue false-positive boulder crescents over linear troughs and overpredicted slip.",
            "actions": [
                {
                    "action_type": "delete_boulders_in_roi",
                    "x_min_m": -25.0,
                    "x_max_m": 10.0,
                    "y_min_m": -30.0,
                    "y_max_m": -5.0,
                    "min_height_m": 1.2,
                },
                {
                    "action_type": "adjust_soil_manifold",
                    "target_unit": "cohesive_regolith",
                    "stiffness_scale_lambda": 1.35,
                    "friction_delta_deg": 2.0,
                },
            ],
        },
        indent=2,
    )
    return (
        "Return ONLY one valid JSON object matching this exact Pydantic JSON Schema "
        "(use `action_type` as the discriminator inside each item of `actions`, NO extra keys):\n"
        f"```json\n{schema_str}\n```\n\n"
        "Minimal valid example:\n"
        f"```json\n{example_str}\n```"
    )


class VLMClient:
    """OpenAI-compatible multimodal Vision-Language client with strict WorldPatch validation."""

    def __init__(
        self,
        config: Optional[VLMConfig] = None,
        *,
        openai_client: Optional[Any] = None,
    ) -> None:
        self.config: VLMConfig = config or VLMConfig()
        self._client: Optional[Any] = openai_client
        self._resolved_model: Optional[str] = (
            None if self.config.model == "auto" else self.config.model
        )

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.timeout_s,
            )
        return self._client

    def resolve_model(self) -> str:
        """Resolve `model="auto"` via GET /v1/models on the configured OpenAI endpoint."""
        if self._resolved_model:
            return self._resolved_model
        client = self._get_client()
        models_resp = client.models.list()
        data = getattr(models_resp, "data", None) or []
        if not data:
            raise RuntimeError(f"No models reported by VLM endpoint {self.config.base_url}")
        self._resolved_model = str(data[0].id)
        return self._resolved_model

    def health_check(self) -> dict[str, Any]:
        """Query the VLM server `/v1/models` endpoint to confirm live connectivity."""
        t0 = time.perf_counter()
        model_id = self.resolve_model()
        return {
            "ok": True,
            "base_url": self.config.base_url,
            "model": model_id,
            "latency_s": round(time.perf_counter() - t0, 4),
        }

    def propose_world_patch(
        self,
        *,
        anonymous_site_id: str,
        iteration: int,
        oracle_metrics: dict[str, Any],
        world_summary: dict[str, Any],
        image_paths: list[str | Path],
        skill_prompt_guide: str,
        history_summary: Optional[list[dict[str, Any]]] = None,
        patch_model: Optional[type[BaseModel]] = None,
    ) -> VLMPatchResult:
        """Send multi-panel residual PNGs + structured metrics to the VLM and parse a valid WorldPatch."""
        target_model_cls = patch_model or get_world_patch_model()
        model_name = self.resolve_model()
        client = self._get_client()

        system_text = (
            f"{skill_prompt_guide}\n\n"
            f"{_build_schema_prompt_block(target_model_cls)}"
        )

        user_payload = {
            "site_id": anonymous_site_id,
            "iteration": iteration,
            "oracle_metrics": oracle_metrics,
            "current_world_summary": world_summary,
            "prior_iterations": history_summary or [],
            "instruction": (
                "Inspect every attached diagnostic image together with the quantitative metrics. "
                "Keep your internal reasoning concise (<500 words) so the final JSON is never truncated. "
                "Diagnose the top 1-3 physical/geologic failure modes and return ONE strict JSON "
                "WorldPatch object with surgical actions that improve the composite physical score."
            ),
        }
        user_text = json.dumps(user_payload, indent=2)
        if self.config.anonymize_prompts:
            user_text = anonymize_site_prompt_context(user_text, anonymous_site_id)

        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        attached_names: list[str] = []
        for img_path in image_paths:
            p = Path(img_path)
            if p.exists():
                data_uri = encode_image_b64(p, max_dim=self.config.max_image_dim)
                attached_names.append(p.name)
                user_content.append(
                    {"type": "text", "text": f"[Diagnostic Image: {p.name}]"}
                )
                user_content.append(
                    {"type": "image_url", "image_url": {"url": data_uri}}
                )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_content},
        ]

        t0 = time.perf_counter()
        total_prompt_tokens = 0
        total_completion_tokens = 0
        last_raw = ""
        last_reasoning = ""
        last_error = ""

        for attempt in range(1, self.config.max_retries + 1):
            try:
                create_kwargs: dict[str, Any] = {
                    "model": model_name,
                    "messages": messages,
                    "temperature": self.config.temperature,
                    "max_tokens": self.config.max_tokens,
                }
                if self.config.use_json_object_mode:
                    create_kwargs["response_format"] = {"type": "json_object"}
                # Keep enable_thinking=True for attempts 1-2 (only fall back on final attempt if needed)
                thinking_flag = self.config.enable_thinking and (attempt < self.config.max_retries or self.config.max_retries == 1)
                create_kwargs["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": thinking_flag}
                }
                resp = client.chat.completions.create(**create_kwargs)
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    total_prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                    total_completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

                choice = resp.choices[0]
                msg_content = getattr(choice.message, "content", "") or ""
                reasoning_extra = getattr(choice.message, "reasoning_content", "") or ""
                last_raw = str(msg_content)

                extracted_reasoning, parsed_obj = extract_reasoning_and_json(last_raw)
                last_reasoning = "\n".join(
                    part for part in (str(reasoning_extra).strip(), extracted_reasoning) if part
                )

                # Normalize common non-semantic wrapper fields if omitted by local VLMs
                if "patch_id" not in parsed_obj and "patch_id" in target_model_cls.model_fields:
                    parsed_obj["patch_id"] = f"{anonymous_site_id}_iter{iteration:02d}"
                if "iteration" not in parsed_obj and "iteration" in target_model_cls.model_fields:
                    parsed_obj["iteration"] = iteration
                if "site_id" not in parsed_obj and "site_id" in target_model_cls.model_fields:
                    parsed_obj["site_id"] = anonymous_site_id
                if "author" not in parsed_obj and "author" in target_model_cls.model_fields:
                    parsed_obj["author"] = "local_vlm"
                if isinstance(parsed_obj.get("actions"), list):
                    for item in parsed_obj["actions"]:
                        if isinstance(item, dict) and "action_type" not in item and "action" in item:
                            item["action_type"] = item.pop("action")

                validated = target_model_cls.model_validate(parsed_obj)
                return VLMPatchResult(
                    valid=True,
                    patch_dict=validated.model_dump(mode="json"),
                    reasoning_trace=last_reasoning,
                    raw_text=last_raw,
                    model_used=model_name,
                    retries_used=attempt - 1,
                    latency_s=round(time.perf_counter() - t0, 3),
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    error=None,
                )
            except (ValueError, ValidationError, KeyError, IndexError) as exc:
                last_error = f"Attempt {attempt} parse/validation error: {exc}"
                if attempt < self.config.max_retries:
                    messages.append({"role": "assistant", "content": last_raw or "{}"})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your previous output failed strict schema validation:\n{exc}\n\n"
                                "Fix the JSON so it strictly satisfies the WorldPatch schema and "
                                "JPL physical parameter bounds. Output ONLY valid JSON."
                            ),
                        }
                    )
            except Exception as exc:
                last_error = f"Attempt {attempt} transport/API error: {type(exc).__name__}: {exc}"
                if attempt < self.config.max_retries:
                    time.sleep(min(2.0 * attempt, 5.0))

        return VLMPatchResult(
            valid=False,
            patch_dict=None,
            reasoning_trace=last_reasoning,
            raw_text=last_raw,
            model_used=model_name,
            retries_used=self.config.max_retries,
            latency_s=round(time.perf_counter() - t0, 3),
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            error=last_error,
        )
