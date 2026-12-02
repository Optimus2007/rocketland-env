"""Strict JSON action parser (SPEC 5.3).

The reply must end with one JSON object like

    {"predict": {"alt_m": 280.0, "vz_mps": -30.0, "confidence": 0.7},
     "throttle": 0.8, "gimbal_deg": -2.0}

Surrounding text and code fences are fine. If there are several JSON objects the last one
counts. If anything is missing, broken or not a number, the whole reply is invalid: the
engine is off for that turn and the prediction counts as a miss. Out of range numbers are
clamped and the clamp is recorded.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from rocketland.config import SimConfig

_DECODER = json.JSONDecoder()


@dataclass(frozen=True)
class ParsedAction:
    format_ok: bool
    throttle: float
    gimbal_deg: float
    alt_m: float | None
    vz_mps: float | None
    confidence: float | None
    clamped: tuple[str, ...] = ()  # names of fields that were clamped
    error: str | None = None


def _invalid(reason: str) -> ParsedAction:
    return ParsedAction(
        format_ok=False,
        throttle=0.0,
        gimbal_deg=0.0,
        alt_m=None,
        vz_mps=None,
        confidence=None,
        error=reason,
    )


def find_last_json_object(text: str) -> tuple[dict | None, str | None]:
    """Return the last top level JSON object in ``text``, or an error reason.

    We scan left to right, decoding a whole object wherever one starts, so braces nested
    inside an object never count as separate objects. If a ``{`` after the last good
    object fails to decode, the reply ends in broken JSON and is rejected, rather than
    silently falling back to an earlier object (which is often an example in the
    reasoning).
    """
    last: dict | None = None
    broken_after_last = False
    i = 0
    n = len(text)
    while True:
        i = text.find("{", i)
        if i < 0 or i >= n:
            break
        try:
            obj, end = _DECODER.raw_decode(text, i)
        except json.JSONDecodeError:
            broken_after_last = True
            i += 1
            continue
        if isinstance(obj, dict):
            last = obj
            broken_after_last = False
        i = end
    if last is None:
        return None, "no JSON object found"
    if broken_after_last:
        return None, "the last JSON object is broken"
    return last, None


def _number(obj: dict, key: str) -> float | None:
    v = obj.get(key)
    if isinstance(v, bool) or not isinstance(v, int | float):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def parse_action(text: str | None, cfg: SimConfig | None = None) -> ParsedAction:
    cfg = cfg or SimConfig()
    if not text:
        return _invalid("empty reply")
    obj, err = find_last_json_object(text)
    if obj is None:
        return _invalid(err or "no JSON")

    pred = obj.get("predict")
    if not isinstance(pred, dict):
        return _invalid("missing 'predict' object")
    throttle = _number(obj, "throttle")
    gimbal = _number(obj, "gimbal_deg")
    alt = _number(pred, "alt_m")
    vz = _number(pred, "vz_mps")
    conf = _number(pred, "confidence")
    missing = [
        name
        for name, v in (
            ("throttle", throttle),
            ("gimbal_deg", gimbal),
            ("predict.alt_m", alt),
            ("predict.vz_mps", vz),
            ("predict.confidence", conf),
        )
        if v is None
    ]
    if missing:
        return _invalid("missing or non numeric: " + ", ".join(missing))
    assert throttle is not None and gimbal is not None and conf is not None

    clamped: list[str] = []

    def clamp(name: str, v: float, lo: float, hi: float) -> float:
        c = min(max(v, lo), hi)
        if c != v:
            clamped.append(name)
        return c

    throttle = clamp("throttle", throttle, 0.0, 1.0)
    gimbal = clamp("gimbal_deg", gimbal, -cfg.max_gimbal_deg, cfg.max_gimbal_deg)
    conf = clamp("confidence", conf, 0.0, 1.0)
    return ParsedAction(
        format_ok=True,
        throttle=throttle,
        gimbal_deg=gimbal,
        alt_m=alt,
        vz_mps=vz,
        confidence=conf,
        clamped=tuple(clamped),
    )
