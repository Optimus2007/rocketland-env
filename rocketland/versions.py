"""Which prompt and score a result was made with, and a fingerprint of the whole setup.

Every eval script writes ``config_record`` into its results file. Two results are only
comparable if their fingerprints match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict

from rocketland.config import PROMPT_VERSIONS, SCORE_VERSIONS, TIERS, SimConfig


def config_fingerprint(
    prompt_version: str = "v1", score_version: str = "v1", sim_cfg: SimConfig | None = None
) -> str:
    """12 hex digits over the sim config, every tier config, and the two versions."""
    blob = {
        "sim": asdict(sim_cfg or SimConfig()),
        "tiers": {name: asdict(t) for name, t in TIERS.items()},
        "prompt_version": prompt_version,
        "score_version": score_version,
    }
    text = json.dumps(blob, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def config_record(
    prompt_version: str = "v1", score_version: str = "v1", sim_cfg: SimConfig | None = None
) -> dict[str, str]:
    return {
        "prompt_version": prompt_version,
        "score_version": score_version,
        "config_fingerprint": config_fingerprint(prompt_version, score_version, sim_cfg),
    }


def add_version_args(ap: argparse.ArgumentParser) -> None:
    """--prompt-version and --score-version. Pass v0 to both to redo a result from before v1.0."""
    ap.add_argument("--prompt-version", choices=PROMPT_VERSIONS, default="v1")
    ap.add_argument(
        "--score-version",
        choices=SCORE_VERSIONS,
        default="v1",
        help="v1: benchmark score plus the training reward. v0: training reward only, as before",
    )
