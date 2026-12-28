"""Build the results table from results/*.json (SPEC section 8).

    uv run python -m analysis.make_tables

Writes results/results_table.md and replaces the block between
<!-- results:start --> and <!-- results:end --> in README.md. Every number in the
table comes from a committed results file, except the no steering landing rate, which is
flown on the same seeds while the table is built.
"""

from __future__ import annotations

import json
from pathlib import Path

from baselines.no_steering import no_steering_lands

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"
ORDER = {"random": 0, "pd": 1, "pd_tilt": 2, "api": 3, "local": 4}


def _label(d: dict) -> str:
    if d.get("policy") == "pd":
        return "scripted controller (gimbal)"
    if d.get("policy") == "pd_tilt":
        return "scripted controller (tilt)"
    if d.get("policy") == "random":
        return "random"
    t = d.get("temperature")
    name = d.get("model", d["run_name"])
    # runs from before the tilt autopilot existed set the gimbal directly
    mode = d.get("action_mode", "gimbal")
    if d.get("prompt_version", "v0") != "v0":
        mode += f", prompt {d['prompt_version']}"
    return f"{name} ({mode}, T={t:g})" if t is not None else f"{name} ({mode})"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _ci(mean: float, ci: list[float], pct: bool = False) -> str:
    f = _pct if pct else (lambda v: f"{v:.3f}")
    return f"{f(mean)} ({f(ci[0])} to {f(ci[1])})"


def _num(v, fmt: str) -> str:
    return "n/a" if v is None else format(v, fmt)


def load_results() -> list[dict]:
    out = []
    for p in sorted((ROOT / "results").glob("*.json")):
        if p.name.startswith("."):
            continue  # macOS writes ._ files on exFAT drives
        if p.name.startswith("rl_baseline_"):
            continue  # 50 flight subsets of the m1 runs, reported in RESULTS.md
        d = json.loads(p.read_text())
        if "tiers" in d and d.get("seed_set", "eval") == "eval":
            out.append(d)
    return out


TIER_ORDER = ["short", "easy", "medium", "hard"]
OUTCOME_WORDS = {
    "success": "landed",
    "crash": "crashed",
    "oob": "lost control",
    "timeout": "ran out of time",
}


def _rows(results: list[dict], tier: str) -> list[dict]:
    rows = [d for d in results if tier in d["tiers"]]
    # local models sort by run name, which puts base, warm start and GRPO in training order
    rows.sort(
        key=lambda d: (
            ORDER.get(d.get("policy", ""), 3),
            d["run_name"] if d.get("policy") == "local" else _label(d),
        )
    )
    return rows


def _no_steering(d: dict, tier: str) -> str:
    first, last = d["seeds"]
    landed = [no_steering_lands(tier, seed) for seed in range(first, last + 1)]
    return _pct(sum(landed) / len(landed))


def _outcomes(s: dict) -> str:
    n = s["n_episodes"]
    parts = sorted(s["outcomes"].items(), key=lambda kv: -kv[1])
    return ", ".join(f"{OUTCOME_WORDS.get(k, k)} {v}/{n}" for k, v in parts)


def build_simple_table(results: list[dict]) -> str:
    """The README version: what a newcomer needs, nothing more."""
    lines = []
    for tier in TIER_ORDER:
        rows = _rows(results, tier)
        if not rows:
            continue
        lines += [
            f"**{tier}**",
            "",
            "| pilot | flights | landed % (95% CI) | no steering, same flights % | what happened "
            "| predictions within tolerance "
            '| same, for the "nothing changes" guess |',
            "|---|---|---|---|---|---|---|",
        ]
        for d in rows:
            s = d["tiers"][tier]
            hit, naive = s.get("prediction_hit_rate"), s.get("naive_hit_rate")
            lines.append(
                "| "
                + " | ".join(
                    [
                        _label(d),
                        str(s["n_episodes"]),
                        _ci(s["success_rate"], s["success_rate_ci95"], pct=True),
                        _no_steering(d, tier),
                        _outcomes(s),
                        "n/a" if hit is None else f"{_pct(hit)}%",
                        "n/a" if naive is None else f"{_pct(naive)}%",
                    ]
                )
                + " |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_table(results: list[dict]) -> str:
    """The full version, every reward component and error metric."""
    lines = []
    for tier in TIER_ORDER:
        rows = _rows(results, tier)
        if not rows:
            continue
        lines += [
            f"**{tier}**",
            "",
            "| policy | episodes | success % (95% CI) | no steering success % | reward (95% CI) "
            "| landing | fuel "
            "| prediction | calibration | mean abs alt err (m) | mean abs vz err (m/s) "
            "| hit % | naive hit % | ECE | format errors % |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for d in rows:
            s = d["tiers"][tier]
            rc = s["reward_components"]
            hit, naive = s.get("prediction_hit_rate"), s.get("naive_hit_rate")
            lines.append(
                "| "
                + " | ".join(
                    [
                        _label(d),
                        str(s["n_episodes"]),
                        _ci(s["success_rate"], s["success_rate_ci95"], pct=True),
                        _no_steering(d, tier),
                        _ci(s["reward"]["mean"], s["reward"]["ci95"]),
                        f"{rc['landing']['mean']:.3f}",
                        f"{rc['fuel']['mean']:.3f}",
                        f"{rc['prediction']['mean']:.3f}",
                        f"{rc['calibration']['mean']:.3f}",
                        _num(s.get("mean_abs_alt_err_m"), ".1f"),
                        _num(s.get("mean_abs_vz_err_mps"), ".2f"),
                        "n/a" if hit is None else _pct(hit),
                        "n/a" if naive is None else _pct(naive),
                        _num(s.get("ece_10_bins"), ".3f"),
                        _pct(s.get("format_error_rate", 0.0)),
                    ]
                )
                + " |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    results = load_results()
    (ROOT / "results" / "results_table.md").write_text(build_table(results))
    table = build_simple_table(results)
    readme = ROOT / "README.md"
    text = readme.read_text()
    if START in text and END in text:
        before, rest = text.split(START, 1)
        _, after = rest.split(END, 1)
        readme.write_text(f"{before}{START}\n{table}{END}{after}")
        print("updated README.md and results/results_table.md")
    else:
        print("wrote results/results_table.md (no markers in README.md)")


if __name__ == "__main__":
    main()
