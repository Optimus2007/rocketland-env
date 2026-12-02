"""Build the results table from results/*.json (SPEC section 8).

    uv run python -m analysis.make_tables

Writes results/results_table.md and replaces the block between
<!-- results:start --> and <!-- results:end --> in README.md. Every number in the
table comes from a committed results file.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"
ORDER = {"random": 0, "pd": 1, "pd_tilt": 2}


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
        d = json.loads(p.read_text())
        if "tiers" in d and d.get("seed_set", "eval") == "eval":
            out.append(d)
    return out


def build_table(results: list[dict]) -> str:
    lines = []
    tiers = ["easy", "medium", "hard"]
    for tier in tiers:
        rows = [d for d in results if tier in d["tiers"]]
        if not rows:
            continue
        rows.sort(key=lambda d: (ORDER.get(d.get("policy", ""), 2), _label(d)))
        lines += [
            f"**{tier}**",
            "",
            "| policy | episodes | success % (95% CI) | reward (95% CI) | landing | fuel "
            "| prediction | calibration | mean abs alt err (m) | mean abs vz err (m/s) | ECE "
            "| format errors % |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for d in rows:
            s = d["tiers"][tier]
            rc = s["reward_components"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        _label(d),
                        str(s["n_episodes"]),
                        _ci(s["success_rate"], s["success_rate_ci95"], pct=True),
                        _ci(s["reward"]["mean"], s["reward"]["ci95"]),
                        f"{rc['landing']['mean']:.3f}",
                        f"{rc['fuel']['mean']:.3f}",
                        f"{rc['prediction']['mean']:.3f}",
                        f"{rc['calibration']['mean']:.3f}",
                        _num(s.get("mean_abs_alt_err_m"), ".1f"),
                        _num(s.get("mean_abs_vz_err_mps"), ".2f"),
                        _num(s.get("ece_10_bins"), ".3f"),
                        _pct(s.get("format_error_rate", 0.0)),
                    ]
                )
                + " |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    table = build_table(load_results())
    (ROOT / "results" / "results_table.md").write_text(table)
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
