"""Lab Runner: Executes gauntlet evaluations, appends to lab/ledger.jsonl, and regenerates lab/pareto.md."""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.run_eval import evaluate_architecture  # noqa: E402

LEDGER_PATH = ROOT / "lab" / "ledger.jsonl"
PARETO_PATH = ROOT / "lab" / "pareto.md"
ARCHIVE_PROBES_REL = Path("paper") / "archive_probes"


def resolve_ledger_path(rel_path: str | Path, root: Path = ROOT) -> Path:
    """Resolve a historical ledger path without mutating ledger.jsonl.

    Historical probe entries retain their original `paper/<name>` paths; when
    a file was relocated into `paper/archive_probes/`, resolve to the archived
    location if present.
    """
    rel = Path(rel_path)
    if rel.is_absolute() or (root / rel).exists():
        return rel
    if len(rel.parts) >= 2 and rel.parts[0] == "paper" and rel.parts[1] != "archive_probes":
        archived = ARCHIVE_PROBES_REL.joinpath(*rel.parts[1:])
        if (root / archived).exists():
            return archived
    return rel


def _git_short_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True)
        return out.strip()
    except Exception:
        return "nogit"


def regenerate_pareto_md(
    ledger_path: Path = LEDGER_PATH,
    pareto_path: Path = PARETO_PATH,
    root: Path = ROOT,
) -> None:
    if not ledger_path.exists():
        return
    rows = []
    with ledger_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    # Rung 2 uses different tasks and metrics. Keep those runs out of Rung 0 ranks.
    other = [r for r in rows if r.get("rung") == 2]
    ranked = [r for r in rows if r.get("rung") != 2]
    # Keep latest run per (tag, sealed) and sort by overall_score descending
    rows_sorted = sorted(ranked, key=lambda r: (r.get("sealed", False), -r.get("overall_score", 0.0)))

    lines = [
        "# NewArchitectureOfAI — Pareto Leaderboard",
        "",
        f"_Auto-generated from `lab/ledger.jsonl` ({len(rows)} logged runs)._",
        "",
        "| Rank | Tag | Model | Paradigm | Split | Overall | Coding | CompUse | Memory | Efficiency | Params | Lat(1024)/Lat(64) | State Growth |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, r in enumerate(rows_sorted, 1):
        p = r["pillars"]
        eff = r["efficiency_details"]
        split = "SEALED" if r.get("sealed") else "dev"
        lines.append(
            f"| {idx} | `{r['tag']}` | {r['model_name']} | {r['paradigm']} | {split} "
            f"| **{r['overall_score']:.4f}** | {p['coding']:.4f} | {p['computer_use']:.4f} "
            f"| {p['memory']:.4f} | {p['efficiency']:.4f} "
            f"| {int(eff['params']):,} | {eff['latency_scaling_ratio']:.2f}x | {eff['state_growth_ratio']:.2f}x |"
        )

    lines.extend([
        "",
        "## Detailed Sub-Metrics",
        "",
        "| Tag | Exec(In) | Exec(OOD) | BugPatch | OS(In) | OS(OOD) | Rec(64→1024) | CL-HMean | TTA(Ep5) | SampleEff(20%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rows_sorted:
        c = r["coding_details"]
        cu = r["computer_use_details"]
        m = r["memory_details"]
        eff = r["efficiency_details"]
        lines.append(
            f"| `{r['tag']}` | {c['exec_state_indist']:.3f} | {c['exec_state_ood_len']:.3f} | {c['bug_patch_exec_pass']:.3f} "
            f"| {cu['os_solve_indist']:.3f} | {cu['os_solve_ood']:.3f} "
            f"| {m['recall_L64']:.2f}→{m['recall_Llong']:.2f} | {m['continual_hmean']:.3f} | {m['tta_ep5_acc']:.3f} "
            f"| {eff['sample_efficiency_20pct']:.3f} |"
        )

    if other:
        lines.extend(["", "## Rung 2 checkpoint studies", "",
                      "These evaluations use separate language-model metrics and have no Rung 0 rank.", "",
                      "| Tag | Device | Evaluation | Results |", "|---|---|---|---|"])
        for r in other:
            artifact = resolve_ledger_path(r["artifact"], root=root).as_posix()
            lines.append(f"| `{r['tag']}` | {r['device']} | {r['description']} | "
                         f"[Results](../{artifact}) |")
    pareto_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an architecture against the immutable 4-pillar gauntlet")
    parser.add_argument("--module", required=True, help="Python module path (e.g. baselines.transformer_llm)")
    parser.add_argument("--tag", required=True, help="Short experiment tag (e.g. baseline_transformer_v1)")
    parser.add_argument("--notes", default="", help="Hypothesis / change note")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=float, default=14.0, help="Seconds per training pillar")
    parser.add_argument("--sealed", action="store_true", help="Evaluate on sealed holdout split")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    print(f"[lab] Running '{args.tag}' ({args.module}) | budget={args.budget}s/pillar | sealed={args.sealed}")
    report = evaluate_architecture(
        module_path=args.module,
        seed=args.seed,
        train_budget_s=args.budget,
        sealed=args.sealed,
        device_str=args.device,
    )
    report["tag"] = args.tag
    report["notes"] = args.notes
    report["git_hash"] = _git_short_hash()
    report["timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER_PATH.open("a") as f:
        f.write(json.dumps(report) + "\n")

    regenerate_pareto_md()

    p = report["pillars"]
    eff = report["efficiency_details"]
    print(
        f"[lab] DONE '{args.tag}' in {report['total_wall_s']:.1f}s | "
        f"OVERALL={report['overall_score']:.4f} | "
        f"Coding={p['coding']:.4f} | CompUse={p['computer_use']:.4f} | "
        f"Memory={p['memory']:.4f} | Eff={p['efficiency']:.4f} | "
        f"Params={int(eff['params']):,} | LatScale={eff['latency_scaling_ratio']:.2f}x | "
        f"StateGrowth={eff['state_growth_ratio']:.2f}x"
    )


if __name__ == "__main__":
    main()
