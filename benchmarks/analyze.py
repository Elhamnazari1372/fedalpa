"""Summarise runs: accuracy at equal rounds and at matched communication budgets.

    python -m benchmarks.analyze --runs "benchmarks/results/c10_*" --reference c10_fedavg

Communication is measured in FedAvg rounds: parameters uploaded per client divided
by the model size. Budget fractions are relative to the reference run's total
communication. For each budget, a run's accuracy is the best test accuracy it
reached while its cumulative communication was within that budget.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


def load(run_dir: Path) -> list[dict]:
    f = run_dir / "metrics.jsonl"
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []


def acc_within_budget(recs: list[dict], budget: float) -> float | None:
    ok = [r["acc"] for r in recs if r["comm_fedavg_rounds"] <= budget + 1e-9]
    return max(ok) if ok else None


def fmt(x, pct=True):
    return "-" if x is None else (f"{100 * x:.2f}" if pct else f"{x:.1f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="benchmarks/results/*", help="glob of run directories")
    ap.add_argument("--reference", default=None, help="run name whose total communication is 100%% budget")
    ap.add_argument("--budgets", default="0.25,0.5,1.0")
    ap.add_argument("--plot", default=None, help="write accuracy-vs-rounds and -vs-comm plots to this PNG")
    args = ap.parse_args(argv)

    runs = {Path(d).name: load(Path(d)) for d in sorted(glob.glob(args.runs)) if Path(d).is_dir()}
    runs = {k: v for k, v in runs.items() if v}
    if not runs:
        raise SystemExit("no runs with metrics found")
    budgets = [float(b) for b in args.budgets.split(",")]
    ref_total = runs[args.reference][-1]["comm_fedavg_rounds"] if args.reference in runs else None

    head = "| run | rounds | final acc | best acc | comm (FedAvg rounds) |"
    sep = "|---|---:|---:|---:|---:|"
    if ref_total:
        head += "".join(f" acc @ {int(100 * b)}% budget |" for b in budgets)
        sep += "---:|" * len(budgets)
    print(head)
    print(sep)
    for name, recs in runs.items():
        last = recs[-1]
        row = (f"| {name} | {last['round']} | {fmt(last['acc'])} | {fmt(last['best_acc'])} "
               f"| {fmt(last['comm_fedavg_rounds'], False)} |")
        if ref_total:
            row += "".join(f" {fmt(acc_within_budget(recs, b * ref_total))} |" for b in budgets)
        print(row)

    if args.plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for name, recs in runs.items():
            ax[0].plot([r["round"] for r in recs], [100 * r["acc"] for r in recs], label=name)
            ax[1].plot([r["comm_fedavg_rounds"] for r in recs], [100 * r["acc"] for r in recs], label=name)
        ax[0].set(xlabel="communication rounds", ylabel="test accuracy (%)", title="equal rounds")
        ax[1].set(xlabel="cumulative upload (FedAvg rounds)", ylabel="test accuracy (%)",
                  title="equal communication", xscale="log")
        for a in ax:
            a.grid(alpha=0.3)
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=120)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
