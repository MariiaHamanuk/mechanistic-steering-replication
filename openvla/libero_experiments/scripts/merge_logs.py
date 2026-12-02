"""Merge OpenVLA / LIBERO run logs from several machines and pair every steering run with the baseline.

When runs are split across servers, only the server that ran the baseline can pair its steering runs with it
(the logger looks for a baseline in its own logs folder). This script copies all run folders into one logs
root, recomputes the paired comparison (same task + init state, McNemar test, per-pair metric differences) for
every intervention run, rebuilds experiments_table.{tsv,csv}, and writes comparison.csv: one line per run.

  python libero_experiments/scripts/merge_logs.py --out merged_logs  extracted_A1/libero_experiments/logs \
      extracted_A2/libero_experiments/logs  extracted_A3/libero_experiments/logs

Baseline used: the completed no-intervention run with the most episodes (latest if tied), same checkpoint and
suite. Pass --baseline <run_id> to choose one explicitly.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from libero_experiments.experiment_log import _read_jsonl, paired_vs_baseline, rebuild_combined_table  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+", help="logs folders (each holds run folders with summary.json)")
    p.add_argument("--out", required=True, help="merged logs folder (created)")
    p.add_argument("--baseline", default="", help="run_id of the baseline to pair with (default: auto)")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for root in map(Path, args.logs):
        for s in root.glob("*/summary.json"):
            dst = out / s.parent.name
            if dst.exists():
                print(f"skip {s.parent.name}: already in {out}")
                continue
            shutil.copytree(s.parent, dst)
            print(f"copied {s.parent} -> {dst}")

    runs = []
    for s in sorted(out.glob("*/summary.json")):
        runs.append((s, json.loads(s.read_text(encoding="utf-8"))))
    if not runs:
        raise SystemExit("no runs found")

    bases = [r for _, r in runs if r.get("intervention_enabled") is False and r.get("status") == "completed"]
    if args.baseline:
        bases = [r for r in bases if r["run_id"] == args.baseline]
    if not bases:
        raise SystemExit("no completed baseline run found")
    base = max(bases, key=lambda r: (r["metrics"]["episodes"], r.get("start", "")))
    base_eps = _read_jsonl(out / base["run_id"] / "episodes.jsonl")
    print(f"\nbaseline: {base['run_id']} ({base['metrics']['episodes']} episodes, "
          f"SR {base['metrics']['success_rate']:.0%})")

    rows = []
    for path, r in runs:
        m = r["metrics"]
        mt = re.match(r"INTERVENTION-(.+)-coef([-\d.]+)-", r["run_id"])
        dict_name, coef = (mt.group(1), float(mt.group(2))) if mt else ("baseline" if r is base else "-", None)
        row = {"run_id": r["run_id"], "dict": dict_name, "coef": coef, "episodes": m["episodes"],
               "success_rate": m["success_rate"], "ci95_lo": m["ci95"][0], "ci95_hi": m["ci95"][1],
               "intent_rate": m.get("intent_rate"), "frac_dz_pos": m.get("frac_dz_pos"), "mean_dz": m.get("mean_dz")}
        if r.get("intervention_enabled") and r.get("checkpoint") == base.get("checkpoint") \
                and r.get("suite") == base.get("suite"):
            pv = paired_vs_baseline(_read_jsonl(path.parent / "episodes.jsonl"), base_eps)
            m["paired_vs_baseline"] = pv
            r["baseline_run"] = {"run_id": base["run_id"], "success_rate": base["metrics"]["success_rate"],
                                 "latency_ms": base["metrics"]["latency_ms"], "start": base.get("start")}
            path.write_text(json.dumps(r, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            row.update({"pairs": pv.get("n_pairs"), "only_baseline_success": pv.get("only_baseline_success"),
                        "only_steered_success": pv.get("only_run_success"), "mcnemar_p": pv.get("mcnemar_p")})
            for k in ["frac_dz_pos", "mean_dz", "intent_rate"]:
                d = pv.get("metrics", {}).get(k)
                if d:
                    row[f"d_{k}"], row[f"d_{k}_ci_lo"], row[f"d_{k}_ci_hi"] = d["mean_diff"], *d["ci95"]
        rows.append(row)

    rebuild_combined_table(out)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    rows.sort(key=lambda x: (x["dict"] != "baseline", x["dict"], x["coef"] or 0))
    with open(out / "comparison.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'dict':<18}{'coef':>6}{'n':>4}{'SR':>6}{'only base':>10}{'only steer':>11}{'McN p':>7}"
          f"{'d frac dz>0':>13}")
    for x in rows:
        sr = f"{x['success_rate']:.0%}" if x["success_rate"] is not None else "-"
        dz = f"{100 * x['d_frac_dz_pos']:+.1f}pp" if x.get("d_frac_dz_pos") is not None else ""
        p_ = f"{x['mcnemar_p']:.2f}" if x.get("mcnemar_p") is not None else ""
        print(f"{x['dict']:<18}{(x['coef'] if x['coef'] is not None else ''):>6}{x['episodes']:>4}{sr:>6}"
              f"{x.get('only_baseline_success', ''):>10}{x.get('only_steered_success', ''):>11}{p_:>7}{dz:>13}")
    print(f"\n-> {out / 'comparison.csv'}, {out / 'experiments_table.tsv'}")


if __name__ == "__main__":
    main()
