"""Matched random-neuron controls for an OpenVLA intervention cluster.

For a source cluster (e.g. up_10) this adds `random_<source>_s<seed>` dictionaries to the interventions YAML.
Each one has exactly as many neurons per layer as the source cluster: the same layers and the same count per
layer, chosen at random. Neurons from any non-random cluster in the file are excluded. Running them with the
same coef as the source cluster tells "this cluster steers the robot" apart from "setting that many FFN
activations in those layers to coef changes the behaviour anyway".

Neuron ids are flat: id = layer * intermediate_size + neuron (OpenVLA / Llama-2-7B: 11008 per layer),
the same convention as libero_experiments.hooks.apply_gate_proj_hooks.

  python libero_experiments/scripts/make_random_dicts.py --source up_10 --seeds 0,1,2
  # then:  run_eval.py ... --override intervention.dict_name=random_up_10_s0

Re-running with the same seed gives the same neurons; existing dictionaries are kept unless --overwrite.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

DEFAULT_FILE = Path(__file__).resolve().parents[1] / "configs" / "interventions" / "dictionaries.yaml"


def remove_block(text: str, name: str) -> str:
    """Drop a top-level `name:` block (its line and the indented lines under it) from the YAML text."""
    out, skipping = [], False
    for line in text.splitlines(keepends=True):
        if re.match(rf"^{re.escape(name)}:\s*(\{{\}})?\s*$", line):
            skipping = True
            continue
        if skipping and line.strip() and not line[0].isspace():
            skipping = False
        if not skipping:
            out.append(line)
    return "".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="up_10", help="cluster to match (name in the YAML)")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--file", default=str(DEFAULT_FILE))
    p.add_argument("--intermediate_size", type=int, default=11008)
    p.add_argument("--overwrite", action="store_true", help="regenerate dictionaries that already exist")
    args = p.parse_args()

    path = Path(args.file)
    text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    if args.source not in data:
        raise SystemExit(f"Unknown cluster '{args.source}'. Available: {', '.join(sorted(data))}")

    size = args.intermediate_size
    source = sorted(int(k) for k in (data[args.source] or {}))
    per_layer = Counter(i // size for i in source)
    # Never pick a neuron that belongs to a real (non-random) cluster.
    taken = {int(k) for name, d in data.items() if not name.startswith("random_") for k in (d or {})}

    added = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        name = f"random_{args.source}_s{seed}"
        if name in data and not args.overwrite:
            print(f"{name}: already in {path.name}, kept (use --overwrite to regenerate)")
            continue
        text = remove_block(text, name)
        rng = np.random.default_rng(seed)
        picked = []
        for layer, n in sorted(per_layer.items()):
            pool = np.array([j for j in range(size) if layer * size + j not in taken])
            picked += [layer * size + int(j) for j in sorted(rng.choice(pool, size=n, replace=False))]
        lines = [f"\n{name}:  # random control for {args.source}: same layers and count per layer, seed {seed}\n"]
        lines += [f"  {i}: []  # layer {i // size}, neuron {i % size}\n" for i in picked]
        if not text.endswith("\n"):
            text += "\n"
        text += "".join(lines)
        added.append(name)
        print(f"{name}: {len(picked)} neurons, per layer {dict(sorted(Counter(i // size for i in picked).items()))}")

    if added:
        path.write_text(text, encoding="utf-8")
        check = yaml.safe_load(path.read_text(encoding="utf-8"))
        for name in added:
            assert len(check[name]) == len(source), f"{name}: wrong neuron count after writing"
        print(f"Source {args.source}: per layer {dict(sorted(per_layer.items()))}. Wrote {', '.join(added)} -> {path}")


if __name__ == "__main__":
    main()
