"""Pictures of what steering does to the policy's PLAN, frame by frame (reads frames*.npz from sweep.py).

  frames_examples{sfx}{tag}.png   per example frame: camera image (with the task) | planned hand path,
                                  side view (x-z) and top view (x-y) | planned gripper command over the chunk;
                                  base vs controller "dz high" vs "dz low" (+ the strongest +-alpha sweep
                                  settings at the controller layer when the sweep ran)
  frames_ctrl_hist{sfx}{tag}.png  distribution of the planned chunk-mean dz: base vs controller targets,
                                  with the target intervals

The hand path is the cumulative sum of the planned delta-position actions times --scale (LIBERO uses
robosuite's OSC_POSE controller: an action of 1.0 asks for ~0.05 m per step). It is a PLANNED path from
the current hand position, not an executed one: this is offline, the robot is not moved.

  python feature_control/scripts/plot_frames.py --run feature_control/logs/smolvla_libero --pooling no_state
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--pooling", default="all")
    p.add_argument("--tag", default="")
    p.add_argument("--n", type=int, default=6, help="example frames in the figure")
    p.add_argument("--scale", type=float, default=0.05, help="metres per unit delta-position action (approx.)")
    p.add_argument("--rot180", action="store_true", help="rotate camera images by 180 degrees for display")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(args.run)
    sfx = "" if args.pooling == "all" else f"_{args.pooling}"
    z = np.load(run / f"frames{sfx}{args.tag}.npz", allow_pickle=False)
    conds = list(z["conditions"])
    ctrl = json.loads(str(z["ctrl_json"]))
    l = ctrl["layer"]

    show = [("base", "base", "black", "-")]
    show += [(c, f"ctrl dz high (L{l})", "tab:red", "-") for c in conds if c == f"ctrl|dz|{l}|dz_high"]
    show += [(c, f"ctrl dz low (L{l})", "tab:blue", "-") for c in conds if c == f"ctrl|dz|{l}|dz_low"]
    sw = [c for c in conds if c.startswith(f"sweep|dz|{l}|")]
    if sw:
        al = sorted(sw, key=lambda c: float(c.split("|")[3]))
        show += [(al[-1], f"sweep dz α={float(al[-1].split('|')[3]):+g} (L{l})", "tab:orange", "--"),
                 (al[0], f"sweep dz α={float(al[0].split('|')[3]):+g} (L{l})", "tab:cyan", "--")]

    imgs, tasks, state = z["images"], z["tasks"], z["state"]
    n = min(args.n, len(imgs))
    fig, axes = plt.subplots(n, 4, figsize=(17, 3.6 * n), squeeze=False)
    for i in range(n):
        im = imgs[i][::-1, ::-1] if args.rot180 else imgs[i]
        a0, a1, a2, a3 = axes[i]
        a0.imshow(im)
        a0.axis("off")
        a0.set_title("\n".join(textwrap.wrap(str(tasks[i]), 40)), fontsize=8)
        for c, lab, col, ls in show:
            ch = z[f"chunk:{c}"][i]
            path = np.vstack([np.zeros(3), np.cumsum(ch[:, :3], 0) * args.scale])
            a1.plot(path[:, 0], path[:, 2], color=col, ls=ls, label=lab)
            a2.plot(path[:, 0], path[:, 1], color=col, ls=ls)
            a3.plot(ch[:, 6], color=col, ls=ls)
        for a in (a1, a2):
            a.plot(0, 0, "ko", ms=4)
            a.axhline(0, color="gray", lw=0.4)
            a.axvline(0, color="gray", lw=0.4)
        x, y, zz, g = state[i, 0], state[i, 1], state[i, 2], state[i, 6]
        a1.set_title(f"planned hand path, side view (m, approx.)\nhand now at x={x:+.3f} y={y:+.3f} z={zz:+.3f}, "
                     f"gripper {'open' if g > 0.5 else 'closed'}", fontsize=8)
        a1.set_xlabel("Δx")
        a1.set_ylabel("Δz (up)")
        a2.set_title("planned hand path, top view", fontsize=8)
        a2.set_xlabel("Δx")
        a2.set_ylabel("Δy")
        a3.set_title("planned gripper command (-1 open, +1 close)", fontsize=8)
        a3.set_xlabel("step in chunk")
        a3.set_ylim(-1.2, 1.2)
        if i == 0:
            a1.legend(fontsize=7)
    fig.suptitle(f"What steering does to the plan (offline, pooling '{args.pooling}', episode/frame "
                 f"{', '.join(f'{e}/{f}' for e, f in zip(z['episode_index'][:n], z['frame_index'][:n]))})", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / (n + 0.5)))
    out1 = run / f"frames_examples{sfx}{args.tag}.png"
    fig.savefig(out1, dpi=110)

    fig, ax = plt.subplots(figsize=(7, 4))
    for c, lab, col, _ in show[:3]:
        ax.hist(z[f"chunk:{c}"].mean(1)[:, 2], bins=30, alpha=0.45, color=col, label=lab)
    for name, col in [("dz_high", "tab:red"), ("dz_low", "tab:blue")]:
        if name in ctrl:
            for v in ctrl[name]["interval"]:
                if v is not None:
                    ax.axvline(v, color=col, ls=":", lw=1.5)
    ax.set_xlabel("planned chunk-mean dz (action units)")
    ax.set_ylabel("frames")
    ax.set_title(f"Controller check: does the planned dz move into the target interval? (L{l}, {args.pooling})",
                 fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    out2 = run / f"frames_ctrl_hist{sfx}{args.tag}.png"
    fig.savefig(out2, dpi=120)
    print(f"[plot] -> {out1}, {out2}")


if __name__ == "__main__":
    main()
