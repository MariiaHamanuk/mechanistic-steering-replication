"""Step 4 (control, closed loop): steer pi0.5 inside the LIBERO simulator and check that the robot behaves
differently AND still completes the task.

For every task and init state, the same episode is run under several conditions:
  baseline               no intervention
  <target>_L<l>          closed-form controller (paper Eq. 7) on the dz observer at layer l, asking for
                         dz >= its 90th percentile (dz_high) or dz <= its 10th percentile (dz_low)
  fixed<+a>_L<l>         (optional, --alphas) fixed shift x_l += a * ||x_l|| * W/||W||, as in sweep.py
  <cond>_rand            (optional, --random_ctrl) the same per-call shift size along a fixed random direction

The controller acts on every prefix pass, i.e. every time the policy predicts a new action chunk, so the
closed loop re-applies it as the scene changes. Conditions share the task, init state and torch seed, so
episodes are paired with the baseline (McNemar test on success flips, paired differences of the metrics).

Per episode we log success, steps, executed dz (mean, fraction > 0), end-effector height (start/max/mean/
end), path length, and the observer value before/after the intervention. Results are appended to
episodes.jsonl as they finish, so an interrupted run resumes where it stopped.

  python feature_control/scripts/rollout.py --run feature_control/logs/pi05_libero --layers 4,5,6,7,8

Needs the run directory from collect.py + probe.py (probes.npz, labels.npz, meta.json).

Observation format follows LeRobot's LIBERO env and the lerobot/libero dataset the policy was trained on:
both cameras rotated 180 degrees, state = eef pos (3) + eef axis-angle (3) + gripper qpos (2), gripper action
-1 open / +1 close (no inversion, unlike OpenVLA). If the baseline success rate is far below the ~85-95%
expected for pi0.5 on LIBERO, check these first (--no_flip toggles the rotation).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

from feature_control.common import load_policy, provenance, write_json_keep_old  # noqa: E402
from feature_control.hooks import PrefixSteer, Probe, Steer  # noqa: E402
from libero_experiments.experiment_log import mcnemar_exact_p, wilson_ci  # noqa: E402

MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
NUM_STEPS_WAIT = 10  # let objects settle, as in the LIBERO / OpenVLA / LeRobot evaluations
DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


# ----------------------------------------------------------------------------- LIBERO

def ensure_libero_config() -> None:
    """LIBERO asks interactively for paths on first import if it has no config: write one up front.

    An explicit LIBERO_CONFIG_PATH or the library's own ~/.libero/config.yaml (e.g. from an earlier
    lerobot-eval run) wins; we only write one when there is none and the package ships its assets.
    """
    if os.environ.get("LIBERO_CONFIG_PATH") or (Path.home() / ".libero" / "config.yaml").exists():
        return
    cfg_dir = _REPO / "utils" / "libero_config_lerobot"  # separate from the openvla env's config
    cfg_file = cfg_dir / "config.yaml"
    if not cfg_file.exists():
        spec = importlib.util.find_spec("libero.libero")  # imports the parent package only
        if spec is None or spec.origin is None:
            raise SystemExit("LIBERO is not installed in this env (expected via lerobot[libero])")
        root = Path(spec.origin).parent
        if not (root / "assets").is_dir():
            print(f"[rollout] no assets in {root}: leaving LIBERO config to the library")
            return
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg_file.write_text(
            f"benchmark_root: {root}\nbddl_files: {root / 'bddl_files'}\ninit_states: {root / 'init_files'}\n"
            f"datasets: {_REPO / 'utils' / 'libero_datasets'}\nassets: {root / 'assets'}\n"
        )
        print(f"[rollout] wrote LIBERO config {cfg_file}")
    os.environ["LIBERO_CONFIG_PATH"] = str(cfg_dir)


def make_env(task, resolution: int):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
    env.seed(0)
    return env


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    quat = np.array(quat, dtype=np.float64)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return quat[:3] * 2.0 * math.acos(quat[3]) / den


class ObsAdapter:
    """LIBERO observation dict -> the batch format of lerobot/libero dataset items (as collate() builds it)."""

    def __init__(self, cfg, flip: bool):
        self.flip = flip
        self.cams = {}
        for key in cfg.input_features:
            if "image" not in key:
                continue
            k = key.lower()
            if "empty" in k:
                continue  # padded camera slot, filled by the policy itself
            self.cams[key] = "robot0_eye_in_hand_image" if ("wrist" in k or k.endswith("2")) else "agentview_image"
        if sorted(self.cams.values()) != ["agentview_image", "robot0_eye_in_hand_image"]:
            raise SystemExit(f"Unexpected camera inputs {list(cfg.input_features)}: map them in ObsAdapter")
        print(f"[rollout] cameras: {self.cams} (rotated 180°: {flip})")

    def image(self, obs, cam):
        img = obs[cam]
        return img[::-1, ::-1] if self.flip else img

    def __call__(self, obs: dict, task: str) -> dict:
        batch = {}
        for key, cam in self.cams.items():
            img = np.ascontiguousarray(self.image(obs, cam))
            batch[key] = torch.from_numpy(img).permute(2, 0, 1).float().div(255.0)[None]
        state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"]]).astype(np.float32)
        batch["observation.state"] = torch.from_numpy(state)[None]
        batch["task"] = [task]
        return batch


# ----------------------------------------------------------------------------- steering conditions

class MatchedRandomSteer(Steer):
    """Same per-call shift size as the wrapped steer, along a fixed random unit direction (control)."""

    def __init__(self, base: Steer, direction: np.ndarray):
        super().__init__(probe=base.probe, mode=base.mode, alpha=base.alpha, xi_min=base.xi_min,
                         xi_max=base.xi_max, margin=base.margin)
        self.direction = direction

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        u = super().delta(x)
        r = torch.as_tensor(self.direction, device=x.device, dtype=torch.float32)
        if self.mode == "fixed" and self.alpha < 0:
            r = -r  # keep +alpha and -alpha controls distinct (the norm alone drops the sign)
        return u.norm(dim=1, keepdim=True) * r[None, :]


def build_conditions(args, pz, feats, lab) -> dict[str, Steer | None]:
    fi = feats.index("dz")
    q10, q90 = np.percentile(lab["dz"], [10, 90])
    margin = args.margin_sd * float(np.std(lab["dz"]))
    conds: dict[str, Steer | None] = {"baseline": None}
    layers = [int(x) for x in args.layers.split(",") if x != ""]
    for l in layers:
        probe = Probe(layer=l, feature="dz", W=pz["W"][fi, l], b=float(pz["b"][fi, l]), kind="regression")
        for t in [t for t in args.targets.split(",") if t]:
            lo, hi = {"dz_high": (q90, np.inf), "dz_low": (-np.inf, q10)}[t]
            conds[f"{t}_L{l}"] = Steer(probe, mode="controller", xi_min=lo, xi_max=hi, margin=margin)
        for a in [float(a) for a in args.alphas.split(",") if a]:
            conds[f"fixed{a:+g}_L{l}"] = Steer(probe, mode="fixed", alpha=a)
    if args.random_ctrl:
        d = pz["W"].shape[-1]
        for name in [n for n in conds if n != "baseline"]:
            l = conds[name].probe.layer
            rng = np.random.default_rng(args.seed * 1000 + l)
            v = rng.standard_normal(d)
            conds[f"{name}_rand"] = MatchedRandomSteer(conds[name], v / np.linalg.norm(v))
    return conds


# ----------------------------------------------------------------------------- one episode

def run_episode(env, init_state, policy, pre, post, adapt, task, steer, max_steps, seed, video_path=None):
    policy.reset()
    torch.manual_seed(seed)  # same denoising-noise stream in every condition of this episode
    hook = None
    if steer is not None:
        steer.stats = {"calls": 0, "active": 0, "xi_before": [], "xi_after": [], "u_norm": [], "x_norm": []}
        hook = PrefixSteer(policy, [steer])
    env.reset()
    obs = env.set_init_state(init_state)
    eef, acts, frames = [np.array(obs["robot0_eef_pos"])], [], []
    done, t, infer_s = False, 0, 0.0
    try:
        while t < max_steps + NUM_STEPS_WAIT:
            if t < NUM_STEPS_WAIT:
                obs, _, done, _ = env.step(DUMMY_ACTION)
                t += 1
                continue
            if video_path is not None:
                frames.append(np.ascontiguousarray(adapt.image(obs, "agentview_image")))
            ts = time.time()
            with torch.no_grad():
                action = post(policy.select_action(pre(adapt(obs, task))))
            infer_s += time.time() - ts
            a = action.float().cpu().numpy().reshape(-1)[:7]
            obs, _, done, _ = env.step(a.tolist())
            acts.append(a)
            eef.append(np.array(obs["robot0_eef_pos"]))
            t += 1
            if done:
                break
    finally:
        if hook is not None:
            hook.remove()

    eef, acts = np.array(eef), np.array(acts) if acts else np.zeros((0, 7))
    ep = {
        "success": bool(done), "steps": len(acts),
        "mean_dz": float(acts[:, 2].mean()) if len(acts) else None,
        "frac_dz_pos": float((acts[:, 2] > 0).mean()) if len(acts) else None,
        "z_start": float(eef[0, 2]), "z_max": float(eef[:, 2].max()), "z_mean": float(eef[:, 2].mean()),
        "z_end": float(eef[-1, 2]),
        "path_len": float(np.linalg.norm(np.diff(eef, axis=0), axis=1).sum()) if len(eef) > 1 else 0.0,
        "frac_gripper_close": float((acts[:, 6] > 0).mean()) if len(acts) else None,
        "infer_ms_per_step": infer_s / max(len(acts), 1) * 1000,
    }
    if steer is not None and steer.stats["calls"]:
        st = steer.stats
        xb, xa = np.array(st["xi_before"]), np.array(st["xi_after"])
        inside = lambda v: (v >= steer.xi_min) & (v <= steer.xi_max)  # noqa: E731
        ep.update({
            "steer_calls": st["calls"], "steer_active_frac": st["active"] / len(st["u_norm"]),
            "xi_before_mean": float(xb.mean()), "xi_after_mean": float(xa.mean()),
            "xi_inside_before": float(inside(xb).mean()), "xi_inside_after": float(inside(xa).mean()),
            "rel_u_norm": float(np.mean(np.array(st["u_norm"]) / np.array(st["x_norm"]))),
        })
    if video_path is not None and frames:
        try:
            import imageio

            video_path.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(video_path, frames, fps=20)
        except Exception as e:  # never lose an episode over a video
            print(f"[rollout] video skipped: {e}")
    return ep


# ----------------------------------------------------------------------------- summary

PAIRED = ["mean_dz", "frac_dz_pos", "z_max", "z_mean", "steps", "path_len"]


def summarize(episodes: list[dict], conds: list[str]) -> dict:
    by = {c: [e for e in episodes if e["condition"] == c] for c in conds}
    base = {(e["task_id"], e["trial"]): e for e in by.get("baseline", [])}
    out = {}
    for c, eps in by.items():
        if not eps:
            continue
        k, n = sum(e["success"] for e in eps), len(eps)
        s = {"n": n, "success_rate": k / n, "success_ci95": list(wilson_ci(k, n))}
        for m in PAIRED + ["xi_inside_before", "xi_inside_after", "rel_u_norm"]:
            vals = [e[m] for e in eps if e.get(m) is not None]
            if vals:
                s[m] = float(np.mean(vals))
        pairs = [(e, base[(e["task_id"], e["trial"])]) for e in eps if (e["task_id"], e["trial"]) in base]
        if c != "baseline" and pairs:
            ob = sum(b["success"] and not e["success"] for e, b in pairs)
            orun = sum(e["success"] and not b["success"] for e, b in pairs)
            s["paired"] = {"n_pairs": len(pairs), "only_baseline_success": ob, "only_steered_success": orun,
                           "mcnemar_p": mcnemar_exact_p(ob, orun)}
            for m in PAIRED:
                d = [e[m] - b[m] for e, b in pairs if e.get(m) is not None and b.get(m) is not None]
                if d:
                    half = 1.96 * float(np.std(d, ddof=1)) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
                    s["paired"][f"d_{m}"] = {"mean": float(np.mean(d)), "ci95": [float(np.mean(d)) - half,
                                                                               float(np.mean(d)) + half]}
        out[c] = s
    return out


def print_table(summary: dict) -> None:
    print(f"\n{'condition':<22}{'n':>4}{'success':>9}{'dsucc':>7}{'McN p':>7}{'mean dz':>10}{'d dz [95% CI]':>27}"
          f"{'dz_max(m)':>11}{'obs in->out':>13}")
    base_sr = summary.get("baseline", {}).get("success_rate")
    for c, s in summary.items():
        p = s.get("paired", {})
        dd = p.get("d_mean_dz")
        dz_ci = f"{dd['mean']:+.4f} [{dd['ci95'][0]:+.4f},{dd['ci95'][1]:+.4f}]" if dd else ""
        zmax = p.get("d_z_max", {}).get("mean")
        dsucc = f"{s['success_rate'] - base_sr:+.0%}" if base_sr is not None and c != "baseline" else ""
        obs = (f"{s['xi_inside_before']:.0%}->{s['xi_inside_after']:.0%}" if "xi_inside_after" in s else "")
        print(f"{c:<22}{s['n']:>4}{s['success_rate']:>9.0%}{dsucc:>7}"
              f"{(format(p['mcnemar_p'], '.2f') if p else ''):>7}{s.get('mean_dz', float('nan')):>+10.4f}{dz_ci:>27}"
              f"{(format(zmax, '+.3f') if zmax is not None else ''):>11}{obs:>13}")


def plot(summary: dict, out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[rollout] plot skipped: {e}")
        return
    names = [c for c in summary if c != "baseline"]
    if not names:
        return
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(max(8, 0.6 * len(names) + 4), 4))
    sr = [summary[c]["success_rate"] for c in names]
    err = np.array([[summary[c]["success_rate"] - summary[c]["success_ci95"][0],
                     summary[c]["success_ci95"][1] - summary[c]["success_rate"]] for c in names]).T
    axes[0].bar(x, sr, yerr=err, capsize=2, color="#4C78A8")
    if "baseline" in summary:
        axes[0].axhline(summary["baseline"]["success_rate"], color="k", ls="--", lw=1, label="baseline")
        axes[0].legend(fontsize=8)
    axes[0].set_ylabel("success rate (95% CI)")
    axes[0].set_ylim(0, 1.05)
    d = [summary[c].get("paired", {}).get("d_mean_dz", {}) for c in names]
    m = [v.get("mean", np.nan) for v in d]
    e = np.array([[v["mean"] - v["ci95"][0], v["ci95"][1] - v["mean"]] if v else [np.nan, np.nan] for v in d]).T
    axes[1].bar(x, m, yerr=np.nan_to_num(e), capsize=2, color="#F58518")
    axes[1].axhline(0, color="gray", lw=0.6)
    axes[1].set_ylabel("Δ executed dz vs baseline (paired)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="collect+probe run dir (probes.npz, labels.npz, meta.json)")
    p.add_argument("--out", default="", help="default: <run>/rollout<tag>")
    p.add_argument("--tag", default="")
    p.add_argument("--suite", default="libero_10", choices=sorted(MAX_STEPS))
    p.add_argument("--tasks", default="all", help="comma-separated task ids, or 'all'")
    p.add_argument("--trials", type=int, default=3, help="init states per task (same ones in every condition)")
    p.add_argument("--layers", default="4,5,6,7,8")
    p.add_argument("--targets", default="dz_high,dz_low", help="controller targets; '' = none")
    p.add_argument("--margin_sd", type=float, default=1.0,
                   help="controller aims this many label-SDs inside the interval (0 = paper's minimal shift, "
                        "which barely moved predicted dz offline)")
    p.add_argument("--alphas", default="", help="optional fixed shifts in units of ||x_l||, e.g. '-0.3,0.3'")
    p.add_argument("--random_ctrl", action="store_true", help="add a matched-norm random-direction condition each")
    p.add_argument("--max_steps", type=int, default=0, help="0 = suite default; small values for smoke tests")
    p.add_argument("--resolution", type=int, default=256, help="camera size (lerobot/libero images are 256x256)")
    p.add_argument("--no_flip", action="store_true", help="do not rotate camera images by 180 degrees")
    p.add_argument("--dtype", default="", help="model dtype; default: the one used in collect.py")
    p.add_argument("--video_trials", type=int, default=1, help="save videos for the first N trials of each task")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_summary", action="store_true",
                   help="part of a parallel run: only write episodes (several processes append to one episodes.jsonl)")
    p.add_argument("--summarize_only", action="store_true",
                   help="no simulation: summarize the episodes already in <out>/episodes.jsonl (after parallel parts)")
    args = p.parse_args()

    run = Path(args.run)
    out = Path(args.out) if args.out else run / f"rollout{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run / "meta.json").read_text())
    pz = np.load(run / "probes.npz")
    feats = list(pz["features"])
    lab = dict(np.load(run / "labels.npz"))
    conds = build_conditions(args, pz, feats, lab)
    print(f"[rollout] {len(conds)} conditions: {', '.join(conds)}")

    ep_file = out / "episodes.jsonl"
    episodes = [json.loads(l) for l in ep_file.read_text().splitlines() if l.strip()] if ep_file.exists() else []
    if args.summarize_only:
        return finish(args, out, episodes, conds, sorted({e["task_id"] for e in episodes}), time.time())

    ensure_libero_config()
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = list(range(suite.n_tasks)) if args.tasks == "all" else [int(t) for t in args.tasks.split(",")]
    max_steps = args.max_steps or MAX_STEPS[args.suite]

    policy, pre, post, cfg = load_policy(meta["policy"], dtype=args.dtype or meta["dtype"])
    adapt = ObsAdapter(cfg, flip=not args.no_flip)

    done_keys = {(e["condition"], e["task_id"], e["trial"]) for e in episodes}
    if episodes:
        print(f"[rollout] resuming: {len(episodes)} episodes already in {ep_file}")
    (out / "config.json").write_text(json.dumps({
        "args": vars(args), "conditions": {c: (None if s is None else {"layer": s.probe.layer, "mode": s.mode,
                                                 "alpha": s.alpha, "xi_min": s.xi_min, "xi_max": s.xi_max,
                                                 "margin": s.margin, "random": isinstance(s, MatchedRandomSteer)})
                                         for c, s in conds.items()},
        "max_steps": max_steps, "policy": meta["policy"], "provenance": provenance(args)}, indent=2, default=str))

    todo = sum((c, t, tr) not in done_keys for t in task_ids for tr in range(args.trials) for c in conds)
    print(f"[rollout] tasks {task_ids}: {todo} episodes to run")
    t0, n_new = time.time(), 0
    for task_id in task_ids:
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        env = make_env(task, args.resolution)
        try:
            for trial in range(args.trials):
                for c, steer in conds.items():
                    if (c, task_id, trial) in done_keys:
                        continue
                    video = (out / "videos" / f"task{task_id:02d}_trial{trial:02d}_{c}.mp4"
                             if trial < args.video_trials else None)
                    seed = args.seed * 1_000_000 + task_id * 1000 + trial
                    ep = run_episode(env, init_states[trial % len(init_states)], policy, pre, post, adapt,
                                     task.language, steer, max_steps, seed, video)
                    ep.update({"condition": c, "task_id": task_id, "trial": trial, "task": task.language})
                    episodes.append(ep)
                    with ep_file.open("a") as f:
                        f.write(json.dumps(ep) + "\n")
                    n_new += 1
                    eta = (time.time() - t0) / n_new * (todo - n_new) / 60
                    print(f"[rollout] task {task_id} trial {trial} {c:<20} success={ep['success']!s:<5} "
                          f"steps={ep['steps']:3d} mean_dz={ep['mean_dz'] or 0:+.4f} z_max={ep['z_max']:.3f}"
                          + (f" obs_in {ep['xi_inside_before']:.0%}->{ep['xi_inside_after']:.0%}"
                             if "xi_inside_after" in ep else "")
                          + f" | {n_new}/{todo}, ETA {eta:.0f} min", flush=True)
        finally:
            env.close()

    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    (out / f"gpu_mem_tasks{'_'.join(map(str, task_ids))}.json").write_text(json.dumps({"peak_gpu_mem_gb": peak}))
    print(f"[rollout] peak GPU memory of this process: {peak:.1f} GB")
    if args.no_summary:
        print(f"[rollout] part done (tasks {task_ids}, {n_new} episodes, {(time.time() - t0) / 60:.1f} min)")
        return
    finish(args, out, episodes, conds, task_ids, t0)


def finish(args, out: Path, episodes: list[dict], conds: dict, task_ids: list[int], t0: float) -> None:
    summary = summarize(episodes, list(conds))
    write_json_keep_old(out / "summary.json", {"suite": args.suite, "tasks": task_ids, "trials": args.trials,
                                               "conditions": summary, "provenance": provenance(args)})
    print_table(summary)
    plot(summary, out / "rollout.png")
    print(f"\n[rollout] DONE -> {out}  ({(time.time() - t0) / 60:.1f} min, {len(episodes)} episodes)")


if __name__ == "__main__":
    main()
