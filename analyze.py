"""PR #5456 H100 A/B: pull W&B histories (fallback: TensorBoard), write table + plots.
Run inside the container (wandb, matplotlib available)."""
import json, math, os, statistics as st, sys
B = os.path.dirname(os.path.abspath(__file__))
OUT = B
ENTITY, PROJECT = "nv-welcome", "nemo-rl-pr5456-alog-fp32"
RUNS = {"before": "c60fe279", "after": "f8aee26d"}
METRICS = ["train/gen_kl_error", "train/token_mult_prob_error", "train/policy_kl_error",
           "train/sampling_importance_ratio", "train/reward", "train/loss", "train/grad_norm",
           "train/approx_entropy", "train/mean_generation_length" , "train/num_masked_seqs_by_logprob_error",
           "timing/train/total_step_time", "timing/train/weight_sync"]

def num(v):
    if v is None: return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f

def load_wandb(arm):
    import wandb
    api = wandb.Api(timeout=120)
    run = api.run(f"{ENTITY}/{PROJECT}/{RUNS[arm]}")
    rows = list(run.scan_history())
    out = {}
    for r in rows:
        step = r.get("step") if r.get("step") is not None else r.get("_step")
        if step is None: continue
        for k, v in r.items():
            if not k.startswith(("train/", "timing/", "validation/")): continue
            f = num(v)
            if f is not None:
                out.setdefault(k, {})[int(step)] = f
    print(f"[wandb] {arm}: {len(rows)} rows, train/loss steps={len(out.get('train/loss', {}))}", flush=True)
    return out, run.url

def load_tb(arm):
    import glob
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    out = {}
    for d in sorted(glob.glob(f"{B}/../results/{arm}/logs/**/events.out.tfevents.*", recursive=True)):
        ea = EventAccumulator(os.path.dirname(d), size_guidance={"scalars": 0}); ea.Reload()
        for tag in ea.Tags()["scalars"]:
            for e in ea.Scalars(tag):
                out.setdefault(tag, {})[e.step] = e.value
    print(f"[tb] {arm}: train/loss steps={len(out.get('train/loss', {}))}", flush=True)
    return out, None

data, urls = {}, {}
for arm in RUNS:
    try:
        data[arm], urls[arm] = load_wandb(arm)
        if not data[arm].get("train/loss"): raise RuntimeError("empty wandb history")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] wandb failed for {arm}: {e!r}; falling back to TensorBoard", flush=True)
        data[arm], urls[arm] = load_tb(arm)

for arm in RUNS:
    ks = sorted(data[arm]["train/loss"]); print(f"[debug] {arm} train/loss step keys: first {ks[:5]} last {ks[-3:]}", flush=True)
# NeMo-RL logs train metrics at the training step; if the two arms' step keys do not align (e.g. _step is a
# global counter including GPU-monitor rows), re-key every train/ metric by rank order of its logged key.
if not (set(data["before"]["train/loss"]) & set(data["after"]["train/loss"])):
    print("[warn] step keys do not overlap; re-keying by rank order", flush=True)
    for arm in RUNS:
        for m in list(data[arm]):
            ks = sorted(data[arm][m]); data[arm][m] = {i + 1: data[arm][m][k] for i, k in enumerate(ks)}
common = sorted(set(data["before"].get("train/loss", {})) & set(data["after"].get("train/loss", {})))
common = [s for s in common if s >= 1]
print(f"before max step {max(data['before']['train/loss'])}, after max step {max(data['after']['train/loss'])}, common {len(common)} (1..{common[-1]})")

summary = {}
lines = [f"| Metric (steps 1-{common[-1]}) | Before mean | Before max | After mean | After max | After-Before mean |", "|---|---|---|---|---|---|"]
for m in METRICS:
    b = [data["before"][m][s] for s in common if m in data["before"] and s in data["before"][m] and s in data["after"].get(m, {})]
    a = [data["after"][m][s] for s in common if m in data["before"] and s in data["before"][m] and s in data["after"].get(m, {})]
    if not b: continue
    d = st.mean(a) - st.mean(b)
    summary[m] = {"n": len(b), "before_mean": st.mean(b), "before_max": max(b), "before_std": st.pstdev(b),
                  "after_mean": st.mean(a), "after_max": max(a), "after_std": st.pstdev(a), "diff_mean": d,
                  "after_lower_frac": sum(x < y for x, y in zip(a, b)) / len(b)}
    try:
        from scipy import stats
        summary[m]["welch_p"] = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
        summary[m]["ks_p"] = float(stats.ks_2samp(a, b).pvalue)
    except Exception:  # noqa: BLE001
        pass
    lines.append(f"| `{m}` | {st.mean(b):.6g} | {max(b):.6g} | {st.mean(a):.6g} | {max(a):.6g} | {d:+.3g} |")
table = "\n".join(lines)
print(table)

# late-window (last 50 common steps) comparison for the two mismatch metrics
late = common[-50:]
late_lines = [f"| Metric (steps {late[0]}-{late[-1]}) | Before mean | After mean |", "|---|---|---|"]
for m in ("train/gen_kl_error", "train/token_mult_prob_error", "train/reward"):
    b = [data["before"][m][s] for s in late]; a = [data["after"][m][s] for s in late]
    late_lines.append(f"| `{m}` | {st.mean(b):.6g} | {st.mean(a):.6g} |")
late_table = "\n".join(late_lines)
print(late_table)

json.dump({"urls": urls, "common_steps": len(common), "max_common_step": common[-1],
           "before_max_step": max(data['before']['train/loss']), "after_max_step": max(data['after']['train/loss']),
           "summary": summary, "table_md": table, "late_table_md": late_table,
           "per_step": {m: {"step": common, "before": [data["before"][m].get(s) for s in common],
                            "after": [data["after"][m].get(s) for s in common]} for m in summary}},
          open(f"{OUT}/summary.json", "w"), indent=2)

# ---- plots (dataviz: categorical slots 1 (blue) and 2 (orange), 2px lines, hairline grid, legend) ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = {"before": "#2a78d6", "after": "#eb6834"}
SURF, TXT, TXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2,
                     "ytick.color": TXT2, "text.color": TXT, "axes.titlecolor": TXT, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF})
def panel(ax, m, title, ylabel=None, hline=None, log=False):
    for arm in ("before", "after"):
        xs = [s for s in common if s in data[arm].get(m, {})]
        ax.plot(xs, [data[arm][m][s] for s in xs], color=C[arm], lw=2, solid_joinstyle="round", solid_capstyle="round",
                label=f"{arm} ({'main e77523fef' if arm=='before' else 'PR 07cbc78e9'})")
    if hline is not None: ax.axhline(hline, color=GRID, lw=1)
    ax.set_title(title, loc="left", fontsize=11); ax.set_xlabel("step"); ax.set_ylabel(ylabel or m)
    ax.grid(True, color=GRID, lw=1); ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.01)
    if log: ax.set_yscale("log")

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
panel(axes[0, 0], "train/gen_kl_error", "Generation vs training KL (gen_kl_error)")
panel(axes[0, 1], "train/token_mult_prob_error", "Token multiplicative prob error", hline=1.0)
panel(axes[1, 0], "train/policy_kl_error", "Policy KL error (log scale)", log=True)
panel(axes[1, 1], "train/sampling_importance_ratio", "Sampling importance ratio", hline=1.0)
for ax in axes.flat: ax.legend(frameon=False, loc="best", fontsize=9)
fig.suptitle(f"PR #5456 H100 A/B, grpo-qwen3.5-35ba3b-2n8g-automodel-ep16, seed 42, steps 1-{common[-1]}  (blue = before, orange = after)", x=0.01, ha="left", fontsize=12, color=TXT2)
fig.savefig(f"{OUT}/mismatch_metrics.png", dpi=130)

fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
panel(axes[0], "train/reward", "Reward")
panel(axes[1], "train/loss", "Loss")
panel(axes[2], "train/grad_norm", "Grad norm")
for ax in axes.flat: ax.legend(frameon=False, loc="best", fontsize=9)
fig.suptitle(f"PR #5456 H100 A/B, training metrics, steps 1-{common[-1]}  (blue = before, orange = after)", x=0.01, ha="left", fontsize=12, color=TXT2)
fig.savefig(f"{OUT}/training_metrics.png", dpi=130)
print("wrote", OUT)
