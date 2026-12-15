"""CPU-only post hoc G4 audit. Do not use to promote a failed X3 run."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.progress_model import load_progress_model


@torch.no_grad()
def main():
    out = Path("results/exp_x1/partial")
    check = json.loads((out / "progress_check.json").read_text())
    root = Path("runs/tmp2/exp_x1-psbc/teacher_rollouts")
    net, meta = load_progress_model("teachers/stackcube_progress_demos200.pt", torch.device("cpu"))
    result = {}
    for name in ("noise03", "det"):
        data = torch.load(root / (name + ".pt"), map_location="cpu", weights_only=False)
        m = data["meta"]
        events = [e for e in check["drop_events"] if e["source"] == name + ".pt"]
        result[name] = dict(seed=m["seed"], seconds=m["seconds"], sps=m["steps"]/m["seconds"],
                            drops=len(events), detected=sum(e["drop"] >= .2 for e in events))
    # Independently reconstruct s0..s50 from the initial obs and every real next_obs.
    def episodes(x):
        return x.reshape(4, 50, 256, -1).transpose(1, 2).reshape(1024, 50, -1)
    states = torch.cat([episodes(data["obs"])[:, :1], episodes(data["next_obs"])], dim=1)
    rew = episodes(data["rew"])[:, :, 0].numpy()
    ok = rew[:, -1] > 0
    p = net(states.flatten(0, 1)).reshape(1024, 51).numpy().astype(float)
    w = np.clip((p[:, 5:] - p[:, :-5]) / meta["g"], 0, 1)
    peak = np.maximum.accumulate(p, axis=1)
    result["failed_once_success"] = int((~ok & (rew > 0).any(1)).sum())
    result["failure_weight_share"] = w[~ok].sum()/w.sum()
    rng = np.random.default_rng(20261213)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    fig.suptitle("EXP_X1   /   NOT FINISHED      •      G4 audit   /   deterministic teacher", fontsize=15)
    boot = []
    for name, mask, color in [("success", ok, "#007f80"), ("failure", ~ok, "#c35b22")]:
        v = w[mask]
        means = v.mean(1)
        assert abs(means.mean()-check["G4"]["mean_w_"+name]) < 1e-6
        boot.append(rng.choice(means, (5000,len(v))).mean(1))
        result[name] = dict(n=len(v), mean=means.mean(), sd=means.std(ddof=1),
                            early=v[:, :15].mean(), late=v[:, 15:].mean(),
                            positive=(v>0).mean(), mean_selected=v[v>0].mean(),
                            below_peak_share=v[p[mask,5:] <= peak[mask,:-5]].sum()/v.sum())
        for ax, y in zip(axes, [p[mask], v, v.cumsum(1)]):
            mu = y.mean(0)
            se = y.std(0, ddof=1)/np.sqrt(len(v))
            ax.plot(mu, lw=2.2, color=color, label=f"{name} (n={len(v)})")
            ax.fill_between(range(len(mu)), mu-se, mu+se, color=color, alpha=.15)
    result["difference_ci"] = np.quantile(boot[0]-boot[1], [.025,.975]).tolist()
    for ax, title in zip(axes, ["Predicted progress", "Five-step weight", "Cumulative weight"]):
        ax.set(title=title, xlabel="State index" if ax is axes[0] else "Action index")
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.savefig(out/"fig_g4.png", dpi=160)
    (out/"g4_audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
