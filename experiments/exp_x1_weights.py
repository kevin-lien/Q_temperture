"""EXP_X1.1 paired offline comparison on frozen teacher rollouts."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from experiments.progress_model import load_progress_model
from experiments.exp_x1_progress_check import auroc, drop_events

ROOT = Path('runs/tmp2/exp_x1-psbc')
OUT = Path('results/exp_x1/weighting')
SEEDS = (60000, 70000, 80000)


def weights(p, g, k=5):
    future = p[:, k:]
    local = np.clip((future - p[:, :-k])/g, 0, 1)
    peak = np.maximum.accumulate(p, axis=1)[:, :-k]
    high = np.clip((future - peak)/g, 0, 1)
    return dict(L=local, H=high, R=high + .25*(local-high))


@torch.no_grad()
def evaluate(seed):
    old = {40000: "det", 41000: "noise03"}
    path = ROOT / (f"teacher_rollouts/{old[seed]}.pt" if seed in old else f"weighting/{seed}.pt")
    data = torch.load(path, map_location="cpu", weights_only=False)
    m = data["meta"]
    assert m["seed"] == seed and m["steps"] == (12800 if seed == 90000 else 51200)
    assert m["reward_mode"] == "sparse" and m["horizon"] == 50 and m["num_envs"] == 256
    assert m["action_noise"] == (.3 if seed == 41000 else 0)
    assert Path(m["teacher"]).resolve() == Path("runs/tmp2/maniskill-stackcube/teachers/bc_demos200.pt").resolve()
    def episodes(key):
        x = data[key]
        assert x.shape[0] == m["steps"] and torch.isfinite(x).all()
        return x.reshape(-1, 50, 256, x.numel()//m["steps"]).transpose(1,2).flatten(0,1)
    obs, nxt = episodes("obs"), episodes("next_obs")
    assert torch.equal(obs[:,1:], nxt[:,:-1]) and episodes("act").shape[-1] == 4
    states = torch.cat((obs, nxt[:, -1:]), dim=1)
    ok = episodes("rew")[:, -1, 0].numpy() > 0
    assert ok.mean() == m["success_at_end"]
    net, meta = load_progress_model("teachers/stackcube_progress_demos200.pt", torch.device("cpu"))
    p = net(states.flatten(0,1)).reshape(len(ok),51).numpy()
    w = weights(p, meta["g"])
    assert np.isfinite(p).all()
    if seed == 41000:
        print(seed, "noise stress check only", {k: float(x.mean()) for k,x in w.items()})
        return []
    assert ok.any() and (~ok).any()
    events = drop_events(states.numpy(), p, ok)
    rows = []
    for group, v in w.items():
        a, b = v[ok].mean(), v[~ok].mean()
        if seed == 40000 and group == "L":
            np.testing.assert_allclose([a,b],[.257646577,.268978632],atol=1e-6)
        rows.append(dict(seed=seed, group=group, successes=int(ok.sum()), sps=m["steps"]/m["seconds"],
                         success=a, failure=b, delta=a-b, positive=(v>0).mean(),
                         retention=a/w["L"][ok].mean(), failure_share=v[~ok].sum()/v.sum(),
                         auc=auroc(p[ok,-1],p[~ok,-1]), drops=len(events),
                         detected=sum(e["drop"] >= .2 for e in events)))
    return rows


if __name__ == "__main__":
    if len(sys.argv)>1:
        for number in sys.argv[1:]:
            print(evaluate(int(number)))
    else:
        rows = [r for seed in SEEDS for r in evaluate(seed)]
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/"seeds.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11,4.2),layout="constrained")
        fig.suptitle("EXP_X1.1    /    StackCube    /    Teacher data only    •    3 new seeds")
        groups = ["Local", "New high", "Recovery 25%"]
        for field, label, color, shift in [("success","Successful episodes","#06796d",-.18),
                                             ("failure","Failed episodes","#cc6031",.18)]:
            v = np.array([r[field] for r in rows]).reshape(3,3)
            axes[0].bar(np.arange(3)+shift, v.mean(0), .35, yerr=v.std(0,ddof=1),
                        color=color, label=label, capsize=3)
        axes[0].set(ylim=(0,.36),title="Mean weight per window (± SD)")
        axes[0].legend(frameon=False, fontsize=9)
        axes[1].axhline(0,c="#374152",lw=1)
        for seed, color in zip(SEEDS,["#4756af","#017d71","#b14f14"]):
            axes[1].plot([r["delta"] for r in rows if r["seed"]==seed],marker="o",
                         color=color,label=str(seed))
        axes[1].set(title="Success minus failure by seed")
        axes[1].legend(frameon=False, fontsize=9)
        for ax in axes:
            ax.set_xticks(range(3),groups)
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",alpha=.15)
        fig.savefig(OUT/"fig_weights.png",dpi=165)
        for group in "LHR":
            print(group)
            for field in list(rows[0])[2:]:
                v = np.array([r[field] for r in rows if r["group"]==group])
                print(field,round(float(v.mean()),5),round(float(v.std(ddof=1)),5))
