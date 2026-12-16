"""exp_x1 self-BC: which rows of a finished round are imitated, and with what weight
(roadmap/exp_x1_progress_self_bc.md section 4).

A round = num_envs episodes that start and end together (fixed horizon T, ignore_terminations), so at the
end of every round all T + 1 states of every episode are known. Row t of an episode is (s_t, a_t), a_t the
action that was executed (teacher or student).

  progress        w_t = clip([P(s_{t+k}) - P(s_t)]_+ / g, 0, 1) on rows with t + k <= T; rows with w_t > 0
  random_matched  n = number of rows `progress` would take (same round, same P); n rows chosen uniformly
                  among the rows with t + k <= T, and the n progress weights shuffled over them
  success         episodes with success_at_end = 1, rows t <= first t with reward > 0, w = 1
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

SELF_BC_MODES = ("peak", "recovery", "random_recovery", "none", "progress", "random_matched", "success")


@torch.no_grad()
def progress_weights(prog: torch.Tensor, k: int, g: float, mode: str = "progress") -> Tuple[torch.Tensor, torch.Tensor]:
    """prog: [T + 1, N] progress of the states s_0..s_T. Returns w [T, N] and valid [T, N] (t + k <= T)."""
    if k < 1 or g <= 0.0:
        raise ValueError("need k >= 1 and g > 0")
    T, N = prog.shape[0] - 1, prog.shape[1]
    w = torch.zeros((T, N), dtype=torch.float32, device=prog.device)
    valid = torch.zeros((T, N), dtype=torch.bool, device=prog.device)
    if k <= T:
        rows = T + 1 - k  # t = 0..T-k
        w[:rows] = ((prog[k:] - prog[:rows]) / g).clamp(0.0, 1.0)
        if mode in ("peak", "recovery", "random_recovery"):
            peak = prog[:rows].cummax(dim=0).values
            high = ((prog[k:] - peak) / g).clamp(0., 1.)
            w[:rows] = high if mode == "peak" else high + .25 * (w[:rows] - high)
        valid[:rows] = True
    return w, valid


@torch.no_grad()
def first_reward_step(rew: torch.Tensor) -> torch.Tensor:
    """rew: [T, N]. First t with rew > 0 per env (T if none)."""
    T = rew.shape[0]
    t = torch.arange(T, device=rew.device).unsqueeze(1).expand_as(rew)
    big = torch.full_like(t, T)
    return torch.where(rew > 0, t, big).min(dim=0).values


@torch.no_grad()
def select_rows(mode: str, prog: Optional[torch.Tensor], rew: torch.Tensor, success_at_end: torch.Tensor,
                k: int, g: float, generator: Optional[torch.Generator] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Returns w [T, N], chosen [T, N] (bool) and the number of rows `progress` would take (-1 without P)."""
    if mode not in SELF_BC_MODES or mode == "none":
        raise ValueError(f"select_rows needs a self-BC mode, got {mode!r}")
    T, N = rew.shape
    progress_rows = -1
    if prog is not None:
        w_p, valid = progress_weights(prog, k, g, mode)
        chosen_p = valid & (w_p > 0)
        progress_rows = int(chosen_p.sum().item())
    if mode in ("progress", "peak", "recovery"):
        assert prog is not None, "progress mode needs P"
        return w_p * chosen_p, chosen_p, progress_rows
    if mode in ("random_matched", "random_recovery"):
        assert prog is not None, "random_matched mode needs P (it copies the progress count and weights)"
        flat_valid = valid.reshape(-1).nonzero().squeeze(1)
        n = progress_rows
        pick = flat_valid[torch.randperm(flat_valid.numel(), generator=generator, device=rew.device)[:n]]
        weights = w_p.reshape(-1)[chosen_p.reshape(-1)]
        weights = weights[torch.randperm(n, generator=generator, device=rew.device)]
        w = torch.zeros(T * N, dtype=torch.float32, device=rew.device)
        chosen = torch.zeros(T * N, dtype=torch.bool, device=rew.device)
        w[pick] = weights
        chosen[pick] = True
        return w.reshape(T, N), chosen.reshape(T, N), progress_rows
    # success
    first = first_reward_step(rew)
    t = torch.arange(T, device=rew.device).unsqueeze(1)
    chosen = success_at_end.reshape(1, N).bool() & (t <= first.reshape(1, N))
    return chosen.float(), chosen, progress_rows


class SelfBCRound:
    """Keeps one round of (s_t, a_t, teacher executed?, r_t); at the round end returns the rows to imitate
    and accumulates statistics for the next metrics row."""

    def __init__(self, mode: str, horizon: int, num_envs: int, obs_dim: int, act_dim: int, device: torch.device,
                 progress: Optional[torch.nn.Module] = None, k: int = 5, g: float = 1.0, seed: int = 0) -> None:
        if mode not in SELF_BC_MODES or mode == "none":
            raise ValueError(f"Unknown self-BC mode {mode!r}")
        if mode not in ("none", "success") and progress is None:
            raise ValueError(f"self-BC mode {mode} needs a progress model")
        self.mode, self.T, self.N = mode, int(horizon), int(num_envs)
        self.progress, self.k, self.g = progress, int(k), float(g)
        self.obs = torch.zeros((self.T + 1, self.N, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((self.T, self.N, act_dim), dtype=torch.float32, device=device)
        self.teacher = torch.zeros((self.T, self.N), dtype=torch.bool, device=device)
        self.rew = torch.zeros((self.T, self.N), dtype=torch.float32, device=device)
        self.t = 0
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(20261213 + int(seed) * 1019)
        self.reset_stats()
        self.rows_total = 0
        self.rounds = 0

    def reset_stats(self) -> None:
        self.diag = {}
        self.s = {"rounds": 0, "rows": 0, "valid_rows": 0, "progress_rows": 0, "w_sum": 0.0, "teacher_rows": 0,
                  "failed_rows": 0, "p_end_succ": 0.0, "n_succ": 0, "p_end_fail": 0.0, "n_fail": 0}

    @torch.no_grad()
    def add_step(self, obs: torch.Tensor, act: torch.Tensor, teacher: Optional[torch.Tensor], rew: torch.Tensor) -> None:
        if self.t >= self.T:
            raise RuntimeError(f"self-BC round longer than the horizon {self.T}: episodes must end together")
        self.obs[self.t] = obs
        self.act[self.t] = act
        self.teacher[self.t] = False if teacher is None else teacher.reshape(-1).bool()
        self.rew[self.t] = rew.reshape(-1).float()
        self.t += 1

    @torch.no_grad()
    def finish(self, final_obs: torch.Tensor, success_at_end: torch.Tensor
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """final_obs: real s_T of every env. Returns (obs, act, w, teacher) of the chosen rows."""
        if self.t != self.T:
            raise RuntimeError(f"self-BC round ended after {self.t} steps, expected {self.T}")
        self.obs[self.T] = final_obs
        succ = success_at_end.reshape(-1).bool().to(self.obs.device)
        prog = None
        if self.progress is not None:
            prog = self.progress(self.obs.reshape(-1, self.obs.shape[-1])).reshape(self.T + 1, self.N)
        w, chosen, progress_rows = select_rows(self.mode, prog, self.rew, succ, self.k, self.g, self.generator)
        # Window totals, independent of the selection RNG. Transfer all diagnostics together.
        valid = (torch.arange(self.T, device=w.device)[:, None] <= self.T - self.k).expand_as(chosen)
        if self.mode == "success":
            valid = torch.ones_like(chosen)
        fields = {"success_episodes": succ.sum(), "sum_w": w.sum()}
        for src, owner in [("teacher", self.teacher), ("student", ~self.teacher)]:
            for label, outcome in [("success", succ), ("failure", ~succ)]:
                mask = owner & outcome
                key = src + "_" + label
                fields[key + "_eligible"] = (valid & mask).sum()
                fields[key + "_rows"] = (chosen & mask).sum()
                fields[key + "_w"] = (w * mask).sum()
        ever = (self.rew > 0).any(0)
        after = torch.arange(self.T, device=w.device)[:, None] > first_reward_step(self.rew)
        takeover = torch.zeros_like(chosen)
        for offset in range(1, min(self.k, self.T)):
            takeover[:-offset] |= self.teacher[offset:]
        student_failure = ~self.teacher & ~succ & valid
        for key, mask in [("lost", ever & ~succ), ("never", ~ever & ~succ),
                          ("post_success", after), ("rescued_window", student_failure & takeover),
                          ("student_window", student_failure & ~takeover)]:
            fields[key + "_rows"] = (chosen & mask).sum()
            fields[key + "_w"] = (w * mask).sum()
        if self.mode in ("random_matched", "random_recovery"):
            ref, _ = progress_weights(prog, self.k, self.g, self.mode)
            if not torch.equal(w[chosen].sort().values, ref[ref > 0].sort().values):
                raise RuntimeError("C did not preserve within-round progress weights")
        for key, value in zip(fields, torch.stack(list(fields.values())).tolist()):
            self.diag[key] = self.diag.get(key, 0) + value
        out = (self.obs[: self.T][chosen].clone(), self.act[chosen].clone(), w[chosen].clone(),
               self.teacher[chosen].clone())
        n = int(chosen.sum().item())
        s = self.s
        s["rounds"] += 1
        s["rows"] += n
        s["valid_rows"] += (self.T + 1 - self.k) * self.N if self.mode != "success" else self.T * self.N
        s["progress_rows"] += max(progress_rows, 0)
        s["w_sum"] += float(w[chosen].sum().item())
        s["teacher_rows"] += int(self.teacher[chosen].sum().item())
        s["failed_rows"] += int((chosen & ~succ.reshape(1, -1)).sum().item())
        if prog is not None:
            s["p_end_succ"] += float(prog[self.T][succ].sum().item())
            s["n_succ"] += int(succ.sum().item())
            s["p_end_fail"] += float(prog[self.T][~succ].sum().item())
            s["n_fail"] += int((~succ).sum().item())
        self.rows_total += n
        self.rounds += 1
        self.t = 0
        return out

    def metrics(self) -> Dict[str, float]:
        """Window statistics since the last call (one metrics row)."""
        s = self.s
        rows = max(s["rows"], 1)
        out = {
            "sbc/rows_added": float(s["rows"]),
            "sbc/rows_added_total": float(self.rows_total),
            "sbc/progress_rows": float(s["progress_rows"]),
            "sbc/accept_rate": s["rows"] / max(s["valid_rows"], 1),
            "sbc/mean_w": s["w_sum"] / rows,
            "sbc/teacher_src_frac": s["teacher_rows"] / rows,
            "sbc/from_failed_ep_frac": s["failed_rows"] / rows,
            "sbc/rounds": float(self.rounds),
        }
        out.update({"sbc/" + key: value for key, value in self.diag.items()})
        if not s["rows"]:
            for key in ("sbc/teacher_src_frac", "sbc/from_failed_ep_frac", "sbc/mean_w"):
                out.pop(key)
        if s["n_succ"]:
            out["sbc/p_end_success"] = s["p_end_succ"] / s["n_succ"]
        if s["n_fail"]:
            out["sbc/p_end_failure"] = s["p_end_fail"] / s["n_fail"]
        self.reset_stats()
        return out
