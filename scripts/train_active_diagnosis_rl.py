#!/usr/bin/env python3
"""
Innovation: end-to-end RL acquisition policy (fills the ppo_finetune stub in
backend/models/active_diagnosis_rl.py). A single learned policy decides the next
action {ASK symptom / SNIFF waveform / RECAPTURE tongue / STOP} to maximize
diagnostic certainty under cost -- compared against the rule teacher (greedy
information-gain heuristic) and random, on the SAME controlled mechanism CAM-Acq
uses, so RL-vs-greedy is a like-for-like result.

Pilot mode (--iters small) validates the loop learns; full run is gated on user OK.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch, torch.nn.functional as F
from backend.models.active_diagnosis_rl import (
    ActionSpace, DiagnosisEnv, ActiveDiagnosisPolicy, rule_teacher, state_dim)

K, N_S, N_TONGUE, M_WAVE, D_OLF = 8, 24, 6, 4, 8
OUT = ROOT / "results" / "active_diagnosis_rl"; OUT.mkdir(parents=True, exist_ok=True)


class Mechanism:
    """Seeded generative TCM mechanism (same spirit as CAM-Acq's TCMCostKnowledge)."""
    def __init__(self, seed):
        r = np.random.default_rng(seed)
        self.P_symp = np.clip(r.beta(0.5, 0.5, size=(N_S, K)), 0.03, 0.97)      # P(symptom|syndrome)
        self.P_tongue = r.dirichlet(np.ones(N_TONGUE) * 0.5, size=K).T          # (N_TONGUE,K)
        self.olf_sig = r.normal(0, 1, size=(K, D_OLF))                          # syndrome odor fingerprint
        self.wave_sens = np.abs(r.normal(0, 1, size=(M_WAVE, D_OLF)))           # waveform selectivity
        self.symptom_list = [f"s{i}" for i in range(N_S)]
        self.syndrome_symptoms = {y: [f"s{i}" for i in np.argsort(-self.P_symp[:, y])[:6]] for y in range(K)}


class Patient:
    def __init__(self, mech, seed):
        self.m = mech; r = np.random.default_rng(seed)
        self.true_syndrome = int(r.integers(K))
        self._symp = (r.random(N_S) < mech.P_symp[:, self.true_syndrome]).astype(int)
        self._tongue = r.choice(N_TONGUE, p=mech.P_tongue[:, self.true_syndrome])
        self._r = r
    def tongue_vec(self, recapture=False):
        v = np.zeros(N_TONGUE, np.float32); v[self._tongue] = 1.0; return v
    def odor(self, w):
        return (self.m.olf_sig[self.true_syndrome] * self.m.wave_sens[w] +
                0.6 * self._r.normal(0, 1, D_OLF)).astype(np.float32)
    def ask(self, symptom):
        return bool(self._symp[int(symptom[1:])])


class Posterior:
    """Bayesian posterior over syndromes from observed tongue/symptoms/olfaction (the 'hgnn')."""
    def __init__(self, mech): self.m = mech
    def infer(self, tongue, symptom, e_olf):
        t = np.asarray(tongue).ravel(); sv = np.asarray(symptom).ravel(); e = np.asarray(e_olf).ravel()
        lp = np.zeros(K)
        ti = int(np.argmax(t)) if t.sum() > 0 else None
        for y in range(K):
            if ti is not None: lp[y] += np.log(self.m.P_tongue[ti, y] + 1e-6)
            obs = sv != 0
            if obs.any():
                p = self.m.P_symp[obs, y]
                yes = sv[obs] > 0
                lp[y] += np.sum(np.log(np.where(yes, p, 1 - p) + 1e-6))
            if np.abs(e).sum() > 1e-6:                                  # olfaction gaussian match
                lp[y] += -0.15 * np.sum((e - self.m.olf_sig[y] * self.m.wave_sens.mean(0)) ** 2)
        lp -= lp.max(); pp = np.exp(lp); pp /= pp.sum()
        u = float(-np.sum(pp * np.log(pp + 1e-12)) / np.log(K))
        return {"p": pp, "u": u}


def make_env(seed):
    mech = Mechanism(seed % 64)                # 64 mechanism instantiations
    return DiagnosisEnv(Posterior(mech), Patient(mech, seed), ActionSpace(N_S, M_WAVE),
                        mech.symptom_list, mech.syndrome_symptoms,
                        budget=10, stop_threshold=0.25, alpha=5.0)


def rollout(policy, seed):
    env = make_env(seed); s = env.reset(); done = False
    S, A, R, LP, V, MK = [], [], [], [], [], []
    while not done:
        mask = env.valid_mask()
        st = torch.from_numpy(s).float().unsqueeze(0)
        logits, v = policy(st); logits = logits.squeeze(0)
        logits[~torch.from_numpy(mask)] = -1e9
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        S.append(s); A.append(int(a)); LP.append(float(dist.log_prob(a))); V.append(float(v))
        MK.append(mask)
        s, rwd, done, _ = env.step(int(a)); R.append(rwd)
    correct = int(np.argmax(env.p) == env.patient.true_syndrome)
    cost = (env.n_asked + env.n_sniffed)
    return dict(S=S, A=A, R=R, LP=LP, V=V, MK=MK, correct=correct, cost=cost, steps=len(A))


def gae(R, V, gamma=0.99, lam=0.95):
    V = V + [0.0]; adv = np.zeros(len(R)); g = 0.0
    for t in reversed(range(len(R))):
        delta = R[t] + gamma * V[t + 1] - V[t]
        g = delta + gamma * lam * g; adv[t] = g
    ret = adv + np.array(V[:-1])
    return adv, ret


def ppo_train(policy, iters, eps_per=64, seed0=0, clip=0.2, epochs=4, lr=3e-4):
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    sk = seed0
    for it in range(iters):
        batch = [rollout(policy, sk + i) for i in range(eps_per)]; sk += eps_per
        S = torch.tensor(np.array([s for b in batch for s in b["S"]]), dtype=torch.float32)
        A = torch.tensor([a for b in batch for a in b["A"]])
        LPold = torch.tensor([lp for b in batch for lp in b["LP"]])
        MK = torch.tensor(np.array([m for b in batch for m in b["MK"]]))
        advs, rets = [], []
        for b in batch:
            a, r = gae(b["R"], b["V"]); advs.append(a); rets.append(r)
        ADV = torch.tensor(np.concatenate(advs), dtype=torch.float32)
        RET = torch.tensor(np.concatenate(rets), dtype=torch.float32)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for _ in range(epochs):
            logits, V = policy(S); logits = logits.masked_fill(~MK, -1e9)
            dist = torch.distributions.Categorical(logits=logits)
            lp = dist.log_prob(A); ratio = torch.exp(lp - LPold)
            l_clip = -torch.min(ratio * ADV, torch.clamp(ratio, 1 - clip, 1 + clip) * ADV).mean()
            l_v = F.mse_loss(V.squeeze(-1), RET)
            loss = l_clip + 0.5 * l_v - 0.01 * dist.entropy().mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
        acc = np.mean([b["correct"] for b in batch]); cost = np.mean([b["cost"] for b in batch])
        print(f"  iter {it+1:3d}/{iters}  train_acc={acc:.3f}  mean_cost={cost:.2f}  steps={np.mean([b['steps'] for b in batch]):.1f}")
    return policy


def evaluate(policy, n=400, seed0=100000):
    def run(pick):
        accs, costs = [], []
        for i in range(n):
            env = make_env(seed0 + i); s = env.reset(); done = False
            while not done:
                a = pick(policy, env, s)
                s, _, done, _ = env.step(a)
            accs.append(int(np.argmax(env.p) == env.patient.true_syndrome)); costs.append(env.n_asked + env.n_sniffed)
        return np.mean(accs), np.std(accs) / np.sqrt(n), np.mean(costs)
    rl = run(lambda pol, env, s: pol.act(s, env.valid_mask()))
    teacher = run(lambda pol, env, s: rule_teacher(env))
    rng = np.random.default_rng(0)
    rnd = run(lambda pol, env, s: int(rng.choice(np.where(env.valid_mask())[0])))
    return {"RL": rl, "rule_teacher": teacher, "random": rnd}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=8)       # pilot default; full run later
    ap.add_argument("--bc-episodes", type=int, default=800)
    ap.add_argument("--eval-n", type=int, default=400)
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    s_dim = state_dim(K, N_S); n_act = ActionSpace(N_S, M_WAVE).total
    policy = ActiveDiagnosisPolicy(s_dim, n_act)
    print(f"state_dim={s_dim} n_actions={n_act}")
    print(f"[behavior-clone warm-start: {a.bc_episodes} episodes]")
    from backend.models.active_diagnosis_rl import behavior_clone
    behavior_clone(policy, lambda: make_env(int(np.random.randint(1 << 30))), episodes=a.bc_episodes)
    print(f"[PPO: {a.iters} iters]")
    ppo_train(policy, a.iters)
    print(f"[eval on {a.eval_n} held-out patients]")
    res = evaluate(policy, n=a.eval_n)
    print(f"\n{'policy':14s} {'accuracy':>16s} {'mean cost(#actions)':>20s}")
    for k, (acc, se, cost) in res.items():
        print(f"{k:14s} {acc:.3f}±{se:.3f}       {cost:.2f}")
    (OUT / "summary.json").write_text(json.dumps(
        {"iters": a.iters, "results": {k: {"acc": v[0], "se": v[1], "cost": v[2]} for k, v in res.items()}}, indent=2))
    print(f"\nwrote {OUT/'summary.json'}")


if __name__ == "__main__":
    main()
