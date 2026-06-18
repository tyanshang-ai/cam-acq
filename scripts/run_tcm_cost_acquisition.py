#!/usr/bin/env python3
"""
run_tcm_cost_acquisition.py

望闻问切成本感知主动采集实验台（受控虚拟病人，纯 NumPy）。

目的不是伪装成真实临床准确率，而是把大赛系统的核心创新做成可复现机制：
系统不是一次性采完舌象/问诊/闻诊/切诊，而是在预算约束下决定下一步采什么。

动作空间：
  - LOOK_TONGUE: 望舌，拍摄/识别舌象，成本中等。
  - ASK_i: 问第 i 个症状，成本低但单次信息有限。
  - SNIFF_w: 主动闻诊，选择第 w 个温度调制波形，成本较高。
  - PALPATE: 切诊/脉象采集，成本中等。

策略：
  - random: 随机采集合法动作。
  - cheap_first: 固定流程，先望舌，再按全局症状信息量问诊，最后切/闻。
  - tcm_stage: 中医流程约束，望舌 -> 问诊降不确定性 -> 不足再切/闻。
  - uncertainty_greedy: 信息增益/成本 最大化。
  - oracle_gain: 偷看真实病人后的上限，只用于判断空间，不作为方法。

输出：
  results/tcm_cost_acquisition/ 下的明细表、汇总表、AUBC/成本效率表、图。
"""
from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results" / "tcm_cost_acquisition"
EPS = 1e-9

# Action costs (configurable for mechanism cost-robustness checks; defaults
# are the controlled-mechanism values used in the main results).
COST = {"tongue": 0.13, "pulse": 0.18, "ask": 0.045, "sniff": 0.22}


@dataclass(frozen=True)
class Action:
    kind: str
    idx: int
    cost: float

    @property
    def name(self) -> str:
        if self.kind == "ask":
            return f"ASK_{self.idx}"
        if self.kind == "sniff":
            return f"SNIFF_{self.idx}"
        return self.kind.upper()


class TCMCostKnowledge:
    def __init__(self, seed: int = 0, olfaction_reliability: Dict[int, float] | None = None):
        rng = np.random.default_rng(seed)
        self.syndromes = [
            "脾胃湿热", "肝郁脾虚", "肾阳虚", "心脾两虚",
            "阴虚火旺", "气滞血瘀", "痰湿内阻", "肺气虚",
        ]
        self.symptoms = [
            "口干", "口苦", "纳差", "腹胀", "便溏", "失眠",
            "心悸", "乏力", "畏寒", "腰膝酸软", "胸闷", "咳嗽",
            "痰多", "头晕", "易怒", "胁痛", "盗汗", "潮热",
            "舌苔腻感", "小便黄", "气短", "面色少华", "疼痛固定", "食后困倦",
        ]
        self.tongues = ["淡白舌", "红舌", "紫暗舌", "胖大舌", "黄腻苔", "白腻苔"]
        self.pulses = ["弦脉", "滑脉", "细脉", "沉迟脉", "数脉", "弱脉"]
        self.K = len(self.syndromes)
        self.n_symptom = len(self.symptoms)
        self.n_tongue = len(self.tongues)
        self.n_pulse = len(self.pulses)
        self.d_olf = 7
        self.n_wave = 4
        self.olf_sigma = 0.95
        self.symptom_reliability = 0.78

        self.P_symp = np.full((self.n_symptom, self.K), 0.22)
        for i in range(self.n_symptom):
            typical = rng.choice(self.K, size=rng.integers(2, 4), replace=False)
            self.P_symp[i, typical] = rng.uniform(0.52, 0.78, size=len(typical))
        self.P_symp += rng.normal(0, 0.03, size=self.P_symp.shape)
        self.P_symp = np.clip(self.P_symp, 0.08, 0.84)

        self.P_tongue = np.full((self.n_tongue, self.K), 0.06)
        shared_tongue = np.array([4, 3, 2, 0, 1, 2, 5, 0])
        for y, t in enumerate(shared_tongue):
            self.P_tongue[t, y] = 0.66
            self.P_tongue[(t + 1) % self.n_tongue, y] = 0.18
        self.P_tongue /= self.P_tongue.sum(axis=0, keepdims=True)

        self.P_pulse = np.full((self.n_pulse, self.K), 0.07)
        shared_pulse = np.array([1, 0, 3, 5, 4, 0, 1, 5])
        for y, p in enumerate(shared_pulse):
            self.P_pulse[p, y] = 0.62
            self.P_pulse[(p + 2) % self.n_pulse, y] = 0.20
        self.P_pulse /= self.P_pulse.sum(axis=0, keepdims=True)

        self.olf_signature = rng.normal(0, 1, size=(self.K, self.d_olf))
        self.wave_sensitivity = np.zeros((self.n_wave, self.d_olf))
        self.wave_sensitivity[0] = 0.18
        for w in range(1, self.n_wave):
            dims = rng.choice(self.d_olf, size=3, replace=False)
            self.wave_sensitivity[w, dims] = rng.uniform(0.7, 1.1, size=3)
        if olfaction_reliability:
            self.apply_olfaction_reliability(olfaction_reliability)

    def apply_olfaction_reliability(self, reliability: Dict[int, float]) -> None:
        """Scale each sniff waveform by external prototype reliability.

        The external reliability is expected to be a 0-1 score such as macro-F1
        from scripts/evaluate_odor_waveforms.py. This keeps the controlled TCM
        mechanism but lets real electronic-nose validation alter how informative
        each SNIFF_w action is.
        """
        for w, score in reliability.items():
            if w < 0 or w >= self.n_wave:
                continue
            score = float(np.clip(score, 0.0, 1.0))
            self.wave_sensitivity[w] *= 0.15 + 1.15 * score

    def all_actions(self) -> List[Action]:
        actions = [Action("tongue", 0, COST["tongue"]), Action("pulse", 0, COST["pulse"])]
        actions += [Action("ask", i, COST["ask"]) for i in range(self.n_symptom)]
        actions += [Action("sniff", w, COST["sniff"]) for w in range(self.n_wave)]
        return actions

    @property
    def full_cost(self) -> float:
        return float(sum(a.cost for a in self.all_actions()))

    def loglik_symptom(self, i: int, val: int, y: int) -> float:
        p = self.symptom_obs_prob(i, y)
        return float(np.log((p if val == 1 else 1 - p) + EPS))

    def symptom_obs_prob(self, i: int, y: int) -> float:
        p_true = self.P_symp[i, y]
        r = self.symptom_reliability
        return float(r * p_true + (1.0 - r) * (1.0 - p_true))

    def loglik_tongue(self, t: int, y: int) -> float:
        return float(np.log(self.P_tongue[t, y] + EPS))

    def loglik_pulse(self, p: int, y: int) -> float:
        return float(np.log(self.P_pulse[p, y] + EPS))

    def olf_mean(self, y: int, w: int) -> np.ndarray:
        return self.wave_sensitivity[w] * self.olf_signature[y]

    def loglik_olf(self, odor: np.ndarray, w: int, y: int) -> float:
        mu = self.olf_mean(y, w)
        return float(-0.5 * np.sum((odor - mu) ** 2) / (self.olf_sigma ** 2))


class VirtualPatient:
    def __init__(self, kb: TCMCostKnowledge, rng: np.random.Generator):
        self.kb = kb
        self.rng = rng
        self.y = int(rng.integers(kb.K))
        self.tongue = int(rng.choice(kb.n_tongue, p=kb.P_tongue[:, self.y]))
        self.pulse = int(rng.choice(kb.n_pulse, p=kb.P_pulse[:, self.y]))
        self._symptoms: Dict[int, int] = {}
        self._odor: Dict[int, np.ndarray] = {}

    def ask(self, i: int) -> int:
        if i not in self._symptoms:
            present = self.rng.random() < self.kb.P_symp[i, self.y]
            if self.rng.random() > self.kb.symptom_reliability:
                present = not present
            self._symptoms[i] = int(present)
        return self._symptoms[i]

    def sniff(self, w: int) -> np.ndarray:
        if w not in self._odor:
            mu = self.kb.olf_mean(self.y, w)
            self._odor[w] = mu + self.rng.normal(0, self.kb.olf_sigma, size=self.kb.d_olf)
        return self._odor[w]


class DiagnosticState:
    def __init__(self, kb: TCMCostKnowledge):
        self.kb = kb
        self.logpost = np.log(np.full(kb.K, 1.0 / kb.K))
        self.seen_tongue = False
        self.seen_pulse = False
        self.asked = np.zeros(kb.n_symptom, dtype=bool)
        self.sniffed = np.zeros(kb.n_wave, dtype=bool)

    @property
    def posterior(self) -> np.ndarray:
        z = self.logpost - self.logpost.max()
        p = np.exp(z)
        return p / p.sum()

    @property
    def entropy(self) -> float:
        p = self.posterior
        return float(-(p * np.log(p + EPS)).sum() / np.log(self.kb.K))

    def predict(self) -> int:
        return int(np.argmax(self.posterior))

    def valid_actions(self) -> List[Action]:
        out = []
        if not self.seen_tongue:
            out.append(Action("tongue", 0, COST["tongue"]))
        if not self.seen_pulse:
            out.append(Action("pulse", 0, COST["pulse"]))
        out.extend(Action("ask", i, COST["ask"]) for i in range(self.kb.n_symptom) if not self.asked[i])
        out.extend(Action("sniff", w, COST["sniff"]) for w in range(self.kb.n_wave) if not self.sniffed[w])
        return out

    def apply(self, action: Action, patient: VirtualPatient) -> None:
        kb = self.kb
        if action.kind == "tongue":
            for y in range(kb.K):
                self.logpost[y] += kb.loglik_tongue(patient.tongue, y)
            self.seen_tongue = True
        elif action.kind == "pulse":
            for y in range(kb.K):
                self.logpost[y] += kb.loglik_pulse(patient.pulse, y)
            self.seen_pulse = True
        elif action.kind == "ask":
            val = patient.ask(action.idx)
            for y in range(kb.K):
                self.logpost[y] += kb.loglik_symptom(action.idx, val, y)
            self.asked[action.idx] = True
        elif action.kind == "sniff":
            odor = patient.sniff(action.idx)
            for y in range(kb.K):
                self.logpost[y] += kb.loglik_olf(odor, action.idx, y)
            self.sniffed[action.idx] = True
        else:
            raise ValueError(f"Unknown action kind: {action.kind}")


def entropy_from_logpost(logpost: np.ndarray) -> float:
    z = logpost - logpost.max()
    p = np.exp(z)
    p /= p.sum()
    return float(-(p * np.log(p + EPS)).sum() / np.log(len(p)))


def expected_entropy(state: DiagnosticState, action: Action,
                     rng: np.random.Generator, mc: int = 10) -> float:
    kb = state.kb
    post = state.posterior
    if action.kind == "tongue":
        total = 0.0
        for t in range(kb.n_tongue):
            p_val = float(np.sum(post * kb.P_tongue[t, :]))
            lp = state.logpost + np.array([kb.loglik_tongue(t, y) for y in range(kb.K)])
            total += p_val * entropy_from_logpost(lp)
        return total
    if action.kind == "pulse":
        total = 0.0
        for p in range(kb.n_pulse):
            p_val = float(np.sum(post * kb.P_pulse[p, :]))
            lp = state.logpost + np.array([kb.loglik_pulse(p, y) for y in range(kb.K)])
            total += p_val * entropy_from_logpost(lp)
        return total
    if action.kind == "ask":
        total = 0.0
        i = action.idx
        p_obs = np.array([kb.symptom_obs_prob(i, y) for y in range(kb.K)])
        for val in (0, 1):
            probs = p_obs if val == 1 else 1 - p_obs
            p_val = float(np.sum(post * probs))
            lp = state.logpost + np.array([kb.loglik_symptom(i, val, y) for y in range(kb.K)])
            total += p_val * entropy_from_logpost(lp)
        return total
    if action.kind == "sniff":
        total = 0.0
        for _ in range(mc):
            y_sample = int(rng.choice(kb.K, p=post))
            odor = kb.olf_mean(y_sample, action.idx)
            odor = odor + rng.normal(0, kb.olf_sigma, size=kb.d_olf)
            lp = state.logpost + np.array([kb.loglik_olf(odor, action.idx, y) for y in range(kb.K)])
            total += entropy_from_logpost(lp)
        return total / mc
    raise ValueError(action.kind)


def maxpost_from_logpost(logpost: np.ndarray) -> float:
    z = logpost - logpost.max()
    p = np.exp(z)
    p /= p.sum()
    return float(p.max())


def expected_maxpost(state: DiagnosticState, action: Action,
                     rng: np.random.Generator, mc: int = 10) -> float:
    """Expected max-posterior (confidence) after taking ``action``.

    Mirrors :func:`expected_entropy` but tracks the probability of the most
    likely syndrome instead of entropy. Used by decision-theoretic / cost-
    sensitive value-of-information baselines that minimize expected Bayes risk.
    """
    kb = state.kb
    post = state.posterior
    if action.kind == "tongue":
        total = 0.0
        for t in range(kb.n_tongue):
            p_val = float(np.sum(post * kb.P_tongue[t, :]))
            lp = state.logpost + np.array([kb.loglik_tongue(t, y) for y in range(kb.K)])
            total += p_val * maxpost_from_logpost(lp)
        return total
    if action.kind == "pulse":
        total = 0.0
        for p in range(kb.n_pulse):
            p_val = float(np.sum(post * kb.P_pulse[p, :]))
            lp = state.logpost + np.array([kb.loglik_pulse(p, y) for y in range(kb.K)])
            total += p_val * maxpost_from_logpost(lp)
        return total
    if action.kind == "ask":
        total = 0.0
        i = action.idx
        p_obs = np.array([kb.symptom_obs_prob(i, y) for y in range(kb.K)])
        for val in (0, 1):
            probs = p_obs if val == 1 else 1 - p_obs
            p_val = float(np.sum(post * probs))
            lp = state.logpost + np.array([kb.loglik_symptom(i, val, y) for y in range(kb.K)])
            total += p_val * maxpost_from_logpost(lp)
        return total
    if action.kind == "sniff":
        total = 0.0
        for _ in range(mc):
            y_sample = int(rng.choice(kb.K, p=post))
            odor = kb.olf_mean(y_sample, action.idx)
            odor = odor + rng.normal(0, kb.olf_sigma, size=kb.d_olf)
            lp = state.logpost + np.array([kb.loglik_olf(odor, action.idx, y) for y in range(kb.K)])
            total += maxpost_from_logpost(lp)
        return total / mc
    raise ValueError(action.kind)


def actual_entropy_after(state: DiagnosticState, action: Action, patient: VirtualPatient) -> float:
    shadow = DiagnosticState(state.kb)
    shadow.logpost = state.logpost.copy()
    shadow.seen_tongue = state.seen_tongue
    shadow.seen_pulse = state.seen_pulse
    shadow.asked = state.asked.copy()
    shadow.sniffed = state.sniffed.copy()
    shadow.apply(action, patient)
    return shadow.entropy


def actual_true_posterior_after(state: DiagnosticState, action: Action,
                                patient: VirtualPatient) -> float:
    shadow = DiagnosticState(state.kb)
    shadow.logpost = state.logpost.copy()
    shadow.seen_tongue = state.seen_tongue
    shadow.seen_pulse = state.seen_pulse
    shadow.asked = state.asked.copy()
    shadow.sniffed = state.sniffed.copy()
    shadow.apply(action, patient)
    return float(shadow.posterior[patient.y])


def global_symptom_order(kb: TCMCostKnowledge) -> List[int]:
    prior = np.full(kb.K, 1 / kb.K)
    scores = []
    for i in range(kb.n_symptom):
        p_yes = float(np.sum(prior * kb.P_symp[i, :]))
        h_before = np.log(kb.K)
        h_after = 0.0
        for val in (0, 1):
            p_obs = np.array([kb.symptom_obs_prob(i, y) for y in range(kb.K)])
            probs = p_obs if val == 1 else 1 - p_obs
            p_val = p_yes if val == 1 else 1 - p_yes
            q = prior * probs
            q /= q.sum()
            h_after += p_val * (-(q * np.log(q + EPS)).sum())
        scores.append((h_before - h_after, i))
    return [i for _, i in sorted(scores, reverse=True)]


def choose_action(policy: str, state: DiagnosticState, patient: VirtualPatient,
                  budget_left: float, rng: np.random.Generator,
                  symptom_order: Sequence[int],
                  disabled_actions: set[str] | None = None,
                  allowed_sniff_waves: set[int] | None = None) -> Action | None:
    disabled_actions = disabled_actions or set()
    valid = [
        a for a in state.valid_actions()
        if a.cost <= budget_left + 1e-12 and a.kind not in disabled_actions
    ]
    if allowed_sniff_waves is not None:
        valid = [
            a for a in valid
            if a.kind != "sniff" or a.idx in allowed_sniff_waves
        ]
    if not valid:
        return None
    if policy == "random":
        return valid[int(rng.integers(len(valid)))]
    if policy == "cheap_first":
        if not state.seen_tongue and Action("tongue", 0, COST["tongue"]) in valid:
            return Action("tongue", 0, COST["tongue"])
        for i in symptom_order:
            a = Action("ask", i, COST["ask"])
            if (not state.asked[i]) and a in valid:
                return a
        if not state.seen_pulse and Action("pulse", 0, COST["pulse"]) in valid:
            return Action("pulse", 0, COST["pulse"])
        sniff = [a for a in valid if a.kind == "sniff"]
        return sniff[0] if sniff else None
    if policy == "tcm_stage":
        if not state.seen_tongue and Action("tongue", 0, COST["tongue"]) in valid:
            return Action("tongue", 0, COST["tongue"])
        if state.entropy > 0.50:
            ask_valid = [a for a in valid if a.kind == "ask"]
            if ask_valid:
                return min(ask_valid, key=lambda a: expected_entropy(state, a, rng))
        if state.entropy > 0.28 and (not state.seen_pulse) and Action("pulse", 0, COST["pulse"]) in valid:
            return Action("pulse", 0, COST["pulse"])
        if state.entropy > 0.16:
            sniff_valid = [a for a in valid if a.kind == "sniff"]
            if sniff_valid:
                return min(sniff_valid, key=lambda a: expected_entropy(state, a, rng))
        ask_valid = [a for a in valid if a.kind == "ask"]
        if ask_valid:
            return min(ask_valid, key=lambda a: expected_entropy(state, a, rng))
        return valid[0]
    if policy == "uncertainty_greedy":
        before = state.entropy
        return max(
            valid,
            key=lambda a: (before - expected_entropy(state, a, rng)) / a.cost,
        )
    if policy == "info_greedy":
        # EDDI / GSMRL-style information-reward acquisition: maximize expected
        # entropy reduction WITHOUT dividing by cost. Isolates the effect of
        # CAM-Acq's cost-awareness against a cost-agnostic AFA baseline.
        before = state.entropy
        return max(valid, key=lambda a: before - expected_entropy(state, a, rng))
    if policy == "voi_utility":
        # Decision-theoretic / cost-sensitive value of information: maximize the
        # expected reduction in Bayes risk (1 - max posterior) per unit cost.
        before = float(state.posterior.max())
        return max(
            valid,
            key=lambda a: (expected_maxpost(state, a, rng) - before) / a.cost,
        )
    if policy == "oracle_gain":
        before = float(state.posterior[patient.y])
        scored = [
            ((actual_true_posterior_after(state, a, patient) - before) / a.cost, a)
            for a in valid
        ]
        best_gain, best_action = max(scored, key=lambda x: x[0])
        return best_action if best_gain > 1e-9 else None
    raise ValueError(f"Unknown policy: {policy}")


def run_patient(kb: TCMCostKnowledge, patient: VirtualPatient, policy: str,
                budget: float, rng: np.random.Generator,
                symptom_order: Sequence[int],
                disabled_actions: set[str] | None = None,
                allowed_sniff_waves: set[int] | None = None) -> Dict[str, float]:
    state = DiagnosticState(kb)
    spent = 0.0
    counts = {"tongue": 0, "ask": 0, "sniff": 0, "pulse": 0}
    while True:
        if policy != "oracle_gain" and state.entropy < 0.08 and spent > 0:
            break
        action = choose_action(
            policy, state, patient, budget - spent, rng, symptom_order,
            disabled_actions=disabled_actions,
            allowed_sniff_waves=allowed_sniff_waves,
        )
        if action is None:
            break
        state.apply(action, patient)
        spent += action.cost
        counts[action.kind] += 1
    pred = state.predict()
    return {
        "correct": float(pred == patient.y),
        "final_entropy": state.entropy,
        "spent": spent,
        "n_tongue": counts["tongue"],
        "n_ask": counts["ask"],
        "n_sniff": counts["sniff"],
        "n_pulse": counts["pulse"],
    }


def parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def load_olfaction_reliability(path: str) -> Dict[int, float]:
    if not path:
        return {}
    df = pd.read_csv(path)
    if "waveform_id" not in df.columns:
        raise ValueError("Olfaction reliability CSV must contain waveform_id.")
    score_col = None
    for candidate in ("macro_f1", "accuracy", "reliability"):
        if candidate in df.columns:
            score_col = candidate
            break
    if score_col is None:
        raise ValueError("Olfaction reliability CSV must contain macro_f1, accuracy, or reliability.")
    return {
        int(row["waveform_id"]): float(row[score_col])
        for _, row in df.iterrows()
    }


def curve_auc(g: pd.DataFrame, metric: str, x_col: str = "budget_frac") -> float:
    h = g.sort_values(x_col)
    x = h[x_col].to_numpy()
    y = h[metric].to_numpy()
    if len(np.unique(x)) < 2:
        return float("nan")
    return float(np.trapezoid(y, x) / (x.max() - x.min()))


def first_cost_at_threshold(g: pd.DataFrame, threshold: float) -> float:
    h = g.sort_values("cost_norm_mean")
    hit = h[h["acc_mean"] >= threshold]
    if hit.empty:
        return float("nan")
    return float(hit.iloc[0]["cost_norm_mean"])


def write_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: List[Dict[str, float]], out_dir: Path) -> None:
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "tab_TCM_cost_acquisition_results_latest.csv", index=False)
    summary = (
        df.groupby(["seed", "policy", "budget_frac"], as_index=False)
        .agg(
            acc=("correct", "mean"),
            entropy=("final_entropy", "mean"),
            cost_norm=("cost_norm", "mean"),
            n_ask=("n_ask", "mean"),
            n_sniff=("n_sniff", "mean"),
            n_tongue=("n_tongue", "mean"),
            n_pulse=("n_pulse", "mean"),
        )
    )
    summary_all = (
        summary.groupby(["policy", "budget_frac"], as_index=False)
        .agg(
            cost_norm_mean=("cost_norm", "mean"),
            acc_mean=("acc", "mean"),
            acc_std=("acc", "std"),
            entropy_mean=("entropy", "mean"),
            entropy_std=("entropy", "std"),
            ask_mean=("n_ask", "mean"),
            sniff_mean=("n_sniff", "mean"),
            tongue_mean=("n_tongue", "mean"),
            pulse_mean=("n_pulse", "mean"),
            n_runs=("seed", "nunique"),
        )
    )
    summary_all.to_csv(out_dir / "tab_TCM_cost_acquisition_summary_latest.csv", index=False)

    full_acc = (
        summary_all[
            summary_all["policy"].eq("uncertainty_greedy")
            & summary_all["budget_frac"].eq(summary_all["budget_frac"].max())
        ]["acc_mean"].iloc[0]
    )
    eff_rows = []
    for (seed, policy), g in summary.groupby(["seed", "policy"]):
        eff_rows.append({
            "seed": seed,
            "policy": policy,
            "aubc_acc": curve_auc(g.rename(columns={"acc": "acc_mean"}), "acc_mean"),
            "aubc_low_entropy": curve_auc(
                g.assign(low_entropy=1 - g["entropy"]),
                "low_entropy",
            ),
        })
    eff = pd.DataFrame(eff_rows)
    eff_summary = (
        eff.groupby("policy", as_index=False)
        .agg(
            aubc_acc_mean=("aubc_acc", "mean"),
            aubc_acc_std=("aubc_acc", "std"),
            aubc_low_entropy_mean=("aubc_low_entropy", "mean"),
            aubc_low_entropy_std=("aubc_low_entropy", "std"),
            n_runs=("seed", "nunique"),
        )
    )
    cost95_rows = []
    for policy, g in summary_all.groupby("policy"):
        cost95_rows.append({
            "policy": policy,
            "cost_to_95_uncertainty_full_acc": first_cost_at_threshold(g, 0.95 * full_acc),
        })
    eff_summary = eff_summary.merge(pd.DataFrame(cost95_rows), on="policy", how="left")
    eff_summary.to_csv(out_dir / "tab_TCM_cost_acquisition_efficiency_latest.csv", index=False)

    paired = []
    for baseline in ["random", "cheap_first", "tcm_stage", "info_greedy", "voi_utility"]:
        if baseline not in set(eff["policy"]):
            continue
        a = eff[eff["policy"].eq("uncertainty_greedy")].set_index("seed")
        b = eff[eff["policy"].eq(baseline)].set_index("seed")
        common = sorted(set(a.index) & set(b.index))
        if len(common) < 2:
            continue
        for metric in ["aubc_acc", "aubc_low_entropy"]:
            av = a.loc[common, metric].to_numpy()
            bv = b.loc[common, metric].to_numpy()
            diff = av - bv
            paired.append({
                "policy_a": "uncertainty_greedy",
                "policy_b": baseline,
                "metric": metric,
                "n": len(common),
                "mean_a": float(av.mean()),
                "mean_b": float(bv.mean()),
                "mean_diff": float(diff.mean()),
                "paired_t_p": float(stats.ttest_rel(av, bv).pvalue),
                "wilcoxon_p": float(stats.wilcoxon(diff).pvalue) if np.any(np.abs(diff) > 1e-12) else 1.0,
            })
    pd.DataFrame(paired).to_csv(out_dir / "tab_TCM_cost_acquisition_paired_latest.csv", index=False)

    plot_curves(summary_all, out_dir)
    print(summary_all.round(4).to_string(index=False))
    print("\nEfficiency:")
    print(eff_summary.round(4).to_string(index=False))
    if paired:
        print("\nPaired uncertainty_greedy comparisons:")
        print(pd.DataFrame(paired).round(4).to_string(index=False))


def plot_curves(summary: pd.DataFrame, out_dir: Path) -> None:
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    order = ["random", "cheap_first", "tcm_stage", "info_greedy", "voi_utility",
             "uncertainty_greedy", "oracle_gain"]
    colors = {
        "random": "#8c8c8c",
        "cheap_first": "#4c72b0",
        "tcm_stage": "#55a868",
        "info_greedy": "#dd8452",
        "voi_utility": "#937860",
        "uncertainty_greedy": "#c44e52",
        "oracle_gain": "#8172b3",
    }
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for policy in order:
        g = summary[summary["policy"].eq(policy)].sort_values("cost_norm_mean")
        if g.empty:
            continue
        ax.errorbar(
            g["cost_norm_mean"], g["acc_mean"], yerr=g["acc_std"],
            marker="o", capsize=3, label=policy, color=colors.get(policy),
        )
    ax.set_xlabel("Normalized acquisition cost")
    ax.set_ylabel("Syndrome accuracy")
    ax.set_title("TCM cost-aware active acquisition")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_TCM_cost_acquisition_accuracy.pdf")
    fig.savefig(out_dir / "fig_TCM_cost_acquisition_accuracy.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for policy in order:
        g = summary[summary["policy"].eq(policy)].sort_values("cost_norm_mean")
        if g.empty:
            continue
        ax.errorbar(
            g["cost_norm_mean"], g["entropy_mean"], yerr=g["entropy_std"],
            marker="o", capsize=3, label=policy, color=colors.get(policy),
        )
    ax.set_xlabel("Normalized acquisition cost")
    ax.set_ylabel("Final normalized uncertainty")
    ax.set_title("Uncertainty after Wang-Wen-Wen-Qie acquisition")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_TCM_cost_acquisition_entropy.pdf")
    fig.savefig(out_dir / "fig_TCM_cost_acquisition_entropy.png", dpi=300)
    plt.close(fig)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(RESULTS))
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--n-patients", type=int, default=600)
    parser.add_argument("--costs", default="", help="Override action costs, e.g. tongue:0.13,pulse:0.18,ask:0.045,sniff:0.22")
    parser.add_argument("--budgets", default="0,0.1,0.2,0.35,0.5,0.75,1.0")
    parser.add_argument(
        "--policies",
        default="random,cheap_first,tcm_stage,uncertainty_greedy,oracle_gain",
    )
    parser.add_argument(
        "--disable-actions",
        default="",
        help="Comma-separated action kinds to remove, e.g. sniff,pulse,tongue.",
    )
    parser.add_argument(
        "--allowed-sniff-waves",
        default="",
        help="Comma-separated sniff wave ids to keep, e.g. 0 or 1,2. Empty keeps all waves.",
    )
    parser.add_argument(
        "--olfaction-reliability-csv",
        default="",
        help="CSV exported by evaluate_odor_waveforms.py; uses waveform macro-F1/accuracy to scale SNIFF_w informativeness.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.costs.strip():
        for part in args.costs.split(","):
            k, v = part.split(":"); COST[k.strip()] = float(v)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    budgets = parse_float_list(args.budgets)
    seeds = parse_int_list(args.seeds)
    policies = [x.strip() for x in args.policies.split(",") if x.strip()]
    olfaction_reliability = load_olfaction_reliability(args.olfaction_reliability_csv)
    disabled_actions = {x.strip() for x in args.disable_actions.split(",") if x.strip()}
    invalid_disabled = disabled_actions - {"tongue", "ask", "sniff", "pulse"}
    if invalid_disabled:
        raise ValueError(f"Unknown disabled actions: {sorted(invalid_disabled)}")
    allowed_sniff_waves = None
    if args.allowed_sniff_waves.strip():
        allowed_sniff_waves = set(parse_int_list(args.allowed_sniff_waves))
        invalid_waves = {w for w in allowed_sniff_waves if w < 0 or w >= 4}
        if invalid_waves:
            raise ValueError(f"Unknown sniff waves: {sorted(invalid_waves)}")
    scenario_parts = []
    if disabled_actions:
        scenario_parts.append("no_" + "_".join(sorted(disabled_actions)))
    if allowed_sniff_waves is not None:
        wave_part = "_".join(str(w) for w in sorted(allowed_sniff_waves))
        scenario_parts.append(f"sniff_waves_{wave_part}")
    if olfaction_reliability:
        scenario_parts.append("external_olfaction")
    scenario = "full" if not scenario_parts else "__".join(scenario_parts)

    rows: List[Dict[str, float]] = []
    for seed in seeds:
        kb = TCMCostKnowledge(seed=seed, olfaction_reliability=olfaction_reliability)
        symptom_order = global_symptom_order(kb)
        full_cost = kb.full_cost
        for budget_frac in budgets:
            budget = budget_frac * full_cost
            for policy in policies:
                rng = np.random.default_rng(10_000 + seed * 997 + int(budget_frac * 1000))
                for patient_id in range(args.n_patients):
                    patient = VirtualPatient(kb, rng)
                    m = run_patient(
                        kb, patient, policy, budget, rng, symptom_order,
                        disabled_actions=disabled_actions,
                        allowed_sniff_waves=allowed_sniff_waves,
                    )
                    rows.append({
                        "seed": seed,
                        "scenario": scenario,
                        "patient_id": patient_id,
                        "policy": policy,
                        "budget_frac": budget_frac,
                        "budget_abs": budget,
                        "cost_norm": m["spent"] / full_cost,
                        "correct": m["correct"],
                        "final_entropy": m["final_entropy"],
                        "n_tongue": m["n_tongue"],
                        "n_ask": m["n_ask"],
                        "n_sniff": m["n_sniff"],
                        "n_pulse": m["n_pulse"],
                    })
    summarize(rows, out_dir)
    print(f"Wrote outputs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
