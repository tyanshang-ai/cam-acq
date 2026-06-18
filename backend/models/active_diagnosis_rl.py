"""
active_diagnosis_rl.py — 创新③：统一主动诊断 RL

把"问诊策略"与"传感器(嗅探)控制"统一到同一个信息增益目标下：
同一个策略决定下一步是【问某症状 / 用某波形去闻 / 重拍舌象 / 结束】。

- 状态 s: 证候后验 p(N_y) + 不确定性 u(1) + 症状状态(N_s) + 预算特征
- 动作 a: ASK_k (N_s) | SNIFF_m (M) | RECAPTURE (1) | STOP (1)
- 奖励 r: α·(u_{t-1}-u_t) − cost(a) ; 终局正确性奖励
- 训练: 规则教师行为克隆冷启动 → PPO/DQN 微调

依赖: torch, numpy。环境用 HGNN + 病历/嗅觉数据拼"虚拟病人"。
本文件给出: 动作空间定义、策略网络、规则教师、环境接口、训练入口(骨架)。
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 动作空间
# ---------------------------------------------------------------------------
class ActionType(IntEnum):
    ASK = 0
    SNIFF = 1
    RECAPTURE = 2
    STOP = 3


@dataclass
class ActionSpace:
    n_symptom: int
    n_waveform: int

    @property
    def n_ask(self): return self.n_symptom
    @property
    def n_sniff(self): return self.n_waveform
    @property
    def total(self): return self.n_ask + self.n_sniff + 2   # +RECAPTURE +STOP

    def decode(self, a: int):
        if a < self.n_ask:
            return ActionType.ASK, a
        a -= self.n_ask
        if a < self.n_sniff:
            return ActionType.SNIFF, a
        a -= self.n_sniff
        return (ActionType.RECAPTURE, 0) if a == 0 else (ActionType.STOP, 0)


# 动作成本（时间/体验），鼓励高效；闻一次比问一句贵
ACTION_COST = {ActionType.ASK: 0.02, ActionType.SNIFF: 0.05,
               ActionType.RECAPTURE: 0.08, ActionType.STOP: 0.0}


# ---------------------------------------------------------------------------
# 状态编码
# ---------------------------------------------------------------------------
def encode_state(p: np.ndarray, u: float, symptom_vec: np.ndarray,
                 n_asked: int, n_sniffed: int, budget: int = 8) -> np.ndarray:
    extra = np.array([u, n_asked / budget, n_sniffed / budget], dtype=np.float32)
    return np.concatenate([p.astype(np.float32), symptom_vec.astype(np.float32), extra])


def state_dim(n_syndrome: int, n_symptom: int) -> int:
    return n_syndrome + n_symptom + 3


# ---------------------------------------------------------------------------
# 策略-价值网络（PPO actor-critic；也可改 DQN）
# ---------------------------------------------------------------------------
class ActiveDiagnosisPolicy(nn.Module):
    def __init__(self, s_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(s_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, s):
        h = self.enc(s)
        return self.actor(h), self.critic(h)

    @torch.no_grad()
    def act(self, s: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> int:
        logits, _ = self.forward(torch.from_numpy(s).float().unsqueeze(0))
        logits = logits.squeeze(0)
        if valid_mask is not None:
            logits[~torch.from_numpy(valid_mask)] = -1e9   # 屏蔽非法动作(如已问过)
        return int(torch.distributions.Categorical(logits=logits).sample())


# ---------------------------------------------------------------------------
# 规则教师（行为克隆冷启动）：选最能降不确定性的动作
# ---------------------------------------------------------------------------
def rule_teacher(env: "DiagnosisEnv") -> int:
    """启发式: 未确诊则优先问"当前最可能证候的未问症状";
    若问诊收益枯竭则换波形嗅探; 置信度够则 STOP。"""
    if env.u < env.stop_threshold and env.n_asked >= 1:
        return env.aspace.n_ask + env.aspace.n_sniff + 1   # STOP
    best = int(np.argmax(env.p))
    for s in env.syndrome_symptoms.get(best, []):
        k = env.symptom_idx.get(s)
        if k is not None and env.asked[k] == 0:
            return k                                       # ASK_k
    # 没有可问症状 → 尝试一个未用过的波形
    for m in range(env.aspace.n_sniff):
        if env.sniffed_wave[m] == 0:
            return env.aspace.n_ask + m                    # SNIFF_m
    return env.aspace.n_ask + env.aspace.n_sniff + 1       # STOP


# ---------------------------------------------------------------------------
# 环境：包裹 HGNN + "虚拟病人"采样器
# ---------------------------------------------------------------------------
class DiagnosisEnv:
    """
    与 TCMHypergraph 联动的 RL 环境。
    需要外部提供:
      - hgnn.infer(tongue_vec, symptom_vec, e_olf) -> {p,u,...}
      - patient: 一个"虚拟病人"，能回答 ask(symptom)->bool、提供 odor(waveform)->e_olf、真值证候
    """
    def __init__(self, hgnn, patient, aspace: ActionSpace,
                 symptom_list: List[str], syndrome_symptoms: dict,
                 budget: int = 8, stop_threshold: float = 0.25, alpha: float = 5.0):
        self.hgnn = hgnn
        self.patient = patient
        self.aspace = aspace
        self.symptom_list = symptom_list
        self.symptom_idx = {s: i for i, s in enumerate(symptom_list)}
        self.syndrome_symptoms = syndrome_symptoms   # {证候idx: [症状名,...]}
        self.budget = budget
        self.stop_threshold = stop_threshold
        self.alpha = alpha
        self.reset()

    def reset(self):
        self.symptom_vec = np.zeros(self.aspace.n_symptom, dtype=np.float32)
        self.asked = np.zeros(self.aspace.n_symptom, dtype=np.int8)
        self.sniffed_wave = np.zeros(self.aspace.n_sniff, dtype=np.int8)
        self.tongue_vec = self.patient.tongue_vec()
        self.e_olf = self.patient.odor(0)            # 初始嗅探
        self.n_asked = self.n_sniffed = 0
        self._infer()
        return self._state()

    def _infer(self):
        import torch
        out = self.hgnn.infer(torch.tensor(self.tongue_vec),
                              torch.tensor(self.symptom_vec),
                              torch.tensor(self.e_olf).float().view(1, -1))
        self.p, self.u = out["p"], out["u"]

    def _state(self):
        return encode_state(self.p, self.u, self.symptom_vec,
                            self.n_asked, self.n_sniffed, self.budget)

    def valid_mask(self):
        mask = np.ones(self.aspace.total, dtype=bool)
        mask[:self.aspace.n_ask] = self.asked == 0          # 已问的不能再问
        return mask

    def step(self, a: int):
        u_prev = self.u
        atype, idx = self.aspace.decode(a)
        done = False
        if atype == ActionType.ASK:
            yes = self.patient.ask(self.symptom_list[idx])
            self.symptom_vec[idx] = 1.0 if yes else -1.0
            self.asked[idx] = 1
            self.n_asked += 1
        elif atype == ActionType.SNIFF:
            self.e_olf = self.patient.odor(idx)
            self.sniffed_wave[idx] = 1
            self.n_sniffed += 1
        elif atype == ActionType.RECAPTURE:
            self.tongue_vec = self.patient.tongue_vec(recapture=True)
        elif atype == ActionType.STOP:
            done = True

        if not done:
            self._infer()
        info_gain = self.alpha * (u_prev - self.u)
        reward = info_gain - ACTION_COST[atype]
        if done:
            correct = int(np.argmax(self.p)) == self.patient.true_syndrome
            reward += 2.0 if correct else -2.0
        if self.n_asked + self.n_sniffed >= self.budget:
            done = True
        return self._state(), reward, done, {"p": self.p, "u": self.u}


# ---------------------------------------------------------------------------
# 训练入口（骨架）
# ---------------------------------------------------------------------------
def behavior_clone(policy, env_factory: Callable[[], DiagnosisEnv],
                   episodes: int = 2000, lr: float = 1e-3):
    """用规则教师生成 (s, a) 监督预训练策略，缓解样本少。"""
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    for ep in range(episodes):
        env = env_factory()
        s = env.reset()
        done = False
        while not done:
            a_teacher = rule_teacher(env)
            logits, _ = policy(torch.from_numpy(s).float().unsqueeze(0))
            loss = F.cross_entropy(logits, torch.tensor([a_teacher]))
            opt.zero_grad(); loss.backward(); opt.step()
            s, _, done, _ = env.step(a_teacher)
    return policy


def ppo_finetune(policy, env_factory, iters: int = 500):
    """PPO 微调骨架: 采样轨迹 → 计算优势 → 截断目标更新。
    （此处留接口；可接 stable-baselines3 或自实现 GAE-PPO。）"""
    raise NotImplementedError("接入 PPO: 用 env_factory 生成环境, 标准 GAE-PPO 循环。")


if __name__ == "__main__":
    print("ActionSpace 自检：")
    asp = ActionSpace(n_symptom=10, n_waveform=4)
    print("total actions =", asp.total)
    for a in [0, 9, 10, 13, 14, 15]:
        print(a, "->", asp.decode(a))
