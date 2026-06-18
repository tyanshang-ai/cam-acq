"""
tcm_hypergraph.py — 创新②：跨模态中医辨证超图（真 HGNN）

替换原 train_hypergraph_enhancer.py 里"名不副实"的像素自编码器，以及
rl_symptom_confirmation.py 里 _map_symptoms_to_syndromes / _calculate_confidence 的启发式。

节点: 舌象属性 / 症状 / 气味 / 证候(可学习)
超边: 证候超边(来自知识映射 json) —— 连接 证候 ↔ 典型症状+典型舌象+气味
推理: HGNN 卷积 → 证候后验 p(syndrome) + 不确定性 u(MC-Dropout)

依赖: torch, numpy
说明: build_incidence_from_mappings 从你已有的 json 映射构建关联矩阵 H。
"""
from __future__ import annotations
import json
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1) 关联矩阵构建：从知识映射 json → H
# ---------------------------------------------------------------------------
class TCMGraphSpec:
    """
    汇总节点索引与超边(关联矩阵 H)。
    节点顺序: [舌象(N_t)] [症状(N_s)] [气味(N_o)] [证候(N_y)]
    每个证候对应一条超边，连接它的典型症状/舌象/气味成员。
    """
    def __init__(self, tongue_classes: List[str], symptoms: List[str],
                 syndromes: List[str], n_olfaction: int = 1):
        self.tongue = tongue_classes
        self.symptoms = symptoms
        self.syndromes = syndromes
        self.n_olf = n_olfaction

        self.N_t, self.N_s = len(tongue_classes), len(symptoms)
        self.N_o, self.N_y = n_olfaction, len(syndromes)
        self.N = self.N_t + self.N_s + self.N_o + self.N_y

        # 节点切片
        self.sl_tongue = slice(0, self.N_t)
        self.sl_symp   = slice(self.N_t, self.N_t + self.N_s)
        self.sl_olf    = slice(self.N_t + self.N_s, self.N_t + self.N_s + self.N_o)
        self.sl_syn    = slice(self.N - self.N_y, self.N)

        self.symp_idx = {s: i for i, s in enumerate(symptoms)}
        self.tongue_idx = {s: i for i, s in enumerate(tongue_classes)}
        self.syn_idx = {s: i for i, s in enumerate(syndromes)}

    def syndrome_node(self, j: int) -> int:
        return self.sl_syn.start + j

    def build_incidence(self,
                        symptom_to_syndrome: Dict[str, List[str]],
                        tongue_syndrome: Optional[Dict] = None) -> np.ndarray:
        """
        返回 H: (N, E)，E = N_y 条证候超边。
        - symptom_to_syndrome: {证候: [症状,...]}（你现有 symptom_to_syndrome_mapping.json 结构）
        - tongue_syndrome: 可选，{舌象组合/类别: {证候: prob}} 或类似；缺省则气味/舌象先全连证候由模型学。
        """
        E = self.N_y
        H = np.zeros((self.N, E), dtype=np.float32)
        for j, syn in enumerate(self.syndromes):
            H[self.syndrome_node(j), j] = 1.0           # 证候本节点
            # 症状成员
            for s in symptom_to_syndrome.get(syn, []):
                if s in self.symp_idx:
                    H[self.sl_symp.start + self.symp_idx[s], j] = 1.0
            # 气味先全连（让模型学权重；有数据后收紧）
            for o in range(self.N_o):
                H[self.sl_olf.start + o, j] = 1.0
            # 舌象成员
            if tongue_syndrome:
                for t_cls, info in tongue_syndrome.items():
                    syns = info if isinstance(info, (list, dict)) else []
                    hit = (syn in syns) if isinstance(syns, (list, dict)) else False
                    if hit and t_cls in self.tongue_idx:
                        H[self.sl_tongue.start + self.tongue_idx[t_cls], j] = 1.0
            else:
                for t in range(self.N_t):
                    H[self.sl_tongue.start + t, j] = 1.0
        return H


# ---------------------------------------------------------------------------
# 2) HGNN 卷积层（Feng et al. HGNN）
# ---------------------------------------------------------------------------
class HGNNConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.3):
        super().__init__()
        self.theta = nn.Linear(in_dim, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        # G 为预计算的传播矩阵 Â (N,N)
        return self.drop(F.relu(G @ self.theta(x)))


def normalized_G(H: torch.Tensor, W: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Â = Dv^{-1/2} H W De^{-1} Hᵀ Dv^{-1/2}"""
    N, E = H.shape
    if W is None:
        W = torch.ones(E, device=H.device)
    Dv = (H * W).sum(dim=1)                      # (N,)
    De = H.sum(dim=0)                            # (E,)
    Dv_inv2 = torch.diag(torch.pow(Dv.clamp(min=1e-6), -0.5))
    De_inv = torch.diag(torch.pow(De.clamp(min=1e-6), -1.0))
    Wm = torch.diag(W)
    return Dv_inv2 @ H @ Wm @ De_inv @ H.t() @ Dv_inv2


# ---------------------------------------------------------------------------
# 3) 跨模态辨证 HGNN
# ---------------------------------------------------------------------------
class TCMHypergraph(nn.Module):
    def __init__(self, spec: TCMGraphSpec, H: np.ndarray,
                 d_node: int = 64, d_olf: int = 32, n_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.spec = spec
        self.register_buffer("H", torch.tensor(H, dtype=torch.float32))
        self.edge_w = nn.Parameter(torch.ones(H.shape[1]))     # 可学习超边权

        # 模态专属投影到 d_node
        self.proj_tongue = nn.Linear(1, d_node)        # 每个舌象节点输入标量(置信度)
        self.proj_symp   = nn.Linear(1, d_node)        # 每个症状节点输入标量(-1/0/1)
        self.proj_olf    = nn.Linear(d_olf, d_node)
        self.syn_embed   = nn.Parameter(torch.randn(spec.N_y, d_node) * 0.02)

        self.layers = nn.ModuleList(
            [HGNNConv(d_node, d_node, dropout) for _ in range(n_layers)])
        self.cls_head = nn.Linear(d_node, 1)           # 每个证候节点 → logit

    def assemble_X(self, tongue_vec: torch.Tensor, symptom_vec: torch.Tensor,
                   e_olf: torch.Tensor) -> torch.Tensor:
        """组装节点特征 X: (N, d_node)。各输入为单样本。"""
        sp = self.spec
        X = torch.zeros(sp.N, self.proj_symp.out_features, device=self.H.device)
        X[sp.sl_tongue] = self.proj_tongue(tongue_vec.view(-1, 1))
        X[sp.sl_symp]   = self.proj_symp(symptom_vec.view(-1, 1))
        if e_olf is not None:
            X[sp.sl_olf] = self.proj_olf(e_olf.view(sp.N_o, -1))
        X[sp.sl_syn]    = self.syn_embed
        return X

    def forward(self, tongue_vec, symptom_vec, e_olf) -> torch.Tensor:
        G = normalized_G(self.H, self.edge_w)
        X = self.assemble_X(tongue_vec, symptom_vec, e_olf)
        for layer in self.layers:
            X = layer(X, G)
        syn_feat = X[self.spec.sl_syn]                 # (N_y, d_node)
        logits = self.cls_head(syn_feat).squeeze(-1)   # (N_y,)
        return logits

    @torch.no_grad()
    def infer(self, tongue_vec, symptom_vec, e_olf, mc: int = 20) -> dict:
        """MC-Dropout 推理：返回证候后验 p 与不确定性 u(熵的归一化)。"""
        self.train()  # 开 dropout
        probs = []
        for _ in range(mc):
            logits = self.forward(tongue_vec, symptom_vec, e_olf)
            probs.append(F.softmax(logits, dim=-1))
        self.eval()
        P = torch.stack(probs)                         # (mc, N_y)
        p_mean = P.mean(0)
        entropy = -(p_mean * (p_mean + 1e-9).log()).sum()
        u = float(entropy / np.log(self.spec.N_y))     # 归一化到[0,1]
        best = int(p_mean.argmax())
        return {
            "p": p_mean.cpu().numpy(),
            "u": u,
            "confidence": 1.0 - u,
            "syndrome": self.spec.syndromes[best],
            "syndrome_idx": best,
        }


# ---------------------------------------------------------------------------
# 4) 便捷构造
# ---------------------------------------------------------------------------
def build_from_json(symptom_map_path: str, syndromes: List[str],
                    tongue_classes: List[str], d_olf: int = 32,
                    n_olfaction: int = 1) -> TCMHypergraph:
    with open(symptom_map_path, "r", encoding="utf-8") as f:
        symptom_to_syndrome = json.load(f)
    all_symp = sorted({s for v in symptom_to_syndrome.values() for s in v})
    spec = TCMGraphSpec(tongue_classes, all_symp, syndromes, n_olfaction)
    H = spec.build_incidence(symptom_to_syndrome)
    return TCMHypergraph(spec, H, d_olf=d_olf)


if __name__ == "__main__":
    # 无数据冒烟测试：构造一个玩具图，跑通 infer
    syndromes = ["脾胃湿热", "肝郁脾虚", "肾阳虚"]
    tongue = ["红舌黄厚腻", "白舌厚腻", "紫舌"]
    s2s = {"脾胃湿热": ["腹胀", "口干", "口苦"],
           "肝郁脾虚": ["乏力", "胸闷", "食欲不振"],
           "肾阳虚": ["乏力", "腰酸", "畏寒"]}
    all_symp = sorted({s for v in s2s.values() for s in v})
    spec = TCMGraphSpec(tongue, all_symp, syndromes)
    H = spec.build_incidence(s2s)
    model = TCMHypergraph(spec, H, d_olf=32)

    tongue_vec = torch.tensor([0.9, 0.0, 0.0])             # 检出红舌黄厚腻
    symptom_vec = torch.zeros(spec.N_s)
    symptom_vec[spec.symp_idx["腹胀"]] = 1.0
    symptom_vec[spec.symp_idx["口干"]] = 1.0
    e_olf = torch.randn(1, 32)
    print(model.infer(tongue_vec, symptom_vec, e_olf))
