#!/usr/bin/env python3
"""
Train a TCMHypergraph reasoner from restored curated mapping data.

This trains on tongue-symptom-syndrome mapping rules, not on clinical trial
outcomes. The output is suitable for engineering integration and claim-boundary
evidence only.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from backend.models.tcm_hypergraph import TCMGraphSpec, TCMHypergraph
from backend.models.tcm_hypergraph_reasoner import (
    build_model_inputs,
    vectorize_example,
)


@dataclass(frozen=True)
class Config:
    data_root: str
    out_dir: str
    model_path: str
    seeds: tuple[int, ...]
    epochs: int = 260
    lr: float = 0.012
    weight_decay: float = 0.0005
    d_node: int = 64
    d_olf: int = 32
    n_layers: int = 2
    dropout: float = 0.2
    test_size: float = 0.25


def parse_ints(text: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(
    examples: list[dict],
    spec: TCMGraphSpec,
    H: np.ndarray,
    train_idx: list[int],
    cfg: Config,
    seed: int,
) -> TCMHypergraph:
    set_seed(seed)
    model = TCMHypergraph(
        spec,
        H,
        d_node=cfg.d_node,
        d_olf=cfg.d_olf,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    for _ in range(cfg.epochs):
        model.train()
        random.shuffle(train_idx)
        total_loss = 0.0
        for idx in train_idx:
            tongue_vec, symptom_vec, e_olf, label = vectorize_example(examples[idx], spec)
            logits = model(tongue_vec, symptom_vec, e_olf)
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([label]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
    model.eval()
    return model


@torch.no_grad()
def evaluate_model(
    model: TCMHypergraph,
    examples: list[dict],
    spec: TCMGraphSpec,
    indices: list[int],
    split: str,
    seed: int,
) -> tuple[dict, list[dict]]:
    y_true, y_pred, rows = [], [], []
    for idx in indices:
        tongue_vec, symptom_vec, e_olf, label = vectorize_example(examples[idx], spec)
        logits = model(tongue_vec, symptom_vec, e_olf)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        pred = int(np.argmax(probs))
        y_true.append(label)
        y_pred.append(pred)
        rows.append({
            "seed": seed,
            "split": split,
            "row_idx": examples[idx]["row_idx"],
            "true_syndrome": spec.syndromes[label],
            "pred_syndrome": spec.syndromes[pred],
            "correct": int(label == pred),
            "confidence": float(np.max(probs)),
            "source_confidence": examples[idx]["source_confidence"],
            "tongue_tokens": "|".join(examples[idx]["tongue_tokens"]),
            "symptoms": "|".join(examples[idx]["symptoms"]),
        })
    metrics = {
        "seed": seed,
        "split": split,
        "n": len(indices),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    return metrics, rows


def stratified_indices(examples: list[dict], test_size: float, seed: int) -> tuple[list[int], list[int]]:
    idx = np.arange(len(examples))
    labels = [ex["label"] for ex in examples]
    counts = {label: labels.count(label) for label in set(labels)}
    stratify = labels if min(counts.values()) >= 2 else None
    train, test = train_test_split(
        idx,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )
    return train.tolist(), test.tolist()


def save_checkpoint(
    model: TCMHypergraph,
    spec: TCMGraphSpec,
    H: np.ndarray,
    cfg: Config,
    metrics: dict,
    model_path: Path,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "H": H,
        "spec": {
            "tongue": spec.tongue,
            "symptoms": spec.symptoms,
            "syndromes": spec.syndromes,
            "n_olf": spec.N_o,
        },
        "config": {
            "d_node": cfg.d_node,
            "d_olf": cfg.d_olf,
            "n_layers": cfg.n_layers,
            "dropout": cfg.dropout,
        },
        "metrics": metrics,
        "evidence_scope": "curated_mapping_supervised_hgnn_not_clinical_validation",
    }, model_path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data" / "chinese_medicine_dataset"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "results" / "tcm_hypergraph_mapping_eval"))
    parser.add_argument("--model-path", default=str(PROJECT_ROOT / "models" / "tcm_hypergraph" / "tcm_hypergraph_mapping.pt"))
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--epochs", type=int, default=260)
    parser.add_argument("--lr", type=float, default=0.012)
    parser.add_argument("--test-size", type=float, default=0.25)
    args = parser.parse_args()

    cfg = Config(
        data_root=args.data_root,
        out_dir=args.out_dir,
        model_path=args.model_path,
        seeds=parse_ints(args.seeds),
        epochs=args.epochs,
        lr=args.lr,
        test_size=args.test_size,
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    examples, spec, H = build_model_inputs(Path(cfg.data_root))
    indices = list(range(len(examples)))

    summary_rows, detail_rows = [], []
    for seed in cfg.seeds:
        train_idx, test_idx = stratified_indices(examples, cfg.test_size, seed)
        model = train_model(examples, spec, H, train_idx, cfg, seed)
        for split, split_idx in [("train", train_idx), ("test", test_idx)]:
            metrics, rows = evaluate_model(model, examples, spec, split_idx, split, seed)
            summary_rows.append(metrics)
            detail_rows.extend(rows)
        print(f"seed={seed} train={len(train_idx)} test={len(test_idx)}")

    summary_path = out_dir / "tab_tcm_hypergraph_mapping_eval_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    detail_path = out_dir / "tab_tcm_hypergraph_mapping_eval_detail.csv"
    with open(detail_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)

    test_rows = [row for row in summary_rows if row["split"] == "test"]
    metrics = {
        "n_examples": len(examples),
        "n_tongue_tokens": spec.N_t,
        "n_symptoms": spec.N_s,
        "n_syndromes": spec.N_y,
        "test_accuracy_mean": float(np.mean([row["accuracy"] for row in test_rows])),
        "test_accuracy_std": float(np.std([row["accuracy"] for row in test_rows], ddof=1)),
        "test_macro_f1_mean": float(np.mean([row["macro_f1"] for row in test_rows])),
        "test_macro_f1_std": float(np.std([row["macro_f1"] for row in test_rows], ddof=1)),
        "n_seeds": len(cfg.seeds),
    }

    final_model = train_model(examples, spec, H, indices, cfg, seed=999)
    save_checkpoint(final_model, spec, H, cfg, metrics, Path(cfg.model_path))

    (out_dir / "tcm_hypergraph_mapping_config_latest.json").write_text(
        json.dumps(asdict(cfg), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "tcm_hypergraph_mapping_metrics_latest.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved checkpoint: {cfg.model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
