from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from tqdm.auto import tqdm

from codire.data import LabelSpace
from codire.metrics import compute_metrics, compute_swap_consistency
from codire.model import CoDiREModel
from codire.train import (
    align_swapped_direction_logits,
    load_config,
    load_tokenizers,
    make_loader,
    move_batch,
    swap_entity_spans,
    torch_load_checkpoint,
    unwrap_model,
)


DEFAULT_METHODS = {
    "plain": "configs/ddi_plain_pubmedbert_7ep.json",
    "hard_swap": "configs/ddi_hard_swap_pubmedbert_7ep.json",
    "spoeq": "configs/ddi_spo_pubmedbert_7ep.json",
    "distill_full": "configs/ddi_full_distill_pubmedbert_7ep.json",
    "symmetric_pair": "configs/ddi_symmetric_pair_pubmedbert_7ep.json",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return repo_root() / path


def swap_dir_ids(values: np.ndarray) -> np.ndarray:
    swapped = values.copy()
    swapped[values == 1] = 2
    swapped[values == 2] = 1
    return swapped


def load_method_config(method: str, config_path: str) -> dict[str, Any]:
    cfg = load_config(str(resolve_path(config_path)))
    cfg = dict(cfg)
    cfg["eval_swap_consistency"] = True
    cfg["true_swap_inputs"] = True
    cfg["_method"] = method
    return cfg


def build_model(cfg: dict[str, Any], labels: LabelSpace, device: torch.device) -> tuple[CoDiREModel, list[Any]]:
    backbones = list(cfg["backbones"])
    local_files_only = bool(cfg.get("local_files_only", False))
    tokenizers = load_tokenizers(
        backbones,
        local_files_only=local_files_only,
        use_fast=bool(cfg.get("use_fast_tokenizer", True)),
    )
    model = CoDiREModel(
        backbones=backbones,
        num_relations=len(labels.labels),
        num_directions=len(labels.direction_labels),
        proj_dim=int(cfg.get("proj_dim", 256)),
        dropout=float(cfg.get("dropout", 0.1)),
        local_files_only=local_files_only,
        pair_representation=str(cfg.get("pair_representation", "ordered")),
    )
    model.resize_token_embeddings([len(tokenizer) for tokenizer in tokenizers])
    checkpoint_path = resolve_path(Path(cfg["output_dir"]) / "best.pt")
    checkpoint = torch_load_checkpoint(str(checkpoint_path), map_location="cpu")
    state = checkpoint["model"]
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key).removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, tokenizers


@torch.no_grad()
def collect_predictions(
    method: str,
    cfg: dict[str, Any],
    device: torch.device,
    batch_size: int | None,
    max_samples: int | None,
) -> dict[str, Any]:
    labels = LabelSpace(
        labels=list(cfg["labels"]),
        negative_label=str(cfg.get("negative_label", cfg["labels"][0])),
        direction_labels=list(cfg.get("direction_labels", ["none", "E1_to_E2", "E2_to_E1"])),
    )
    model, tokenizers = build_model(cfg, labels, device)
    eval_cfg = dict(cfg)
    if batch_size is not None:
        eval_cfg["batch_size"] = batch_size
    if max_samples is not None:
        eval_cfg["max_eval_samples"] = max_samples
    loader = make_loader(eval_cfg["test_path"], tokenizers, labels, eval_cfg, for_eval=True)

    rows: list[dict[str, Any]] = []
    y_rel_all: list[int] = []
    p_rel_all: list[int] = []
    y_dir_all: list[int] = []
    p_dir_all: list[int] = []
    raw_rel_all: list[int] = []
    raw_dir_all: list[int] = []
    sw_rel_all: list[int] = []
    sw_dir_all: list[int] = []
    use_tta = bool(eval_cfg.get("eval_tta", False))

    offset = 0
    for batch in tqdm(loader, desc=f"analyze:{method}", leave=False):
        texts = list(batch.get("text", []))
        batch = move_batch(batch, device)
        out = model(batch)
        swapped = swap_entity_spans(batch, unwrap_model(model).num_branches)
        sw_out = model(swapped)

        raw_rel = out.rel_logits.argmax(dim=-1)
        raw_dir = out.dir_logits.argmax(dim=-1)
        raw_dir = torch.where(raw_rel == labels.negative_id, torch.zeros_like(raw_dir), raw_dir)
        sw_rel = sw_out.rel_logits.argmax(dim=-1)
        sw_dir = sw_out.dir_logits.argmax(dim=-1)
        sw_dir = torch.where(sw_rel == labels.negative_id, torch.zeros_like(sw_dir), sw_dir)

        rel_logits = out.rel_logits
        dir_logits = out.dir_logits
        if use_tta:
            rel_logits = 0.5 * (rel_logits + sw_out.rel_logits)
            dir_logits = 0.5 * (dir_logits + align_swapped_direction_logits(sw_out.dir_logits))
        pred_rel = rel_logits.argmax(dim=-1)
        pred_dir = dir_logits.argmax(dim=-1)
        pred_dir = torch.where(pred_rel == labels.negative_id, torch.zeros_like(pred_dir), pred_dir)

        y_rel = batch["y_rel"]
        y_dir = batch["y_dir"]

        y_rel_list = y_rel.detach().cpu().tolist()
        y_dir_list = y_dir.detach().cpu().tolist()
        pred_rel_list = pred_rel.detach().cpu().tolist()
        pred_dir_list = pred_dir.detach().cpu().tolist()
        raw_rel_list = raw_rel.detach().cpu().tolist()
        raw_dir_list = raw_dir.detach().cpu().tolist()
        sw_rel_list = sw_rel.detach().cpu().tolist()
        sw_dir_list = sw_dir.detach().cpu().tolist()

        y_rel_all.extend(y_rel_list)
        y_dir_all.extend(y_dir_list)
        p_rel_all.extend(pred_rel_list)
        p_dir_all.extend(pred_dir_list)
        raw_rel_all.extend(raw_rel_list)
        raw_dir_all.extend(raw_dir_list)
        sw_rel_all.extend(sw_rel_list)
        sw_dir_all.extend(sw_dir_list)

        for local_idx, text in enumerate(texts):
            rows.append(
                {
                    "index": offset + local_idx,
                    "text": text,
                    "gold_rel": labels.id_to_label[y_rel_list[local_idx]],
                    "gold_dir": labels.id_to_dir[y_dir_list[local_idx]],
                    "pred_rel": labels.id_to_label[pred_rel_list[local_idx]],
                    "pred_dir": labels.id_to_dir[pred_dir_list[local_idx]],
                    "raw_rel": labels.id_to_label[raw_rel_list[local_idx]],
                    "raw_dir": labels.id_to_dir[raw_dir_list[local_idx]],
                    "swap_rel": labels.id_to_label[sw_rel_list[local_idx]],
                    "swap_dir": labels.id_to_dir[sw_dir_list[local_idx]],
                    "gold_rel_id": y_rel_list[local_idx],
                    "gold_dir_id": y_dir_list[local_idx],
                    "pred_rel_id": pred_rel_list[local_idx],
                    "pred_dir_id": pred_dir_list[local_idx],
                    "raw_rel_id": raw_rel_list[local_idx],
                    "raw_dir_id": raw_dir_list[local_idx],
                    "swap_rel_id": sw_rel_list[local_idx],
                    "swap_dir_id": sw_dir_list[local_idx],
                }
            )
        offset += len(texts)

    metrics = compute_metrics(y_rel_all, p_rel_all, y_dir_all, p_dir_all, labels.negative_id)
    metrics.update(
        compute_swap_consistency(
            y_rel_all,
            raw_rel_all,
            raw_dir_all,
            sw_rel_all,
            sw_dir_all,
            labels.negative_id,
        )
    )
    arrays = {
        "y_rel": np.asarray(y_rel_all),
        "p_rel": np.asarray(p_rel_all),
        "y_dir": np.asarray(y_dir_all),
        "p_dir": np.asarray(p_dir_all),
        "raw_rel": np.asarray(raw_rel_all),
        "raw_dir": np.asarray(raw_dir_all),
        "swap_rel": np.asarray(sw_rel_all),
        "swap_dir": np.asarray(sw_dir_all),
    }
    return {"method": method, "cfg": cfg, "labels": labels, "rows": rows, "metrics": metrics, "arrays": arrays}


def per_class_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    labels: LabelSpace = result["labels"]
    arrays = result["arrays"]
    y_rel = arrays["y_rel"]
    p_rel = arrays["p_rel"]
    y_dir = arrays["y_dir"]
    p_dir = arrays["p_dir"]
    raw_rel = arrays["raw_rel"]
    raw_dir = arrays["raw_dir"]
    sw_rel = arrays["swap_rel"]
    sw_dir = arrays["swap_dir"]
    expected_sw_dir = swap_dir_ids(raw_dir)
    triplet_ok = (raw_rel == sw_rel) & (expected_sw_dir == sw_dir)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_rel,
        p_rel,
        labels=list(range(len(labels.labels))),
        zero_division=0,
    )

    rows = []
    for rel_id, rel_label in labels.id_to_label.items():
        mask = y_rel == rel_id
        dir_mask = mask & (y_dir != 0)
        rows.append(
            {
                "method": result["method"],
                "label": rel_label,
                "support": int(support[rel_id]),
                "precision": float(precision[rel_id]),
                "recall": float(recall[rel_id]),
                "f1": float(f1[rel_id]),
                "swap_triplet_equivariance": float(np.mean(triplet_ok[mask])) if np.any(mask) else 0.0,
                "direction_error_rate": float(np.mean(y_dir[dir_mask] != p_dir[dir_mask]))
                if np.any(dir_mask)
                else 0.0,
            }
        )
    return rows


def conflict_summary(result: dict[str, Any], baseline_conflicts: int | None) -> dict[str, Any]:
    labels: LabelSpace = result["labels"]
    arrays = result["arrays"]
    y_rel = arrays["y_rel"]
    raw_rel = arrays["raw_rel"]
    raw_dir = arrays["raw_dir"]
    sw_rel = arrays["swap_rel"]
    sw_dir = arrays["swap_dir"]
    gold_pos = y_rel != labels.negative_id
    expected_sw_dir = swap_dir_ids(raw_dir)
    relation_ok = raw_rel == sw_rel
    direction_ok = expected_sw_dir == sw_dir
    triplet_ok = relation_ok & direction_ok
    conflict = gold_pos & (~triplet_ok)
    rel_changed = gold_pos & (~relation_ok)
    direction_mismatch = gold_pos & relation_ok & (~direction_ok)
    polarity_drop = gold_pos & ((raw_rel == labels.negative_id) ^ (sw_rel == labels.negative_id))
    positive_predicted = gold_pos & ((raw_rel != labels.negative_id) | (sw_rel != labels.negative_id))
    pred_conflict = positive_predicted & (~triplet_ok)
    conflicts = int(np.sum(conflict))
    denom = int(np.sum(gold_pos))
    pred_denom = int(np.sum(positive_predicted))
    row = {
        "method": result["method"],
        "gold_positive_support": denom,
        "gold_positive_conflicts": conflicts,
        "gold_positive_conflict_rate": float(conflicts / denom) if denom else 0.0,
        "relation_changed_conflicts": int(np.sum(rel_changed)),
        "direction_mismatch_conflicts": int(np.sum(direction_mismatch)),
        "polarity_drop_conflicts": int(np.sum(polarity_drop)),
        "predicted_positive_conflicts": int(np.sum(pred_conflict)),
        "predicted_positive_conflict_rate": float(np.sum(pred_conflict) / pred_denom) if pred_denom else 0.0,
    }
    if baseline_conflicts is not None:
        row["absolute_conflict_reduction_vs_plain"] = int(baseline_conflicts - conflicts)
        row["relative_conflict_reduction_vs_plain"] = (
            float((baseline_conflicts - conflicts) / baseline_conflicts) if baseline_conflicts else 0.0
        )
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(path: Path, result: dict[str, Any]) -> None:
    labels: LabelSpace = result["labels"]
    arrays = result["arrays"]
    raw_dir = arrays["raw_dir"]
    sw_dir = arrays["swap_dir"]
    raw_rel = arrays["raw_rel"]
    sw_rel = arrays["swap_rel"]
    expected_sw_dir = swap_dir_ids(raw_dir)
    triplet_ok = (raw_rel == sw_rel) & (expected_sw_dir == sw_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for idx, row in enumerate(result["rows"]):
            out = dict(row)
            out["method"] = result["method"]
            out["swap_triplet_ok"] = bool(triplet_ok[idx])
            out["gold_positive"] = bool(row["gold_rel_id"] != labels.negative_id)
            handle.write(json.dumps(out, ensure_ascii=False) + "\n")


def write_case_studies(path: Path, results: dict[str, dict[str, Any]], limit: int) -> None:
    if "plain" not in results:
        return
    baseline = results["plain"]
    b_arrays = baseline["arrays"]
    b_expected = swap_dir_ids(b_arrays["raw_dir"])
    b_triplet_ok = (b_arrays["raw_rel"] == b_arrays["swap_rel"]) & (b_expected == b_arrays["swap_dir"])
    b_gold_pos = b_arrays["y_rel"] != baseline["labels"].negative_id
    sections = []

    for method in ("hard_swap", "spoeq", "distill_full", "distill_no_loss"):
        if method not in results:
            continue
        result = results[method]
        arrays = result["arrays"]
        expected = swap_dir_ids(arrays["raw_dir"])
        triplet_ok = (arrays["raw_rel"] == arrays["swap_rel"]) & (expected == arrays["swap_dir"])
        pred_correct = (arrays["p_rel"] == arrays["y_rel"]) & (arrays["p_dir"] == arrays["y_dir"])
        candidates = np.where(b_gold_pos & (~b_triplet_ok) & triplet_ok & pred_correct)[0].tolist()
        if not candidates:
            candidates = np.where(b_gold_pos & (~b_triplet_ok) & triplet_ok)[0].tolist()
        sections.append(f"## {method}\n")
        for idx in candidates[:limit]:
            base_row = baseline["rows"][idx]
            row = result["rows"][idx]
            sections.append(
                "\n".join(
                    [
                        f"### test index {idx}",
                        f"- gold: `{row['gold_rel']}` / `{row['gold_dir']}`",
                        f"- plain raw/swap: `{base_row['raw_rel']}` `{base_row['raw_dir']}` -> "
                        f"`{base_row['swap_rel']}` `{base_row['swap_dir']}`",
                        f"- {method} raw/swap: `{row['raw_rel']}` `{row['raw_dir']}` -> "
                        f"`{row['swap_rel']}` `{row['swap_dir']}`",
                        f"- {method} final: `{row['pred_rel']}` / `{row['pred_dir']}`",
                        f"- text: {row['text']}",
                    ]
                )
            )
        sections.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n\n".join(sections).strip() + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="analysis/ddi_consistency")
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--case-limit", type=int, default=8)
    args = parser.parse_args()

    selected = [method.strip() for method in args.methods.split(",") if method.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    results: dict[str, dict[str, Any]] = {}
    skipped: list[dict[str, str]] = []
    for method in selected:
        if method not in DEFAULT_METHODS:
            skipped.append({"method": method, "reason": "unknown method"})
            continue
        cfg = load_method_config(method, DEFAULT_METHODS[method])
        checkpoint = resolve_path(Path(cfg["output_dir"]) / "best.pt")
        if not checkpoint.exists():
            skipped.append({"method": method, "reason": f"missing checkpoint: {checkpoint}"})
            continue
        results[method] = collect_predictions(method, cfg, device, args.batch_size, args.max_samples)
        write_predictions(out_dir / f"predictions_{method}.jsonl", results[method])

    if not results:
        raise SystemExit(f"No methods analyzed. Skipped: {skipped}")

    summary_rows = []
    for method, result in results.items():
        row = {"method": method}
        row.update(result["metrics"])
        summary_rows.append(row)
    write_csv(out_dir / "method_summary.csv", summary_rows)

    all_per_class = []
    for result in results.values():
        all_per_class.extend(per_class_rows(result))
    write_csv(out_dir / "per_class_metrics.csv", all_per_class)

    baseline_conflicts = None
    if "plain" in results:
        baseline_conflicts = conflict_summary(results["plain"], None)["gold_positive_conflicts"]
    conflict_rows = [conflict_summary(result, baseline_conflicts) for result in results.values()]
    write_csv(out_dir / "conflict_reduction.csv", conflict_rows)

    kg_rows = []
    for row in conflict_rows:
        kg_rows.append(
            {
                "method": row["method"],
                "instance_level_kg_conflict_proxy": row["predicted_positive_conflicts"],
                "instance_level_kg_conflict_proxy_rate": row["predicted_positive_conflict_rate"],
                "note": "Proxy counts incompatible original/swap positive triples on the same test instance.",
            }
        )
    write_csv(out_dir / "kg_conflict_proxy.csv", kg_rows)
    write_case_studies(out_dir / "case_studies.md", results, args.case_limit)

    with open(out_dir / "skipped_methods.json", "w", encoding="utf-8") as handle:
        json.dump(skipped, handle, indent=2)
    print(f"[done] wrote DDI analysis to {out_dir}")


if __name__ == "__main__":
    main()
