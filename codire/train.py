from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, BertTokenizer, get_linear_schedule_with_warmup

from .data import LabelSpace, MultiEncoderRelationDataset, read_relation_tsv
from .ema import EMA
from .losses import class_balanced_weights, distillation_kl, relation_direction_loss, symmetric_kl
from .metrics import compute_metrics, compute_swap_consistency
from .model import CoDiREModel


EXTRA_TOKENS = ["<e1>", "</e1>", "<e2>", "</e2>", "<E1>", "</E1>", "<E2>", "</E2>"]


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def swap_entity_spans(batch: dict[str, Any], num_branches: int, input_offset: int = 0) -> dict[str, Any]:
    swapped = dict(batch)
    for idx in range(input_offset, input_offset + num_branches):
        if f"swap_input_ids_{idx}" in batch:
            swapped[f"input_ids_{idx}"] = batch[f"swap_input_ids_{idx}"]
            swapped[f"attention_mask_{idx}"] = batch[f"swap_attention_mask_{idx}"]
            swapped[f"e1_{idx}"] = batch[f"swap_e1_{idx}"]
            swapped[f"e2_{idx}"] = batch[f"swap_e2_{idx}"]
        else:
            swapped[f"e1_{idx}"] = batch[f"e2_{idx}"]
            swapped[f"e2_{idx}"] = batch[f"e1_{idx}"]
    return swapped


def align_swapped_direction_logits(dir_logits: torch.Tensor) -> torch.Tensor:
    if dir_logits.size(-1) < 3:
        return dir_logits
    return torch.stack([dir_logits[:, 0], dir_logits[:, 2], dir_logits[:, 1]], dim=-1)


def swap_direction_labels(y_dir: torch.Tensor) -> torch.Tensor:
    return torch.where(y_dir == 1, torch.full_like(y_dir, 2), torch.where(y_dir == 2, torch.full_like(y_dir, 1), y_dir))


def torch_load_checkpoint(path: str, map_location: str | torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def direction_distill_mask(batch: dict[str, Any], teacher_rel_logits: torch.Tensor, negative_id: int, mode: str) -> torch.Tensor:
    if mode == "all":
        return torch.ones_like(batch["y_rel"], dtype=torch.bool)
    if mode == "teacher_positive":
        return teacher_rel_logits.argmax(dim=-1) != negative_id
    if mode == "gold_or_teacher_positive":
        return (batch["y_rel"] != negative_id) | (teacher_rel_logits.argmax(dim=-1) != negative_id)
    return batch["y_rel"] != negative_id


def load_tokenizers(backbones: list[str], local_files_only: bool, use_fast: bool = True) -> list[Any]:
    tokenizers = []
    for path in backbones:
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                path,
                local_files_only=local_files_only,
                use_fast=use_fast,
            )
        except ValueError:
            tokenizer = BertTokenizer.from_pretrained(
                path,
                local_files_only=local_files_only,
            )
        tokenizer.add_special_tokens({"additional_special_tokens": EXTRA_TOKENS})
        tokenizers.append(tokenizer)
    return tokenizers


def make_loader(
    split_path: str,
    tokenizers: list[Any],
    labels: LabelSpace,
    cfg: dict[str, Any],
    for_eval: bool,
) -> DataLoader:
    frame = read_relation_tsv(split_path)
    frame = frame[frame["label"].isin(labels.labels)].reset_index(drop=True)
    limit_key = "max_eval_samples" if for_eval else "max_train_samples"
    if cfg.get(limit_key):
        frame = frame.head(int(cfg[limit_key])).reset_index(drop=True)
    true_swap_inputs = bool(cfg.get("true_swap_inputs", True))
    if for_eval:
        return_swapped_inputs = true_swap_inputs and (
            bool(cfg.get("eval_tta", True)) or bool(cfg.get("eval_swap_consistency", True))
        )
    else:
        return_swapped_inputs = true_swap_inputs and (
            bool(cfg.get("teacher_tta", False))
            or float(cfg.get("equivariance_alpha", 0.0)) > 0
            or float(cfg.get("hard_swap_loss_alpha", 0.0)) > 0
        )
    dataset = MultiEncoderRelationDataset(
        frame,
        tokenizers,
        labels,
        max_length=int(cfg.get("max_length", 256)),
        direction_mode=str(cfg.get("direction_mode", "none")),
        pair_swap_prob=float(cfg.get("train_swap_prob", 0.0)),
        for_eval=for_eval,
        return_swapped_inputs=return_swapped_inputs,
    )
    num_workers = int(cfg.get("num_workers", 0))
    loader_kwargs: dict[str, Any] = {
        "batch_size": int(cfg.get("batch_size", 8)),
        "shuffle": not for_eval,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(cfg.get("persistent_workers", True))
        loader_kwargs["prefetch_factor"] = int(cfg.get("prefetch_factor", 4))
    return DataLoader(dataset, **loader_kwargs)


@torch.no_grad()
def evaluate(
    model: CoDiREModel,
    loader: DataLoader,
    device: torch.device,
    labels: LabelSpace,
    use_tta: bool,
    eval_swap_consistency: bool = True,
    input_offset: int = 0,
) -> dict[str, float]:
    model.eval()
    y_rel_all: list[int] = []
    p_rel_all: list[int] = []
    y_dir_all: list[int] = []
    p_dir_all: list[int] = []
    raw_rel_all: list[int] = []
    raw_dir_all: list[int] = []
    swap_rel_all: list[int] = []
    swap_dir_all: list[int] = []
    for batch in tqdm(loader, desc="eval", leave=False):
        batch = move_batch(batch, device)
        out = model(batch, input_offset=input_offset)
        rel_logits = out.rel_logits
        dir_logits = out.dir_logits

        needs_swap = use_tta or eval_swap_consistency
        if needs_swap:
            raw_rel = out.rel_logits.argmax(dim=-1)
            raw_dir = out.dir_logits.argmax(dim=-1)
            raw_dir = torch.where(raw_rel == labels.negative_id, torch.zeros_like(raw_dir), raw_dir)
            swapped = swap_entity_spans(batch, unwrap_model(model).num_branches, input_offset=input_offset)
            sw_out = model(swapped, input_offset=input_offset)
            sw_rel = sw_out.rel_logits.argmax(dim=-1)
            sw_dir = sw_out.dir_logits.argmax(dim=-1)
            sw_dir = torch.where(sw_rel == labels.negative_id, torch.zeros_like(sw_dir), sw_dir)
            if eval_swap_consistency:
                raw_rel_all.extend(raw_rel.detach().cpu().tolist())
                raw_dir_all.extend(raw_dir.detach().cpu().tolist())
                swap_rel_all.extend(sw_rel.detach().cpu().tolist())
                swap_dir_all.extend(sw_dir.detach().cpu().tolist())
        if use_tta:
            rel_logits = 0.5 * (rel_logits + sw_out.rel_logits)
            dir_logits = 0.5 * (dir_logits + align_swapped_direction_logits(sw_out.dir_logits))
        pred_rel = rel_logits.argmax(dim=-1)
        pred_dir = dir_logits.argmax(dim=-1)
        pred_dir = torch.where(pred_rel == labels.negative_id, torch.zeros_like(pred_dir), pred_dir)
        y_rel_all.extend(batch["y_rel"].detach().cpu().tolist())
        p_rel_all.extend(pred_rel.detach().cpu().tolist())
        y_dir_all.extend(batch["y_dir"].detach().cpu().tolist())
        p_dir_all.extend(pred_dir.detach().cpu().tolist())
    metrics = compute_metrics(y_rel_all, p_rel_all, y_dir_all, p_dir_all, labels.negative_id)
    if eval_swap_consistency and swap_rel_all:
        metrics.update(
            compute_swap_consistency(
                y_rel_all,
                raw_rel_all,
                raw_dir_all,
                swap_rel_all,
                swap_dir_all,
                labels.negative_id,
            )
        )
    return metrics


def train(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(cfg.get("output_dir", "runs/codire"))
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = LabelSpace(
        labels=list(cfg["labels"]),
        negative_label=str(cfg.get("negative_label", cfg["labels"][0])),
        direction_labels=list(cfg.get("direction_labels", ["none", "E1_to_E2", "E2_to_E1"])),
    )
    backbones = list(cfg["backbones"])
    teacher_checkpoint_path = cfg.get("teacher_checkpoint")
    teacher_checkpoint = None
    teacher_cfg: dict[str, Any] = {}
    teacher_backbones: list[str] = []
    if teacher_checkpoint_path:
        teacher_checkpoint = torch_load_checkpoint(str(teacher_checkpoint_path), map_location="cpu")
        teacher_cfg = dict(teacher_checkpoint.get("config", {}))
        teacher_backbones = list(cfg.get("teacher_backbones") or teacher_cfg.get("backbones") or [])
        if not teacher_backbones:
            raise ValueError("teacher_checkpoint is set, but no teacher_backbones were found.")
    local_files_only = bool(cfg.get("local_files_only", False))
    tokenizers = load_tokenizers(
        backbones + teacher_backbones,
        local_files_only=local_files_only,
        use_fast=bool(cfg.get("use_fast_tokenizer", True)),
    )

    train_loader = make_loader(cfg["train_path"], tokenizers, labels, cfg, for_eval=False)
    dev_loader = make_loader(cfg["dev_path"], tokenizers, labels, cfg, for_eval=True)
    test_loader = make_loader(cfg["test_path"], tokenizers, labels, cfg, for_eval=True)

    model = CoDiREModel(
        backbones=backbones,
        num_relations=len(labels.labels),
        num_directions=len(labels.direction_labels),
        proj_dim=int(cfg.get("proj_dim", 256)),
        dropout=float(cfg.get("dropout", 0.1)),
        local_files_only=local_files_only,
        pair_representation=str(cfg.get("pair_representation", "ordered")),
    )
    model.resize_token_embeddings([len(tokenizer) for tokenizer in tokenizers[: len(backbones)]])
    if cfg.get("init_checkpoint"):
        init_checkpoint = torch_load_checkpoint(str(cfg["init_checkpoint"]), map_location="cpu")
        model.load_state_dict(init_checkpoint["model"], strict=True)
        print(f"[init checkpoint] {cfg['init_checkpoint']}")
    model.to(device)
    use_data_parallel = bool(cfg.get("use_data_parallel", torch.cuda.device_count() > 1))
    if use_data_parallel and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
        print(f"[data parallel] using {torch.cuda.device_count()} GPUs")

    teacher_model = None
    teacher_input_offset = len(backbones)
    if teacher_checkpoint is not None:
        teacher_model = CoDiREModel(
            backbones=teacher_backbones,
            num_relations=len(labels.labels),
            num_directions=len(labels.direction_labels),
            proj_dim=int(cfg.get("teacher_proj_dim", teacher_cfg.get("proj_dim", cfg.get("proj_dim", 256)))),
            dropout=float(cfg.get("teacher_dropout", teacher_cfg.get("dropout", cfg.get("dropout", 0.1)))),
            local_files_only=local_files_only,
            pair_representation=str(teacher_cfg.get("pair_representation", "ordered")),
        )
        teacher_sizes = [len(tokenizer) for tokenizer in tokenizers[teacher_input_offset:]]
        teacher_model.resize_token_embeddings(teacher_sizes)
        teacher_model.load_state_dict(teacher_checkpoint["model"], strict=True)
        teacher_model.to(device)
        teacher_model.eval()
        for param in teacher_model.parameters():
            param.requires_grad = False
        if use_data_parallel and torch.cuda.device_count() > 1:
            teacher_model = torch.nn.DataParallel(teacher_model)
        print(f"[distill teacher] {teacher_checkpoint_path} with {len(teacher_backbones)} backbones")

    train_frame = read_relation_tsv(cfg["train_path"])
    train_ids = [labels.label_to_id[label] for label in train_frame["label"] if label in labels.label_to_id]
    class_weights = class_balanced_weights(
        train_ids,
        len(labels.labels),
        mode=str(cfg.get("cb_mode", "sqrt")),
        mix=float(cfg.get("cb_mix", 0.35)),
        alpha=float(cfg.get("cb_alpha", 0.7)),
        wmin=float(cfg.get("cb_wmin", 0.5)),
        wmax=float(cfg.get("cb_wmax", 1.6)),
    )
    if class_weights is not None:
        class_weights = class_weights.to(device)
        print("[class weights]", class_weights.detach().cpu().numpy().round(3).tolist())

    epochs = int(cfg.get("epochs", 5))
    lr = float(cfg.get("learning_rate", 2e-5))
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=float(cfg.get("weight_decay", 0.01)))
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * float(cfg.get("warmup_ratio", 0.1))),
        num_training_steps=total_steps,
    )
    ema = EMA(model, decay=float(cfg.get("ema_decay", 0.999))) if bool(cfg.get("use_ema", True)) else None
    use_amp = bool(cfg.get("amp", True)) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -math.inf
    best_path = output_dir / "best.pt"
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in tqdm(train_loader, desc=f"train {epoch}/{epochs}", leave=False):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(batch)
                loss, parts = relation_direction_loss(
                    out.rel_logits,
                    out.dir_logits,
                    batch["y_rel"],
                    batch["y_dir"],
                    negative_id=labels.negative_id,
                    rel_class_weight=class_weights,
                    label_smoothing=float(cfg.get("label_smoothing", 0.0)),
                    direction_weight=float(cfg.get("direction_loss_weight", 0.5)),
                )
                if float(cfg.get("hard_swap_loss_alpha", 0.0)) > 0:
                    swapped = swap_entity_spans(batch, unwrap_model(model).num_branches)
                    sw_out = model(swapped)
                    swap_loss, _ = relation_direction_loss(
                        sw_out.rel_logits,
                        sw_out.dir_logits,
                        batch["y_rel"],
                        swap_direction_labels(batch["y_dir"]),
                        negative_id=labels.negative_id,
                        rel_class_weight=class_weights,
                        label_smoothing=float(cfg.get("label_smoothing", 0.0)),
                        direction_weight=float(cfg.get("direction_loss_weight", 0.5)),
                    )
                    loss = loss + float(cfg.get("hard_swap_loss_alpha", 0.0)) * swap_loss
                if float(cfg.get("rdrop_alpha", 0.0)) > 0:
                    out2 = model(batch)
                    loss2, _ = relation_direction_loss(
                        out2.rel_logits,
                        out2.dir_logits,
                        batch["y_rel"],
                        batch["y_dir"],
                        negative_id=labels.negative_id,
                        rel_class_weight=class_weights,
                        label_smoothing=float(cfg.get("label_smoothing", 0.0)),
                        direction_weight=float(cfg.get("direction_loss_weight", 0.5)),
                    )
                    kl = symmetric_kl(out.rel_logits, out2.rel_logits) + symmetric_kl(out.dir_logits, out2.dir_logits)
                    loss = 0.5 * (loss + loss2) + float(cfg.get("rdrop_alpha", 0.0)) * kl
                if teacher_model is not None:
                    with torch.no_grad():
                        teacher_out = teacher_model(batch, input_offset=teacher_input_offset)
                        teacher_rel_logits = teacher_out.rel_logits
                        teacher_dir_logits = teacher_out.dir_logits
                        if bool(cfg.get("teacher_tta", False)):
                            teacher_swapped = swap_entity_spans(
                                batch,
                                unwrap_model(teacher_model).num_branches,
                                input_offset=teacher_input_offset,
                            )
                            teacher_sw_out = teacher_model(teacher_swapped, input_offset=teacher_input_offset)
                            teacher_rel_logits = 0.5 * (teacher_rel_logits + teacher_sw_out.rel_logits)
                            teacher_dir_logits = 0.5 * (
                                teacher_dir_logits + align_swapped_direction_logits(teacher_sw_out.dir_logits)
                            )
                    temperature = float(cfg.get("distill_temperature", 2.0))
                    rel_alpha = float(cfg.get("distill_rel_alpha", 0.0))
                    dir_alpha = float(cfg.get("distill_dir_alpha", 0.0))
                    if rel_alpha > 0:
                        loss = loss + rel_alpha * distillation_kl(
                            out.rel_logits,
                            teacher_rel_logits,
                            temperature=temperature,
                        )
                    if dir_alpha > 0:
                        mask = direction_distill_mask(
                            batch,
                            teacher_rel_logits,
                            labels.negative_id,
                            str(cfg.get("distill_direction_mask", "gold_positive")),
                        )
                        loss = loss + dir_alpha * distillation_kl(
                            out.dir_logits[mask],
                            teacher_dir_logits[mask],
                            temperature=temperature,
                        )
                if float(cfg.get("equivariance_alpha", 0.0)) > 0:
                    swapped = swap_entity_spans(batch, unwrap_model(model).num_branches)
                    sw_out = model(swapped)
                    eq_rel = symmetric_kl(out.rel_logits, sw_out.rel_logits)
                    sw_dir_logits = (
                        align_swapped_direction_logits(sw_out.dir_logits)
                        if bool(cfg.get("equivariance_permute_direction", True))
                        else sw_out.dir_logits
                    )
                    eq_dir = symmetric_kl(out.dir_logits, sw_dir_logits)
                    eq_dir_weight = float(cfg.get("equivariance_direction_weight", 1.0))
                    loss = loss + float(cfg.get("equivariance_alpha", 0.0)) * (eq_rel + eq_dir_weight * eq_dir)

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("max_grad_norm", 1.0)))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema:
                ema.update(model)
            losses.append(float(loss.detach().cpu()))

        if ema:
            ema.store(model)
            ema.copy_to(model)
        dev_metrics = evaluate(
            model,
            dev_loader,
            device,
            labels,
            use_tta=bool(cfg.get("eval_tta", True)),
            eval_swap_consistency=bool(cfg.get("eval_swap_consistency", True)),
        )
        test_metrics = evaluate(
            model,
            test_loader,
            device,
            labels,
            use_tta=bool(cfg.get("eval_tta", True)),
            eval_swap_consistency=bool(cfg.get("eval_swap_consistency", True)),
        )
        if ema:
            ema.restore(model)
        score = dev_metrics.get(str(cfg.get("selection_metric", "f1_weighted")), dev_metrics["f1_weighted"])
        print(
            f"epoch={epoch} train_loss={np.mean(losses):.4f} "
            f"dev_f1w={dev_metrics['f1_weighted']:.4f} dev_f1m={dev_metrics['f1_macro']:.4f} "
            f"test_f1w={test_metrics['f1_weighted']:.4f} test_f1m={test_metrics['f1_macro']:.4f} "
            f"der={test_metrics['direction_error_rate']:.4f} tc={test_metrics['triplet_consistency']:.4f}"
        )
        with open(output_dir / f"epoch_{epoch:02d}_metrics.json", "w", encoding="utf-8") as handle:
            json.dump({"dev": dev_metrics, "test": test_metrics}, handle, indent=2)
        if score > best_score:
            best_score = score
            torch.save({"model": unwrap_model(model).state_dict(), "config": cfg}, best_path)
            print(f"saved {best_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
