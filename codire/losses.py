from __future__ import annotations

import torch
import torch.nn.functional as F


def class_balanced_weights(
    train_ids: list[int],
    num_classes: int,
    mode: str = "sqrt",
    mix: float = 0.35,
    alpha: float = 0.7,
    wmin: float = 0.5,
    wmax: float = 1.6,
) -> torch.Tensor | None:
    if mode.lower() in {"none", "off", "false"}:
        return None
    counts = torch.bincount(torch.tensor(train_ids, dtype=torch.long), minlength=num_classes).float()
    counts = counts.clamp(min=1.0)
    freq = counts / counts.sum()
    if mode.lower() == "inverse":
        raw = freq.pow(-1.0)
    else:
        raw = freq.pow(-0.5)
    raw = raw / raw.mean().clamp(min=1e-8)
    raw = raw.pow(alpha)
    weights = (1.0 - mix) * torch.ones_like(raw) + mix * raw
    return weights.clamp(min=wmin, max=wmax)


def symmetric_kl(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    log_pa = F.log_softmax(logits_a, dim=-1)
    log_pb = F.log_softmax(logits_b, dim=-1)
    pa = log_pa.exp()
    pb = log_pb.exp()
    return 0.5 * (
        F.kl_div(log_pa, pb, reduction="batchmean")
        + F.kl_div(log_pb, pa, reduction="batchmean")
    )


def distillation_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    if student_logits.numel() == 0:
        return student_logits.sum() * 0.0
    log_student = F.log_softmax(student_logits / temperature, dim=-1)
    teacher = F.softmax(teacher_logits / temperature, dim=-1)
    return F.kl_div(log_student, teacher, reduction="batchmean") * (temperature**2)


def relation_direction_loss(
    rel_logits: torch.Tensor,
    dir_logits: torch.Tensor,
    y_rel: torch.Tensor,
    y_dir: torch.Tensor,
    negative_id: int,
    rel_class_weight: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    direction_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    rel_loss = F.cross_entropy(
        rel_logits,
        y_rel,
        weight=rel_class_weight,
        label_smoothing=label_smoothing,
    )
    direction_mask = (y_rel != negative_id) & (y_dir != 0)
    if direction_mask.any():
        dir_loss = F.cross_entropy(
            dir_logits[direction_mask],
            y_dir[direction_mask],
            label_smoothing=label_smoothing,
        )
    else:
        dir_loss = rel_loss * 0.0
    loss = rel_loss + direction_weight * dir_loss
    parts = {"relation_loss": float(rel_loss.detach().cpu()), "direction_loss": float(dir_loss.detach().cpu())}
    return loss, parts
