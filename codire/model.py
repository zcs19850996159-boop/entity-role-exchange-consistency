from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
from transformers import AutoModel, BertModel


class CoDiREOutput(NamedTuple):
    rel_logits: torch.Tensor
    dir_logits: torch.Tensor
    gate_weights: torch.Tensor


def span_pool(hidden: torch.Tensor, span_pos: torch.Tensor) -> torch.Tensor:
    batch, length, _ = hidden.shape
    start = span_pos[:, 0].clamp(0, length - 1)
    end = span_pos[:, 1].clamp(0, length - 1)
    bad = start > end
    start = torch.where(bad, torch.zeros_like(start), start)
    end = torch.where(bad, torch.zeros_like(end), end)
    arange = torch.arange(length, device=hidden.device).unsqueeze(0).expand(batch, length)
    mask = (arange >= start.unsqueeze(1)) & (arange <= end.unsqueeze(1))
    denom = mask.sum(dim=1).clamp(min=1).unsqueeze(1)
    pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / denom
    cls = hidden[:, 0, :]
    return torch.where(bad.unsqueeze(1), cls, pooled)


class BiAffine(nn.Module):
    def __init__(self, dim_left: int, dim_right: int, out_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_dim, dim_left, dim_right))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bi,oij,bj->bo", left, self.weight, right)


class EncoderBranch(nn.Module):
    def __init__(self, model_name_or_path: str, proj_dim: int, local_files_only: bool) -> None:
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(
                model_name_or_path,
                local_files_only=local_files_only,
            )
        except ValueError:
            self.encoder = BertModel.from_pretrained(
                model_name_or_path,
                local_files_only=local_files_only,
            )
        hidden_size = self.encoder.config.hidden_size
        self.entity_proj = nn.Sequential(nn.Linear(hidden_size, proj_dim), nn.Tanh())
        self.cls_proj = nn.Sequential(nn.Linear(hidden_size, proj_dim), nn.Tanh())

    def resize_token_embeddings(self, size: int) -> None:
        self.encoder.resize_token_embeddings(size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        e1_span: torch.Tensor,
        e2_span: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        e1 = self.entity_proj(span_pool(hidden, e1_span))
        e2 = self.entity_proj(span_pool(hidden, e2_span))
        cls = self.cls_proj(hidden[:, 0, :])
        return e1, e2, cls


class InstanceAdaptiveGate(nn.Module):
    def __init__(self, num_branches: int, proj_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden_dim = hidden_dim or max(64, proj_dim)
        self.net = nn.Sequential(
            nn.Linear(num_branches * proj_dim * 3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_branches),
        )

    def forward(
        self,
        e1_list: list[torch.Tensor],
        e2_list: list[torch.Tensor],
        cls_list: list[torch.Tensor],
    ) -> torch.Tensor:
        summaries = [torch.cat([e1, e2, cls], dim=-1) for e1, e2, cls in zip(e1_list, e2_list, cls_list)]
        return torch.softmax(self.net(torch.cat(summaries, dim=-1)), dim=-1)


class CoDiREModel(nn.Module):
    def __init__(
        self,
        backbones: list[str],
        num_relations: int,
        num_directions: int = 3,
        proj_dim: int = 256,
        dropout: float = 0.1,
        local_files_only: bool = False,
        pair_representation: str = "ordered",
    ) -> None:
        super().__init__()
        if not backbones:
            raise ValueError("At least one backbone is required.")
        if pair_representation not in {"ordered", "symmetric"}:
            raise ValueError("pair_representation must be 'ordered' or 'symmetric'.")
        self.pair_representation = pair_representation
        self.num_branches = len(backbones)
        self.branches = nn.ModuleList(
            [EncoderBranch(path, proj_dim, local_files_only=local_files_only) for path in backbones]
        )
        self.gate = InstanceAdaptiveGate(self.num_branches, proj_dim)
        self.rel_biaffine = BiAffine(proj_dim, proj_dim, num_relations)
        self.rel_mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 2, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, num_relations),
        )
        self.dir_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 2, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, num_directions),
        )

    def resize_token_embeddings(self, tokenizer_sizes: list[int]) -> None:
        for branch, size in zip(self.branches, tokenizer_sizes):
            branch.resize_token_embeddings(size)

    def forward(self, batch: dict[str, torch.Tensor], input_offset: int = 0) -> CoDiREOutput:
        e1_list: list[torch.Tensor] = []
        e2_list: list[torch.Tensor] = []
        cls_list: list[torch.Tensor] = []
        for idx, branch in enumerate(self.branches):
            key_idx = input_offset + idx
            e1, e2, cls = branch(
                batch[f"input_ids_{key_idx}"],
                batch[f"attention_mask_{key_idx}"],
                batch[f"e1_{key_idx}"],
                batch[f"e2_{key_idx}"],
            )
            e1_list.append(e1)
            e2_list.append(e2)
            cls_list.append(cls)

        gate_weights = self.gate(e1_list, e2_list, cls_list)
        stacked_e1 = torch.stack(e1_list, dim=1)
        stacked_e2 = torch.stack(e2_list, dim=1)
        weights = gate_weights.unsqueeze(-1)
        fused_e1 = (weights * stacked_e1).sum(dim=1)
        fused_e2 = (weights * stacked_e2).sum(dim=1)
        if self.pair_representation == "symmetric":
            pair = torch.cat(
                [
                    0.5 * (fused_e1 + fused_e2),
                    torch.abs(fused_e1 - fused_e2),
                ],
                dim=-1,
            )
            rel_logits = self.rel_mlp(pair)
        else:
            pair = torch.cat([fused_e1, fused_e2], dim=-1)
            rel_logits = self.rel_biaffine(fused_e1, fused_e2) + self.rel_mlp(pair)
        dir_logits = self.dir_head(pair)
        return CoDiREOutput(rel_logits=rel_logits, dir_logits=dir_logits, gate_weights=gate_weights)
