from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset


MARKER_SWAP = {
    "<e1>": "__CODIRE_E1_OPEN__",
    "</e1>": "__CODIRE_E1_CLOSE__",
    "<e2>": "__CODIRE_E2_OPEN__",
    "</e2>": "__CODIRE_E2_CLOSE__",
    "<E1>": "__CODIRE_UP_E1_OPEN__",
    "</E1>": "__CODIRE_UP_E1_CLOSE__",
    "<E2>": "__CODIRE_UP_E2_OPEN__",
    "</E2>": "__CODIRE_UP_E2_CLOSE__",
}

MARKER_UNSWAP = {
    "__CODIRE_E1_OPEN__": "<e2>",
    "__CODIRE_E1_CLOSE__": "</e2>",
    "__CODIRE_E2_OPEN__": "<e1>",
    "__CODIRE_E2_CLOSE__": "</e1>",
    "__CODIRE_UP_E1_OPEN__": "<E2>",
    "__CODIRE_UP_E1_CLOSE__": "</E2>",
    "__CODIRE_UP_E2_OPEN__": "<E1>",
    "__CODIRE_UP_E2_CLOSE__": "</E1>",
}

DIRECTION_ALIASES = {
    "none": "none",
    "no_relation": "none",
    "null": "none",
    "0": "none",
    "e1_to_e2": "E1_to_E2",
    "e1->e2": "E1_to_E2",
    "e1rightarrowe2": "E1_to_E2",
    "e1-e2": "E1_to_E2",
    "1": "E1_to_E2",
    "e2_to_e1": "E2_to_E1",
    "e2->e1": "E2_to_E1",
    "e2rightarrowe1": "E2_to_E1",
    "e2-e1": "E2_to_E1",
    "2": "E2_to_E1",
}


def read_relation_tsv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if "text" not in frame.columns or "label" not in frame.columns:
        raise ValueError("Relation TSV must contain at least 'text' and 'label' columns.")
    if "id" not in frame.columns:
        frame.insert(0, "id", [str(i) for i in range(len(frame))])
    return frame


def swap_markers(text: str) -> str:
    swapped = text
    for marker, placeholder in MARKER_SWAP.items():
        swapped = swapped.replace(marker, placeholder)
    for placeholder, marker in MARKER_UNSWAP.items():
        swapped = swapped.replace(placeholder, marker)
    return swapped


def swap_direction_id(direction_id: int) -> int:
    if direction_id == 1:
        return 2
    if direction_id == 2:
        return 1
    return direction_id


def _normalize_direction(value: str) -> str:
    key = value.strip().replace(" ", "").replace("$", "").lower()
    return DIRECTION_ALIASES.get(key, value.strip())


@dataclass
class LabelSpace:
    labels: list[str]
    negative_label: str
    direction_labels: list[str]

    def __post_init__(self) -> None:
        if self.negative_label not in self.labels:
            raise ValueError(f"negative_label={self.negative_label!r} is not in labels.")
        self.label_to_id = {label: idx for idx, label in enumerate(self.labels)}
        self.id_to_label = {idx: label for label, idx in self.label_to_id.items()}
        self.dir_to_id = {label: idx for idx, label in enumerate(self.direction_labels)}
        self.id_to_dir = {idx: label for label, idx in self.dir_to_id.items()}
        self.negative_id = self.label_to_id[self.negative_label]

    def relation_id(self, label: str) -> int:
        return self.label_to_id[label]

    def direction_id(self, row: pd.Series, direction_mode: str) -> int:
        if row["label"] == self.negative_label:
            return self.dir_to_id.get("none", 0)
        if "direction" in row and str(row["direction"]).strip():
            normalized = _normalize_direction(str(row["direction"]))
            if normalized in self.dir_to_id:
                return self.dir_to_id[normalized]
        if direction_mode == "entity_order":
            return self.dir_to_id.get("E1_to_E2", 1)
        return self.dir_to_id.get("none", 0)


class MultiEncoderRelationDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        tokenizers: list[Any],
        labels: LabelSpace,
        max_length: int = 256,
        direction_mode: str = "none",
        pair_swap_prob: float = 0.0,
        for_eval: bool = False,
        return_swapped_inputs: bool = False,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.tokenizers = tokenizers
        self.labels = labels
        self.max_length = max_length
        self.direction_mode = direction_mode
        self.pair_swap_prob = 0.0 if for_eval else pair_swap_prob
        self.return_swapped_inputs = return_swapped_inputs

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        text = str(row["text"])
        rel_id = self.labels.relation_id(str(row["label"]))
        dir_id = self.labels.direction_id(row, self.direction_mode)
        if self.pair_swap_prob > 0 and random.random() < self.pair_swap_prob:
            text = swap_markers(text)
            dir_id = swap_direction_id(dir_id)

        item: dict[str, Any] = {
            "id": str(row.get("id", index)),
            "text": text,
            "y_rel": torch.tensor(rel_id, dtype=torch.long),
            "y_dir": torch.tensor(dir_id, dtype=torch.long),
        }
        for idx, tokenizer in enumerate(self.tokenizers):
            item.update(self._encode_for_branch(text, tokenizer, idx, prefix=""))
            if self.return_swapped_inputs:
                item.update(self._encode_for_branch(swap_markers(text), tokenizer, idx, prefix="swap_"))
        return item

    def _encode_for_branch(self, text: str, tokenizer: Any, idx: int, prefix: str) -> dict[str, torch.Tensor]:
        encoded = tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        e1_span, e2_span = self._marker_spans(input_ids, tokenizer)
        return {
            f"{prefix}input_ids_{idx}": input_ids,
            f"{prefix}attention_mask_{idx}": attention_mask,
            f"{prefix}e1_{idx}": torch.tensor(e1_span, dtype=torch.long),
            f"{prefix}e2_{idx}": torch.tensor(e2_span, dtype=torch.long),
        }

    @staticmethod
    def _marker_id(tokenizer: Any, candidates: tuple[str, ...]) -> int | None:
        for piece in candidates:
            marker_id = tokenizer.convert_tokens_to_ids(piece)
            if marker_id is not None and marker_id != tokenizer.unk_token_id:
                return int(marker_id)
        return None

    def _marker_spans(self, input_ids: torch.Tensor, tokenizer: Any) -> tuple[tuple[int, int], tuple[int, int]]:
        e1_open = self._marker_id(tokenizer, ("<e1>", "<E1>"))
        e1_close = self._marker_id(tokenizer, ("</e1>", "</E1>"))
        e2_open = self._marker_id(tokenizer, ("<e2>", "<E2>"))
        e2_close = self._marker_id(tokenizer, ("</e2>", "</E2>"))
        ids = input_ids.tolist()

        def find_span(open_id: int | None, close_id: int | None) -> tuple[int, int]:
            if open_id is None or close_id is None or open_id not in ids or close_id not in ids:
                return (0, 0)
            start_marker = ids.index(open_id)
            end_marker = ids.index(close_id)
            start = start_marker + 1
            end = end_marker - 1
            if start > end:
                return (start_marker, start_marker)
            return (start, end)

        return find_span(e1_open, e1_close), find_span(e2_open, e2_close)
