from __future__ import annotations

import argparse
import csv
import xml.etree.ElementTree as ET
from pathlib import Path


def first_offset_span(offset: str) -> tuple[int, int]:
    first = offset.split(";")[0]
    start_s, end_s = first.split("-")
    return int(start_s), int(end_s)


def mark_pair(sentence: str, left: tuple[int, int], right: tuple[int, int]) -> str:
    spans = sorted([(left, "e1"), (right, "e2")], key=lambda item: item[0][0])
    if spans[0][0][1] >= spans[1][0][0]:
        raise ValueError("Overlapping entity spans cannot be marked safely.")
    marked = sentence
    for (start, end), role in sorted(spans, key=lambda item: item[0][0], reverse=True):
        marked = marked[: end + 1] + f"</{role}>" + marked[end + 1 :]
        marked = marked[:start] + f"<{role}>" + marked[start:]
    return marked


def convert_file(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    root = ET.parse(path).getroot()
    for sentence in root.iter("sentence"):
        sentence_id = sentence.attrib.get("id", "")
        text = sentence.attrib.get("text", "")
        entities = {}
        for entity in sentence.findall("entity"):
            entity_id = entity.attrib.get("id", "")
            if not entity_id:
                continue
            entities[entity_id] = first_offset_span(entity.attrib["charOffset"])
        for pair in sentence.findall("pair"):
            pair_id = pair.attrib.get("id", "")
            left_id = pair.attrib.get("e1", "")
            right_id = pair.attrib.get("e2", "")
            if left_id not in entities or right_id not in entities:
                continue
            try:
                marked = mark_pair(text, entities[left_id], entities[right_id])
            except ValueError:
                continue
            is_positive = pair.attrib.get("ddi", "").lower() == "true"
            if is_positive:
                rel_type = pair.attrib.get("type", "int")
                label = f"DDI-{rel_type}"
                direction = "E1_to_E2"
            else:
                label = "DDI-false"
                direction = "none"
            rows.append(
                {
                    "id": pair_id or f"{sentence_id}.{left_id}.{right_id}",
                    "sentence_id": sentence_id,
                    "text": marked,
                    "label": label,
                    "direction": direction,
                    "source_file": path.name,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert DDI2013 XML files to marked-pair TSV.")
    parser.add_argument("--input", required=True, help="DDI2013 XML file or directory.")
    parser.add_argument("--output", required=True, help="Output TSV path.")
    args = parser.parse_args()

    input_path = Path(args.input)
    xml_files = [input_path] if input_path.is_file() else sorted(input_path.rglob("*.xml"))
    rows: list[dict[str, str]] = []
    for xml_file in xml_files:
        rows.extend(convert_file(xml_file))
    if not rows:
        raise SystemExit(f"No candidate-pair rows were produced from {input_path}.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "sentence_id", "text", "label", "direction", "source_file"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
