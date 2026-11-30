#!/usr/bin/env python3
"""Rebuild the PTCM test inputs from LeCaRDv2 candidates and release annotations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

SECTIONS = ("header", "fact", "reason", "decision")


def json_lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def candidate_rows(source):
    if source.is_dir():
        paths = sorted(path for path in source.rglob("*")
                       if path.is_file() and path.suffix.lower() in (".json", ".jsonl"))
        if not paths:
            raise ValueError(f"No candidate JSON or JSONL files in {source}")
    else:
        paths = [source]
    for path in paths:
        if path.suffix.lower() == ".jsonl":
            yield from json_lines(path)
        else:
            obj = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(obj, list):
                yield from obj
            else:
                yield obj


def rebuild_record(judgment, annotation):
    pid = annotation["pid"]
    expected = annotation["sections"]
    text = re.sub(r"\s+", "", judgment.replace("\ufeff", ""))
    header_length = expected["header"]["length"]
    body_length = sum(expected[name]["length"] for name in SECTIONS[1:])
    # The source segmentation keeps the document prefix and the final three
    # contiguous sections. The boundary detector can skip text between them.
    start = len(text) - body_length
    if start < header_length:
        raise ValueError(f"Candidate {pid}: normalized text is shorter than the reference")
    sections = {"header": text[:header_length]}
    for name in SECTIONS[1:]:
        end = start + expected[name]["length"]
        sections[name] = text[start:end]
        start = end
    for name, section in sections.items():
        if sha256(section.encode("utf-8")).hexdigest() != expected[name]["sha256"]:
            raise ValueError(f"Candidate {pid}: SHA-256 mismatch for {name}")
    reason = sections["reason"]
    spans = []
    for span in annotation["citation_spans"]:
        start, end = span["start"], span["end"]
        if not 0 <= start < end <= len(reason):
            raise ValueError(f"Candidate {pid}: citation span outside the reasoning section")
        spans.append({**span, "text": reason[start:end]})
    return {
        "pid": pid,
        "text": sections,
        "phase2": {
            "task2_citation": {"spans": spans},
            "task3_factors": annotation["factor_labels"],
        },
    }


def rebuild(candidates, annotations, output):
    rows = {}
    for row in json_lines(annotations):
        pid = str(row["pid"])
        if pid in rows:
            raise ValueError(f"Duplicate annotation for candidate {pid}")
        rows[pid] = row
    if not rows:
        raise ValueError(f"No test annotations in {annotations}")

    records = {}
    for candidate in candidate_rows(candidates):
        pid = str(candidate["pid"])
        if pid not in rows:
            continue
        if pid in records:
            raise ValueError(f"Duplicate upstream candidate {pid}")
        records[pid] = rebuild_record(candidate["qw"], rows[pid])
    missing = rows.keys() - records.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} upstream candidates. First IDs: {sorted(missing)[:8]}")

    output.mkdir(parents=True, exist_ok=False)
    # Preserve the order of the original annotation export when loaders sort
    # filenames. The upstream candidate ID remains in each record.
    for index, pid in enumerate(rows):
        path = output / f"{index:05d}.json"
        path.write_text(json.dumps(records[pid], ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Verified and rebuilt {len(records):,} test judgments in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True, help="Extracted LeCaRDv2 candidate files")
    parser.add_argument("--annotations", type=Path, required=True, help="ptcm-test-annotations.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="New directory for reconstructed JSON files")
    args = parser.parse_args()
    rebuild(args.candidates, args.annotations, args.output)


if __name__ == "__main__":
    main()
