#!/usr/bin/env python3
"""Deterministically rebuild the A5-E4 WikiText-2 natural-text slice.

Implements the selection rule frozen in docs/A5_E4_REAL_QK_TRACE_PROTOCOL.md
("Frozen natural-corpus qualification slice"):

1. split the 3760 validation rows into 16 contiguous strata at floor(i*3760/16);
2. start each stratum at its first non-empty row;
3. append successive non-empty rows in source order (raw text, concatenated);
4. stop once the frozen Qwen3 tokenizer (add_special_tokens=True,
   truncation=True, max_length=512) reaches 512 tokens.

The selected row intervals are checked against the frozen protocol list. The
JSONL byte serialization of the original E4 run was not committed, so the
output bytes of this script are their own identity: the script prints the
JSONL SHA-256 and writes a manifest with per-sample hashes. Inputs are pinned
by immutable revisions and the source parquet SHA-256.

Usage:
    build_e4_wikitext_slice.py --parquet PATH --tokenizer PATH_OR_ID --output OUT.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SOURCE_SHA256 = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
TOKENIZER_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SOURCE_ROWS = 3760
STRATA = 16
MAX_TOKENS = 512
FROZEN_INTERVALS = [
    (1, 10), (235, 247), (470, 478), (705, 713), (940, 949), (1175, 1188),
    (1411, 1423), (1645, 1653), (1880, 1882), (2115, 2123), (2352, 2360),
    (2585, 2603), (2821, 2823), (3055, 3063), (3290, 3298), (3527, 3534),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    source_sha = sha256_bytes(args.parquet.read_bytes())
    if source_sha != SOURCE_SHA256:
        print(f"source parquet SHA-256 mismatch: {source_sha}", file=sys.stderr)
        return 1
    rows = pq.read_table(args.parquet).column("text").to_pylist()
    if len(rows) != SOURCE_ROWS:
        print(f"unexpected row count {len(rows)}", file=sys.stderr)
        return 1
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=TOKENIZER_REVISION)

    lines = []
    manifest = []
    for stratum in range(STRATA):
        row = stratum * SOURCE_ROWS // STRATA
        while rows[row].strip() == "":
            row += 1
        first = row
        parts: list[str] = []
        while True:
            if rows[row].strip() != "":
                parts.append(rows[row])
            text = "".join(parts)
            ids = tokenizer(text, add_special_tokens=True, truncation=True, max_length=MAX_TOKENS)["input_ids"]
            if len(ids) >= MAX_TOKENS:
                break
            row += 1
        if (first, row) != FROZEN_INTERVALS[stratum]:
            print(f"stratum {stratum}: rows {first}..{row} differ from frozen protocol", file=sys.stderr)
            return 1
        sample_id = f"wikitext2-raw-val-{stratum:02d}"
        line = json.dumps({"sample_id": sample_id, "text": text}, ensure_ascii=False)
        lines.append(line)
        manifest.append({
            "sample_id": sample_id,
            "first_row": first,
            "last_row": row,
            "text_sha256": sha256_bytes(text.encode("utf-8")),
        })

    payload = ("\n".join(lines) + "\n").encode("utf-8")
    args.output.write_bytes(payload)
    manifest_doc = {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "split": "validation",
        "dataset_revision": DATASET_REVISION,
        "source_sha256": SOURCE_SHA256,
        "tokenizer_revision": TOKENIZER_REVISION,
        "jsonl_sha256": sha256_bytes(payload),
        "samples": manifest,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"jsonl_sha256={manifest_doc['jsonl_sha256']}")
    print(f"manifest_sha256={sha256_bytes(manifest_path.read_bytes())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
