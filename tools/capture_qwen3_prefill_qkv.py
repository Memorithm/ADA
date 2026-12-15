#!/usr/bin/env python3
"""Deterministic single-pass prefill capture of Qwen3 Q, K and V (ADAQK01 + ADAV01).

Re-capture of the A3-E1 slice with the determinism controls of
tools/capture_qwen3_decode.py and with the Q/K trace and the V trace taken from
the SAME forward pass of every sample (the earlier A3-E4 pairing used two
separate multithreaded passes).

- Q/K: same selection and record layout as tools/capture_qwen3_e4.py (layers
  0/13/27, query heads 0/5/10/15, positions 63/127/255/511, post-norm post-RoPE
  Q, visible keys [0, position]), written with that script's serializer.
- V: same layout as tools/capture_qwen3_e3b_v.py (pre-repeat_kv V of every
  physical KV head of the selected layers, all sequence positions), written
  with that script's serializer.
- Determinism: OMP/MKL/OPENBLAS threads = 1 set before importing torch,
  torch.set_num_threads(1), torch.set_num_interop_threads(1),
  torch.use_deterministic_algorithms(True), torch.manual_seed(seed).
- Capture ids derive from inputs only (no timestamp).
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_qwen3_e3b_v as e3v  # noqa: E402
import capture_qwen3_e4 as e4  # noqa: E402


def fast_append(buffer: bytearray, tensor: Any) -> None:
    import numpy as np

    array = tensor.reshape(-1).numpy()
    if not np.isfinite(array).all():
        raise ValueError("non-finite value encountered during serialization")
    buffer += array.astype("<f4", copy=False).tobytes()


def install_value_capture(
    torch: Any, qwen3_module: Any, session: e4.CaptureSession, records: list, layers: set[int]
) -> Any:
    inner = qwen3_module.eager_attention_forward
    seen: set[tuple[str, int, int]] = set()

    def wrapper(module, query, key, value, attention_mask, **kwargs):
        layer_index = int(module.layer_idx)
        sample_id = session.current_sample_id
        if sample_id is not None and layer_index in layers:
            if value.ndim != 4 or value.shape[0] != 1:
                raise RuntimeError("expected batch-1 [B,H,T,D] V")
            if int(value.shape[2]) != session.expected_sequence_length:
                raise RuntimeError("V length differs from tokenizer input")
            if int(value.shape[1]) != int(key.shape[1]):
                raise RuntimeError("V and K head counts differ")
            for kv_head in range(int(value.shape[1])):
                identity = (sample_id, layer_index, kv_head)
                if identity in seen:
                    raise RuntimeError(f"duplicate V identity: {identity}")
                seen.add(identity)
                records.append(
                    e3v.CapturedValueRecord(
                        sample_id=sample_id,
                        layer_index=layer_index,
                        kv_head_index=kv_head,
                        value_start_position=0,
                        value_count=int(value.shape[2]),
                        head_dim=int(value.shape[3]),
                        values=value[0, kv_head].detach().to(torch.float32).cpu().contiguous(),
                    )
                )
        return inner(module, query, key, value, attention_mask, **kwargs)

    qwen3_module.eager_attention_forward = wrapper
    return inner


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-jsonl", required=True, type=Path)
    parser.add_argument("--qk-output", required=True, type=Path)
    parser.add_argument("--v-output", required=True, type=Path)
    parser.add_argument("--metadata-json", required=True, type=Path)
    parser.add_argument("--model-id", default=e4.DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=e4.DEFAULT_MODEL_REVISION)
    parser.add_argument("--layers", default="0,13,27")
    parser.add_argument("--query-heads", default="0,5,10,15")
    parser.add_argument("--positions", default="63,127,255,511")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=1,
        help="intra-op threads (default 1; >1 only for a reproducibility control)",
    )
    args = parser.parse_args()
    layers = e4.parse_int_list(args.layers, "layers")
    query_heads = e4.parse_int_list(args.query_heads, "query-heads")
    positions = e4.parse_int_list(args.positions, "positions")

    samples = e4.load_samples(args.samples_jsonl)
    samples_sha = e4.sha256_file(args.samples_jsonl)

    import numpy  # noqa: F401
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers.models.qwen3.modeling_qwen3 as modeling_qwen3

    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=args.revision,
        attn_implementation="eager",
        dtype=torch.bfloat16,
    )
    e4.validate_model_config(model.config, layers, query_heads)
    model.eval()
    model.to("cpu")

    session = e4.CaptureSession(set(layers), query_heads, positions)
    v_records: list = []
    original = e4.install_qwen3_capture(torch, modeling_qwen3, session)
    install_value_capture(torch, modeling_qwen3, session, v_records, set(layers))
    try:
        with torch.inference_mode():
            for sample in samples:
                encoded = tokenizer(
                    sample.text,
                    return_tensors="pt",
                    add_special_tokens=True,
                    truncation=True,
                    max_length=args.max_tokens,
                    padding=False,
                )
                length = int(encoded["input_ids"].shape[1])
                if length <= max(positions):
                    raise RuntimeError(f"sample {sample.sample_id!r} has only {length} tokens")
                session.begin_sample(sample.sample_id, length)
                model(**encoded, use_cache=False, output_attentions=False)
                session.end_sample()
    finally:
        modeling_qwen3.eager_attention_forward = original

    expected_qk = len(samples) * len(layers) * len(query_heads) * len(positions)
    expected_v = len(samples) * len(layers) * int(model.config.num_key_value_heads)
    if len(session.records) != expected_qk or len(v_records) != expected_v:
        raise RuntimeError(
            f"captured {len(session.records)} Q/K and {len(v_records)} V records; "
            f"expected {expected_qk} and {expected_v}"
        )

    selection = {
        "mode": "prefill_qkv_same_pass",
        "layers": list(layers),
        "query_heads": list(query_heads),
        "positions": list(positions),
        "max_tokens": args.max_tokens,
        "seed": args.seed,
    }
    selection_sha = hashlib.sha256(
        json.dumps(selection, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    cid = f"qwen3-prefill-qkv-{samples_sha[:12]}-{selection_sha[:12]}"

    e4.append_tensor_f32 = fast_append
    e3v.append_tensor_f32 = fast_append
    qk_bytes = e4.serialize_trace(
        session.records,
        args.model_id,
        args.revision,
        args.model_id,
        args.revision,
        cid + "-qk",
        session.source_dtype or "unknown",
    )
    v_bytes = e3v.serialize_trace(
        v_records,
        args.model_id,
        args.revision,
        args.model_id,
        args.revision,
        cid + "-v",
        session.source_dtype or "unknown",
    )
    args.qk_output.write_bytes(qk_bytes)
    args.v_output.write_bytes(v_bytes)
    qk_sha = hashlib.sha256(qk_bytes).hexdigest()
    v_sha = hashlib.sha256(v_bytes).hexdigest()
    metadata = {
        "capture_id": cid,
        "model_id": args.model_id,
        "model_revision": args.revision,
        "source_dtype": session.source_dtype,
        "selection": selection,
        "samples_jsonl": args.samples_jsonl.name,
        "samples_sha256": samples_sha,
        "sample_count": len(samples),
        "qk_record_count": len(session.records),
        "v_record_count": len(v_records),
        "determinism": {
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "device": "cpu",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "qk_trace_file": args.qk_output.name,
        "qk_trace_sha256": qk_sha,
        "v_trace_file": args.v_output.name,
        "v_trace_sha256": v_sha,
    }
    args.metadata_json.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print("capture_status=complete")
    print(f"capture_id={cid}")
    print(f"qk_records={len(session.records)} v_records={len(v_records)}")
    print(f"qk_trace_sha256={qk_sha}")
    print(f"v_trace_sha256={v_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
