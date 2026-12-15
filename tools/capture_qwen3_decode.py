#!/usr/bin/env python3
"""Capture Qwen3 greedy-decoding Q/K vectors into the ADAQK01 trace format.

Decoding extension of tools/capture_qwen3_e4.py (same model adapter, same
record layout, same serializer contract). The ADAQK01 format needs no change:
one record is one decode step for one (layer, query head), with the query of
the new position and the full KV-cache keys of the mapped KV head
(key_start_position = 0, key_count = query_position + 1).

Protocol:
- each sample is truncated to exactly --prompt-tokens tokens (no padding);
- one prefill forward with use_cache=True (not captured);
- --steps greedy decode steps (argmax of the last logits, no sampling), each
  feeding one token; step t has query_position = prompt_tokens + t;
- the post-Q/K-norm, post-RoPE Q and the cached K seen by the eager score
  dot product are stored as little-endian f32;
- determinism controls: OMP/MKL threads = 1 (set before importing torch),
  torch.set_num_threads(1), torch.set_num_interop_threads(1),
  torch.use_deterministic_algorithms(True), torch.manual_seed(seed);
- the capture id is derived only from inputs (no timestamp), so two captures
  of the same inputs can be compared byte for byte.

V is not captured (the temporal-anchor replay only needs Q/K).
"""

from __future__ import annotations

import os

if "--torch-threads" not in " ".join(__import__("sys").argv):
    for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_name, "1")

import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_qwen3_e4 as e4  # noqa: E402

DEFAULT_LAYERS = (0, 13, 27)
DEFAULT_QUERY_HEADS = (0, 5, 10, 15)


class DecodeSession:
    def __init__(self, layers: set[int], query_heads: tuple[int, ...]) -> None:
        self.layers = layers
        self.query_heads = query_heads
        self.sample_id: str | None = None
        self.capture_position: int | None = None
        self.source_dtype: str | None = None
        self.records: list[e4.CapturedRecord] = []


def install_capture(torch: Any, qwen3_module: Any, session: DecodeSession) -> Any:
    original_eager = qwen3_module.eager_attention_forward

    def wrapper(module, query, key, value, attention_mask, **kwargs):
        layer_index = int(module.layer_idx)
        position = session.capture_position
        if session.sample_id is not None and position is not None and layer_index in session.layers:
            if query.ndim != 4 or key.ndim != 4 or query.shape[0] != 1:
                raise RuntimeError("expected batch-1 [B,H,T,D] Q/K")
            if int(query.shape[2]) != 1:
                raise RuntimeError("decode step must have exactly one query position")
            if int(key.shape[2]) != position + 1:
                raise RuntimeError(
                    f"KV cache holds {int(key.shape[2])} rows; expected {position + 1}"
                )
            dtype = str(query.dtype).removeprefix("torch.")
            if dtype != str(key.dtype).removeprefix("torch."):
                raise RuntimeError("Q and K source dtypes differ")
            if session.source_dtype is None:
                session.source_dtype = dtype
            elif session.source_dtype != dtype:
                raise RuntimeError("more than one Q/K source dtype")
            q_heads = int(query.shape[1])
            kv_heads = int(key.shape[1])
            q_per_kv = q_heads // kv_heads
            scaling = float(kwargs.get("scaling", getattr(module, "scaling", math.nan)))
            if not math.isfinite(scaling) or scaling <= 0.0:
                raise RuntimeError("attention scaling must be finite and positive")
            for q_head in session.query_heads:
                kv_head = q_head // q_per_kv
                q_cpu = query[0, q_head, 0, :].detach().to(torch.float32).cpu().contiguous()
                k_cpu = key[0, kv_head, :, :].detach().to(torch.float32).cpu().contiguous()
                session.records.append(
                    e4.CapturedRecord(
                        sample_id=session.sample_id,
                        layer_index=layer_index,
                        query_head_index=q_head,
                        kv_head_index=kv_head,
                        query_position=position,
                        key_start_position=0,
                        head_dim=int(query.shape[3]),
                        key_count=position + 1,
                        score_scale=scaling,
                        query=q_cpu,
                        keys=k_cpu,
                    )
                )
        return original_eager(module, query, key, value, attention_mask, **kwargs)

    qwen3_module.eager_attention_forward = wrapper
    return original_eager


def fast_append_tensor_f32(buffer: bytearray, tensor: Any) -> None:
    array = tensor.reshape(-1).numpy()
    import numpy as np

    if not np.isfinite(array).all():
        raise ValueError("non-finite Q/K value encountered during serialization")
    buffer += array.astype("<f4", copy=False).tobytes()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-jsonl", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metadata-json", required=True, type=Path)
    parser.add_argument("--model-id", default=e4.DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=e4.DEFAULT_MODEL_REVISION)
    parser.add_argument("--layers", default=",".join(map(str, DEFAULT_LAYERS)))
    parser.add_argument("--query-heads", default=",".join(map(str, DEFAULT_QUERY_HEADS)))
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=1,
        help="intra-op threads (default 1; >1 only for the reproducibility control)",
    )
    parser.add_argument("--capture-id", default=None)
    args = parser.parse_args()
    layers = e4.parse_int_list(args.layers, "layers")
    query_heads = e4.parse_int_list(args.query_heads, "query-heads")
    if args.prompt_tokens <= 0 or args.steps <= 0 or args.max_samples <= 0:
        parser.error("--prompt-tokens, --steps and --max-samples must be positive")

    samples = e4.load_samples(args.samples_jsonl)[: args.max_samples]
    samples_sha = e4.sha256_file(args.samples_jsonl)

    import numpy  # noqa: F401
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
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

    session = DecodeSession(set(layers), query_heads)
    original_eager = install_capture(torch, modeling_qwen3, session)
    generated: dict[str, list[int]] = {}
    try:
        with torch.inference_mode():
            for sample in samples:
                encoded = tokenizer(
                    sample.text,
                    return_tensors="pt",
                    add_special_tokens=True,
                    truncation=True,
                    max_length=args.prompt_tokens,
                    padding=False,
                )
                input_ids = encoded["input_ids"]
                if int(input_ids.shape[1]) != args.prompt_tokens:
                    raise RuntimeError(f"sample {sample.sample_id!r} is shorter than the prompt")
                cache = DynamicCache(config=model.config)
                session.sample_id = sample.sample_id
                session.capture_position = None
                out = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                next_token = int(out.logits[0, -1].argmax())
                tokens: list[int] = []
                for step in range(args.steps):
                    tokens.append(next_token)
                    session.capture_position = args.prompt_tokens + step
                    out = model(
                        input_ids=torch.tensor([[next_token]], dtype=input_ids.dtype),
                        past_key_values=cache,
                        use_cache=True,
                    )
                    cache = out.past_key_values
                    next_token = int(out.logits[0, -1].argmax())
                session.sample_id = None
                session.capture_position = None
                generated[sample.sample_id] = tokens
    finally:
        modeling_qwen3.eager_attention_forward = original_eager

    expected = len(samples) * len(layers) * len(query_heads) * args.steps
    if len(session.records) != expected:
        raise RuntimeError(f"captured {len(session.records)} records; expected {expected}")

    selection = {
        "mode": "greedy_decode",
        "layers": list(layers),
        "query_heads": list(query_heads),
        "max_samples": args.max_samples,
        "prompt_tokens": args.prompt_tokens,
        "steps": args.steps,
        "seed": args.seed,
    }
    selection_sha = hashlib.sha256(
        json.dumps(selection, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    capture_id = args.capture_id or f"qwen3-decode-{samples_sha[:12]}-{selection_sha[:12]}"

    e4.append_tensor_f32 = fast_append_tensor_f32
    trace = e4.serialize_trace(
        session.records,
        args.model_id,
        args.revision,
        args.model_id,
        args.revision,
        capture_id,
        session.source_dtype or "unknown",
    )
    args.output.write_bytes(trace)
    trace_sha = hashlib.sha256(trace).hexdigest()
    tokens_sha = hashlib.sha256(
        json.dumps(generated, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    metadata = {
        "format": "ADAQK01\\0",
        "format_version": e4.TRACE_VERSION,
        "capture_id": capture_id,
        "model_id": args.model_id,
        "model_revision": args.revision,
        "source_dtype": session.source_dtype,
        "tensor_stage": e4.TENSOR_STAGE,
        "selection": selection,
        "sample_ids": [s.sample_id for s in samples],
        "samples_jsonl": args.samples_jsonl.name,
        "samples_sha256": samples_sha,
        "record_count": len(session.records),
        "generated_token_ids": generated,
        "generated_tokens_sha256": tokens_sha,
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
        "trace_file": args.output.name,
        "trace_sha256": trace_sha,
    }
    args.metadata_json.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print("capture_status=complete")
    print(f"capture_id={capture_id}")
    print(f"record_count={len(session.records)}")
    print(f"generated_tokens_sha256={tokens_sha}")
    print(f"trace_sha256={trace_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
