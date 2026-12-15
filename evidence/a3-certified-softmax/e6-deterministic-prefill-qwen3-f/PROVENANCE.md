# A3-E6 deterministic prefill re-capture and E1-E4 re-run — provenance

Scope: re-capture of the A3-E1 slice with a deterministic, single-threaded CPU
forward pass that captures Q, K and V in the **same pass**, then re-run of the
A3-E1 to A3-E4 replays (all 17 prefill-compatible mechanisms) on it.
Logical cost counters only; no wall-clock, hardware, model-quality, usefulness
or novelty claim. The earlier results are kept unchanged in
`../e1-natural-replay-qwen3/` to `../e4-natural-replay-qwen3-d/`; this folder
records the re-run and the old-vs-new comparison.

## Inputs

- Slice JSONL SHA-256 `16811cad3f28a91e37c014c9d981102c3801e0b8f24a13b29a651d2fb8085a03`
  (16 WikiText-2 validation samples, manifest `../e1-natural-replay-qwen3/slice-manifest.json`).
- Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`, bf16 weights,
  eager attention, CPU; torch 2.15.0+cpu, transformers 5.27.1, Python 3.13.5,
  x86_64 Linux (8 vCPU box, one thread used).

## Capture (`tools/capture_qwen3_prefill_qkv.py`)

- Selection identical to A3-E1: layers 0/13/27, query heads 0/5/10/15,
  positions 63/127/255/511, 512 tokens per sample (Q/K trace: 768 records,
  ADAQK01 v1, same serializer as `capture_qwen3_e4.py`); V of all 8 KV heads
  of the three layers at all 512 positions (V trace: 384 records, ADAV01 v1,
  same serializer as `capture_qwen3_e3b_v.py`). No library or format change.
- Q/K and V are recorded by two wrappers around the same eager attention call,
  so K and V of a record come from one forward pass (A3-E4 paired K and V of two
  separate passes).
- Determinism controls: OMP/MKL/OPENBLAS threads = 1 set before importing torch,
  `torch.set_num_threads(1)`, `torch.set_num_interop_threads(1)`,
  `torch.use_deterministic_algorithms(True)`, `torch.manual_seed(0)`. Capture ids
  derive from the inputs only (no timestamp). The serialized float bytes are
  produced by a numpy path instead of the per-value Python loop; both write f32
  little-endian (the ADAQK01 header differs from the old trace only by the
  capture id string).
- Command: `python tools/capture_qwen3_prefill_qkv.py --samples-jsonl slice.jsonl --qk-output qk.adaqk --v-output v.adav --metadata-json meta.json`
  (about 30 s per capture).

## Reproducibility

| capture | threads | Q/K trace SHA-256 | V trace SHA-256 |
|---|---|---|---|
| 1 (run concurrently with 2) | 1 | `7c23b20dd5dbf9cdb3776d7fc271ced42ffe8080e2842e94b47ed98bad227d40` | `6137f4d252164de1d68706f2df957e7fa7e6f2a40fa5ca5387c275ef2722f99e` |
| 2 | 1 | identical to 1 | identical to 1 |
| 3 (sequential) | 1 | identical to 1 | identical to 1 |
| control | 8 (`--torch-threads 8`) | `d9147f4932b3b352ea18331b2a5d368e5982cb838c6e7ee850164e7596073b0a` | `92dfee418935e489381c19fa11341733d8781437b5e5db352d13b76d63003be1` |

Three single-thread captures are byte-identical for both traces (Q/K 94 817 509
bytes, V 100 681 969 bytes; not committed). The 8-thread control differs from
them (its bytes also differ from the single-thread ones, as the old
multithreaded traces `f7d05dc4…`, `20c245c0…`, V `3ae8aeda…`, `9b64b23d…` differ from each other).
Tested on one host and one torch build only; bit-exactness across hosts, torch
versions or CPU kernels was not checked.

## Replay

Same examples as A3-E1 to A3-E4, unchanged:
`a3_natural_replay`, `_b`, `_c` (crate `ada-a5-real-qk-trace`, argument: the Q/K trace) and
`a3_natural_replay_d` (crate `ada-a2-real-v-trace`, arguments: Q/K trace, V trace).
All four exit 0. Outputs: `replay.txt` (A3-E1 mechanisms), `replay-b.txt`,
`replay-c.txt`, `replay-d.txt`. `comparison-old-vs-new.tsv` lists, for every
(method, epsilon) at layer "all", rows and cost of the old multithreaded trace
(`f7d05dc4…` / V `3ae8aeda…`) against the new trace, with the differences.

## Result summary

- Soundness: same number of checked cases as before (9216 / 15360 / 29184 /
  23808 for A3-E1 / E2 / E3 / E4), 0 violations. Largest observed error /
  certificate ratios: 0.485 (E1; old 0.549), 0.815 (E2; old 0.834), 0.819 (E3;
  old 0.819), 0.999 (E4, cone families; old 0.999), value_radius suffix 0.805
  (old 0.853).
- Over all 105 (method, epsilon) cells at layer "all", the largest change of
  mean rows or mean cost is 0.027 (value_radius suffix, rho = 0.5); every other
  cell moves by less than 0.007. No verdict changes.
- Layer-level means move more (largest 0.081, value_radius suffix at layer 13; next 0.016, quant_screen 8 bits at layer 27); layer-level medians of block-count mechanisms move by up to one block step (0.0625).
- Details by mechanism: `../../../docs/ADA3_RESEARCH_LEDGER.md` section "A3-E6".
