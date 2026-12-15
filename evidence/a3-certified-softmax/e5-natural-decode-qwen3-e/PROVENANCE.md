# A3-E5 natural decoding replay (part 5) — provenance

Scope: a deterministic CPU greedy-decoding Q/K capture of Qwen3-0.6B on four
prompts of the frozen WikiText-2 validation slice, a bit-exact reproducibility
check of that capture, and an algorithmic replay of `temporal_anchor` on it.
Logical cost counters only; no wall-clock, hardware, model-quality, usefulness
or novelty claim.

## Inputs

- Slice JSONL: the A3-E1 slice, SHA-256 `16811cad3f28a91e37c014c9d981102c3801e0b8f24a13b29a651d2fb8085a03`
  (manifest: `../e1-natural-replay-qwen3/slice-manifest.json`). Only its first
  four samples are used (`wikitext2-raw-val-00` to `-03`).
- Model and tokenizer: `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca`,
  bf16 weights, eager attention, CPU; torch 2.15.0+cpu, transformers 5.27.1,
  Python 3.13.5, x86_64 Linux (8 vCPU).

## Capture protocol (`tools/capture_qwen3_decode.py`)

- Each prompt is the first 128 tokens of the sample (no padding, batch 1).
- One prefill forward with the KV cache on (not captured), then 48 greedy
  steps (argmax, no sampling); step t feeds one token at position 128 + t.
- At every decode step, for layers 0/13/27 and query heads 0/5/10/15, the
  post-norm post-RoPE query of the new position and the full cached keys of
  the mapped KV head (129 to 176 rows × 128) are stored as f32.
- Format: unchanged ADAQK01 v1. One record = one (sample, layer, query head,
  decode position); `key_start_position = 0`, `key_count = query_position + 1`.
  2304 records = 4 samples × 3 layers × 4 heads × 48 steps. No library change.
- V is not captured (the temporal-anchor replay uses Q/K only).
- Determinism controls: `OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 1`
  set before importing torch, `torch.set_num_threads(1)`,
  `torch.set_num_interop_threads(1)`, `torch.use_deterministic_algorithms(True)`,
  `torch.manual_seed(0)` (greedy decoding draws no random numbers). The
  capture id is derived from the inputs only (no timestamp).

Command (twice concurrently, then once more sequentially):

```
python tools/capture_qwen3_decode.py --samples-jsonl slice.jsonl \
  --output decode.adaqk --metadata-json decode.meta.json
```

## Reproducibility

| capture | threads | trace SHA-256 | generated tokens SHA-256 |
|---|---|---|---|
| 1 | 1 | `d05008ccec35c05f0d54cf71f085dd676579927e8c62583ba638deae34c5d2b7` | `dddda983…` |
| 2 (concurrent with 1) | 1 | `d05008ccec35c05f0d54cf71f085dd676579927e8c62583ba638deae34c5d2b7` | `dddda983…` |
| 3 (sequential) | 1 | `d05008ccec35c05f0d54cf71f085dd676579927e8c62583ba638deae34c5d2b7` | `dddda983…` |
| control | 8 (`--torch-threads 8`; OMP/MKL env not forced; deterministic flag and interop = 1 kept) | `b142c619f9242112c98cd40e8111795ee6758ea1962b4c49fe1dafe8b211177c` | `7e2aba2f…` |

The three single-thread captures are byte-identical (181 232 861 bytes, not
committed). The 8-thread control differs: 1856 of 2304 records have a different
query; at the first decode step (before any token divergence) layer 0 Q is
identical and K differs in 0.02 % of entries (max relative difference 6e-5),
while layers 13 and 27 differ in 87-89 % of K entries (max relative difference
0.14 and 0.08 of the largest |K|). The greedy continuation diverges for three of
four prompts (first differing token at step 2, 7 and 47; 42, 37 and 1 of 48
tokens differ). This is consistent with the non-bit-exact multi-threaded
prefill captures of A3-E1 to A3-E4 coming from thread-dependent reduction
order, but only this one host, torch build and thread count were tested;
bit-exactness across hosts, torch versions or CPU kernels was not checked.

Files: `capture-metadata.json` (capture 1, including generated token ids),
`capture-control-8threads-metadata.json`, `replay.txt` (capture 1; capture 2
gives a byte-identical replay), `replay-control-8threads.txt`.

## Replay

`cargo run --release -p ada-a5-real-qk-trace --example a3_natural_replay_e -- decode.adaqk`
(under 1 s). The trace passes `validate_unique_record_identities` (#112).
Records are grouped into 48 sequences (sample × layer × query head) of 48
consecutive steps; the cached keys of consecutive steps were checked to be
bit-identical prefixes (0 mismatches). One `TemporalAnchorScreen` per sequence
and ε ∈ {1e-2, 1e-4}. Oracle: dense f64 softmax over the cached keys; a case is
a violation if the certificate exceeds ε or the observed L1 error exceeds the
certificate (slack 1e-9). Cost = (anchor-distance MACs + completion MACs) /
(n·d); integrity-guard reads, sort and transcendental work excluded. Step 0 of
each sequence has no anchors ("cold") and is reported apart from steps 1-47
("warm").

## Result summary

4608 checked cases, 0 violations, 0 step failures (also on the 8-thread
control). Warm steps: mean rows completed 1.0000 at both ε (minimum 0.994 at
ε = 1e-2, one layer-13 step), mean MACs / dense 1.0066 (max 1.012), no warm
step below dense. Consecutive queries of one head move a lot: mean relative
step ‖q_t − q_(t−1)‖/‖q_t‖ = 0.76 / 0.62 / 0.36 and mean cosine 0.71 / 0.80 /
0.94 for layers 0 / 13 / 27.

Limits: one small model, 4 prompts of 128 tokens, 48 greedy steps (n ≤ 176),
3 layers × 4 heads, CPU bf16, one host.
