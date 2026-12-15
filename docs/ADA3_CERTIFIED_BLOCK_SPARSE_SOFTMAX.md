# ADA-A3: certified block-sparse softmax

Research reference only. This document records a score-level attention
mechanism and its falsification evidence. It is not a usefulness, novelty,
hardware, or FLAT-adoption claim.

## Conjecture

Softmax never has exact zeros, so the A4/A5 support-pruning certificates
cannot drop a token while remaining identical to dense softmax. A different
mechanism is still well-defined: partition finite scores `z` into contiguous
blocks of length at most `B`, bound each block from its maximum alone, and
omit a block when a conservative L1 certificate stays inside a caller budget
`epsilon`.

Let `M = max_i z_i` and `m_b = max_{i in b} z_i` for a block `b` of length
`n_b`. The shifted terms `t_i = exp(z_i - M)` lie in `(0, 1]`. Then

- `U_b = n_b * exp(m_b - M)` upper-bounds the unnormalized mass of `b`,
- `L = sum_b exp(m_b - M)` lower-bounds the total mass `S` (one witness
  token per block),
- skipping a set `K` of blocks that do not contain a global maximum and
  renormalizing the complement produces an approximate distribution `q`
  whose distance to the exact softmax `p` satisfies
  `||p - q||_1 = 2 * S_K / S <= 2 * (sum_{b in K} U_b) / L`.

The operator never skips a top-plateau block (`m_b = M`). Remaining cold
blocks are visited in increasing `U_b` (then index) and skipped greedily
while that certificate stays at most `epsilon`.

## Falsification

- The certificate fails if any finite input yields `||p - q||_1` larger
  than `certified_l1_bound + 1e-12`, where `p` is an independently
  implemented dense stable softmax.
- Totality fails if a finite non-empty input, positive `block_size`, and
  finite non-negative `epsilon` returns an unexplained `Err`.
- Mechanistic drop-in fails if unique-needle hit@1 or equal-pair
  interpolation is lost at the tested margins while dense softmax succeeds.
  The skip rule is designed not to erase a global maximum, so a miss would
  indicate a bug rather than a quantization artifact.

## Independent oracle and cost

The oracle lives only in the crate tests: a separate max-shift / `exp` /
normalize path that never calls the block-sparse implementation. Logical
counters (`BlockSparseCost`) count scanned tokens, skipped blocks, bound
checks, and `exp` evaluations. They are not hardware measurements.

Pass 1 reads every score to form block maxima and spends one `exp` per
block on `(U_b, L)`. Pass 2 exponentiates only kept tokens. The certificate
itself needs only per-block maxima, so a later QK-box bound could replace
the exact scan; that composition is not claimed here.

## Results (native)

Native execution of the crate tests, recorded for the cycle that merged
this path. Under Miri the exhaustive grid and Gaussian survey shrink to a
qualitative slice; the figures below are native.

- Fail-closed on empty input, non-finite scores, `block_size = 0`, and
  non-finite or negative `epsilon`.
- All-equal length-8 and singleton inputs never skip; probabilities are
  uniform `1/n` or `{1}`.
- Wide gap: twelve scores at `-20` with a single `0` at index 9, `B = 4`,
  `epsilon = 1e-6` skips the two cold blocks, exponentiates 4 kept tokens,
  and keeps the needle as the unique mode with mass `> 0.999999`.
- Unique-needle hit@1 and equal-pair interpolation succeed at every tested
  margin `{0.1, 0.4, 0.6, 1, 2, 4}` with `B = 2` and `epsilon = 1e-4`.
- Exhaustive grid, lengths `1..=5`, scores in `{-3, -1, 0, 2}`, every
  block size (`6372` cases): **0** certificate violations. Tight budget
  `epsilon = 1e-3` skips in **0** cases (the largest domain gap is 5, and
  `2 exp(-5) ≈ 0.0135 > 1e-3`). Loose budget `epsilon = 5e-2` skips in
  **1567** cases.
- Iid unit Gaussians, `n = 32`, `B = 8`, 200 LCG/Box-Muller samples:
  mean skip fraction **0** at `epsilon` in `{1e-6, 1e-4, 1e-2, 1e-1}`.
  Unstructured block maxima almost never differ by the ~5 nats required
  even for a 0.1 L1 budget under the conservative `(U_b, L)` bound.
- The same draws with a `+20` spike at the midpoint: mean skip fraction
  **0.672500** at `epsilon = 1e-6` (max observed L1 `4.806604e-7` versus
  max certificate `9.975798e-7`) and **0.750000** at `epsilon` in
  `{1e-4, 1e-2, 1e-1}` (three of four blocks; max observed L1
  `2.587330e-6` versus max certificate `7.754115e-6`). Zero violations.

## Non-claims

This does not replace [`budgeted_softmax`](../crates/ada-a3-certified-softmax/src/lib.rs),
does not certify floating-point rounding of the skipped operator, does not
measure wall-clock or memory traffic, and does not promote the mechanism
to FLAT.

## Natural-trace replay (Qwen3-0.6B, A3-E3)

Setup: same frozen slice and trace as the A3-E1/E2 replays (Qwen3-0.6B revision
`c1899de2`, 16 WikiText-2 validation samples, layers 0/13/27, Q heads
0/5/10/15, positions 63/127/255/511 → 768 records, 64–512 visible keys,
`d = 128`, post-QK-norm post-RoPE vectors; ε ∈ {1e-2, 1e-4}). Provenance,
hashes and the full table: `evidence/a3-certified-softmax/e3-natural-replay-qwen3-c/`.
Replay: `cargo run --release -p ada-a5-real-qk-trace --example a3_natural_replay_c -- TRACE`.
Certificate soundness held on every checked case of this mechanism (observed L1 ≤
certificate ≤ ε; 0 violations over all 29184 cases of the five mechanism families).
Logical counts only; no wall-clock, hardware, usefulness or novelty claim.

Result (**mixed on this slice, no dot-product saving**). This operator works on
scores, so all `n` scores (`n·d` MACs) are formed before any block statistic
exists: dot MACs / dense is **1.000 by construction**. What it can save is the
second-pass `exp`/accumulation work. Mean tokens still exponentiated / n, and
`exp` evaluations / n (bound `exp`s plus kept tokens; dense softmax = 1), over
all 768 records:

| block size | ε | tokens kept / n | exp evaluations / n | layer 27 (ε = 1e-2): kept / exp |
|---|---|---|---|---|
| 8 | 1e-2 | 0.735 | 0.860 | 0.508 / 0.633 |
| 8 | 1e-4 | 0.968 | 1.093 | — |
| 16 | 1e-2 | 0.821 | 0.884 | 0.658 / 0.721 |
| 16 | 1e-4 | 0.984 | 1.046 | — |
| 32 | 1e-2 | 0.896 | 0.927 | 0.809 / 0.840 |
| 32 | 1e-4 | 0.990 | 1.022 | — |

Skipping is concentrated in layer 27 (and partly layer 0) and at ε = 1e-2; at
ε = 1e-4 almost every block is kept, and in layer 13 the bound `exp`s make the
`exp` count ≥ 1. Whether skipped tokens also avoid value-side work is not
modelled here, and the per-block statistics need one pass over all scores.
This is a descriptive result on one slice, not a net saving of the attention
cost.

Scope: one small model, 3 layers × 4 heads, n ≤ 512, prefill captures, one
slice (a second CPU capture of the same inputs gave the same table to ≤ 0.006);
longer contexts, decode steps and other models untested.

### Deterministic re-run (A3-E6)

The numbers above come from the multithreaded, non-bit-exact capture (Q/K trace `f7d05dc4...`). A3-E6 re-ran the same example on a deterministic single-thread capture taken in one pass (Q/K `7c23b20d...`, byte-identical over three captures; see `evidence/a3-certified-softmax/e6-deterministic-prefill-qwen3-f/`). Mean over the 768 records, layer "all"; the old column is the one quoted above. The verdict is unchanged; the largest change in this table is 0.0041. 0 soundness violations on the new trace.

| variant | eps | rows read (old -> new) | cost (old -> new) |
|---|---|---|---|
| block_sparse_b16 | 1e-2 | 0.8213 -> 0.8193 | 0.8838 -> 0.8818 |
| block_sparse_b32 | 1e-2 | 0.8955 -> 0.8956 | 0.9268 -> 0.9268 |
| block_sparse_b8 | 1e-2 | 0.7347 -> 0.7306 | 0.8597 -> 0.8556 |
