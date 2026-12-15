# ADA-A3 two-stage rank lazy-refinement softmax (research, NEGATIVE)

Status: research reference, **REJECT as a cost improvement** (sound, but never beats the
best single-rank screen). Not a production runtime, no hardware measurement, no novelty
claim (no prior-art review; multi-resolution/cascaded partial-distance bounds are classical).

## Conjecture

Single-rank screening (#82) pays `n·r` MACs for all keys. Screen with rank `r1` (`n·r1`),
refine a key to rank `r2 > r1` only when it reaches the top of the bound frontier
(`r2−r1` extra MACs, first `r1` coefficients reused as a prefix), then complete exactly
(`d` MACs). Falsification: certificate violation vs dense oracle, or no regime where
two-stage MACs/dense < best single-rank MACs/dense.

## Soundness

Both `h¹ᵢ` and `h²ᵢ` are valid score upper bounds for ANY basis (same derivation as
`reduced_rank`), hence so is `min(h¹ᵢ, h²ᵢ)`. Stop rule `2T/(S+T) ≤ ε`, `T = Σ_{unread}
e^{bound}` recomputed each step (positive terms, no cancellation).

## Implementation

`crates/ada-a3-certified-softmax/src/two_stage.rs`: `certified_two_stage_softmax_accounted`,
`TwoStageCost` (stage-1, stage-2, completion MACs, refinements, prefill, dense, and the
non-MAC frontier scan work: `n` per step in this reference — a real implementation would
use a heap; excluded from MAC totals).

## Tests (all pass)

Independent dense oracle; invalid input rejection; full-rank identity at ε=0 ≡ dense;
equal ranks ≡ single-stage rows/probabilities; 250 garbage-basis draws (random, singular,
1e-3/50 magnitude, stale) × ε∈{0,1e-4,1e-2,.3}: 0 violations; 150 adversarial draws
(hidden rotation, ×1000 outlier, duplicate, near-zero query) × 4 ε: 0 violations; cost
identities (`stage1=n·r1`, `stage2=refinements·(r2−r1)`, `completion=rows·d`).

## Results (synthetic, logical MACs, same generator as reduced-rank doc)

Best single rank r∈{2,4,8,16,32} vs best pair (r1,r2)∈{(2,8),(2,16),(4,16),(4,32),(8,32)},
each chosen post hoc per cell (equally optimistic). 10 draws (n=256), 4 draws (n=4096).
MACs/dense includes projection, residual norm, screening, refinement, completion; excludes prefill.

| n | decay | aligned | ε | std | best single | best two-stage |
|---|---|---|---|---|---|---|
| 256 | .15 | yes | 1e-2 | 3 | r=8 **0.654** | (2,8) 0.672 |
| 256 | .15 | no | 1e-2 | 3 | r=16 0.912 | (2,16) 0.913 |
| 256 | .05 | yes | 1e-2 | 3 | r=16 1.015 | (2,16) 1.015 |
| 4096 | .15 | yes | 1e-2 | 3 | r=8 **0.618** | (2,16) 0.628 |
| 4096 | .15 | no | 1e-2 | 3 | r=16 0.719 | (2,16) 0.720 |
| 4096 | .05 | yes | 1e-2 | 3 | r=32 0.955 | (4,32) 0.956 |
| all flat/tight-ε/weak-anisotropy cells | | | | | 1.008–1.039 | 1.009–1.160 |

Full 24-row output: `cargo test --release -p ada-a3-certified-softmax
two_stage::tests::print_results_table -- --ignored --nocapture`.

## Verdict

**Negative.** Two-stage was never better than the best single rank in any of 24 cells
(equal within 0.01 in the winning regimes, up to +0.13 worse where screening does not
pay). Reason: in the winning regime, almost every key that reaches the frontier must be
completed anyway, so refinement is mostly wasted `r2−r1` MACs, while the low `r1` bound is
too loose to prune the tail on its own. The frontier is the bottleneck, not bound
tightness per key. Not tested: real Q/K traces (still unavailable), basis staleness,
hardware. Logical MACs ≠ physical performance.

## Next

1. Real Q/K traces (alignment, peakedness) gate all screening work.
2. Sorted-tail softmax / adaptive witnesses; or move away from certified skipping to
   a different mechanism class (e.g. exact-with-shared-state across queries).

## Natural-trace replay (Qwen3-0.6B, A3-E2)

Setup: same frozen slice and trace as the A3-E1 replay (Qwen3-0.6B revision
`c1899de2`, 16 WikiText-2 validation samples, layers 0/13/27, Q heads
0/5/10/15, positions 63/127/255/511 → 768 records, 64–512 visible keys,
`d = 128`, post-QK-norm post-RoPE vectors; ε ∈ {1e-2, 1e-4}). Provenance,
hashes and the full table: `evidence/a3-certified-softmax/e2-natural-replay-qwen3-b/`.
Replay: `cargo run --release -p ada-a5-real-qk-trace --example a3_natural_replay_b -- TRACE`.
Certificate soundness held on every checked case of this mechanism (observed L1 ≤
certificate ≤ ε; 0 violations over all 15360 cases of the four mechanisms).
Logical counts only; no wall-clock, hardware, usefulness or novelty claim.

Result (**negative on this slice**). Per-query MACs / dense (mean over 768
records, prefill excluded, basis = leading PCA rows of each record's visible
keys), exactly the rank pairs of the synthetic study:

| (r1, r2) | ε = 1e-2 | ε = 1e-4 | rows completed (ε = 1e-2) |
|---|---|---|---|
| (2, 8) | 1.124 | 1.125 | 0.9994 |
| (2, 16) | 1.254 | 1.257 | 0.9969 |
| (4, 16) | 1.255 | 1.258 | 0.9969 |
| (4, 32) | 1.506 | 1.539 | 0.9622 |
| (8, 32) | 1.509 | 1.542 | 0.9623 |
| best pair per record (post hoc) | 1.124 | 1.125 | 0.9982 |

No pair beats dense on average in any layer or ε. The values are within 0.005 of
the single-rank `reduced_rank` replay of A3-E1 at the same `r2` (e.g. 1.254 vs
1.254 for `r2 = 16`), so on this slice the second stage neither helps nor
hurts beyond what the screen already costs, consistent with the document's
synthetic finding that the frontier, not per-key bound tightness, is the
bottleneck.

Scope: one small model, 3 layers × 4 heads, n ≤ 512, prefill captures, one
slice (a second CPU capture of the same inputs gave the same table to ≤ 0.01);
longer contexts, decode steps and other models untested.

### Deterministic re-run (A3-E6)

The numbers above come from the multithreaded, non-bit-exact capture (Q/K trace `f7d05dc4...`). A3-E6 re-ran the same example on a deterministic single-thread capture taken in one pass (Q/K `7c23b20d...`, byte-identical over three captures; see `evidence/a3-certified-softmax/e6-deterministic-prefill-qwen3-f/`). Mean over the 768 records, layer "all"; the old column is the one quoted above. The verdict is unchanged; the largest change in this table is 0.0003. 0 soundness violations on the new trace.

| variant | eps | rows read (old -> new) | cost (old -> new) |
|---|---|---|---|
| two_stage_r2_16 | 1e-2 | 0.9969 -> 0.9969 | 1.2540 -> 1.2539 |
| two_stage_r2_8 | 1e-2 | 0.9994 -> 0.9994 | 1.1244 -> 1.1243 |
| two_stage_r4_16 | 1e-2 | 0.9969 -> 0.9969 | 1.2547 -> 1.2546 |
| two_stage_r4_32 | 1e-2 | 0.9622 -> 0.9625 | 1.5061 -> 1.5063 |
| two_stage_r8_32 | 1e-2 | 0.9623 -> 0.9625 | 1.5089 -> 1.5091 |
