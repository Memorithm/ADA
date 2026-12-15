# ADA-A3 mean-centered Cauchy–Schwarz certified softmax (research, mixed/limited)

Status: research reference, **ADAPT / mixed**. Not a production runtime, no
hardware measurement, no novelty claim (no prior-art review; mean-centering
before norm bounds is a standard trick in maximum-inner-product search).

## Conjecture

With key mean `μ` and `c_i = k_i − μ`: `z_i = s⟨q,μ⟩ + s⟨q,c_i⟩ ≤ s⟨q,μ⟩ + s‖q‖‖c_i‖`.
Real keys often share a large common component, so `‖c_i‖ ≪ ‖k_i‖` and the
centered bound can be far tighter than plain `s‖q‖‖k_i‖`. Use
`b_i = min(plain, centered)`, visit keys by per-query descending `b_i`
(non-MAC sort), stop at `2T/(S+T) ≤ ε`, `T = Σ_unread exp(b_i − m)`.
Extra cost: one `⟨q,μ⟩` dot (`d` MACs). Rounding slack added to cover the
computed mean/centered rows (catastrophic cancellation tested).

Falsification: L1 vs independent dense softmax > certificate + 1e-12; or no
regime where net MACs/dense < norm_sum.

## Implementation

`crates/ada-a3-certified-softmax/src/centered.rs`:
`certified_centered_softmax[_accounted]`, `CenteredCost` (prefill norms,
`extra_query_macs`, per-query sorted keys, key rows read, exp counts).
Oracle: `dense_qk_scores` dense stable softmax.

## Results (debug build, deterministic seeds)

- Certificate: exhaustive grid (1020 cases), 4×3×4×30 random offset/heavy-tail
  sweeps, ±1e9 offset cancellation case: 0 violations.
- Designed witness (offset (30,30) common, one outlier needle): centered reads 1
  row, norm_sum reads 64/64.
- n=256, d=64, keys = offset·N(0,I) + e^{0.5 N}·N(0,I), Gaussian q; net MACs/dense
  incl. `⟨q,μ⟩` vs norm_sum rows/dense:

| offset | scale | ε | centered | norm_sum |
|---|---|---|---|---|
| 0 | .125 | 1e-2 | 0.996 | 0.992 |
| 0 | .5 | 1e-2 | 0.931 | 0.928 |
| 0.5 | .5 | 1e-2 | 0.932 | 0.974 |
| 1 | .5 | 1e-2 | 0.929 | 0.999 |
| 2 | .5 | 1e-2 | 0.924 | 1.000 |
| any | .125 | 1e-2 | ≈1.00 | ≈1.00 |
| any | .125 | 1e-4 | 1.004 | 1.000 |

## Verdict

Valid certificate. Centered bound removes the common-offset penalty (norm_sum
degrades to 1.0 as offset grows; centered stays ≈ offset-0 level), a
7–8 % MAC saving only at scale 0.5/ε=1e-2; no gain at low scale or tight ε and
up to +0.4 % overhead there (the `μ` dot). Not measured: real Q/K traces
(where offsets are real but q is correlated with them), hardware. Gain bounded
by softmax concentration, as in prior cycles.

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

Result (**negative on this slice**): **100 % of key rows** read on every record
at both ε in every layer; MACs / dense = **1.0073** (mean; median 1.0078): the
only change from dense is the extra `⟨q,μ⟩` dot (`d` MACs, i.e. `1/n`).
Centering did not tighten the bound enough to skip any row; the reason was not
analysed beyond this count.

Scope: one small model, 3 layers × 4 heads, n ≤ 512, prefill captures, one
slice (a second CPU capture of the same inputs gave the same table to ≤ 0.01);
longer contexts, decode steps and other models untested.

### Deterministic re-run (A3-E6)

The numbers above come from the multithreaded, non-bit-exact capture (Q/K trace `f7d05dc4...`). A3-E6 re-ran the same example on a deterministic single-thread capture taken in one pass (Q/K `7c23b20d...`, byte-identical over three captures; see `evidence/a3-certified-softmax/e6-deterministic-prefill-qwen3-f/`). Mean over the 768 records, layer "all"; the old column is the one quoted above. The verdict is unchanged; the largest change in this table is 0.0000. 0 soundness violations on the new trace.

| variant | eps | rows read (old -> new) | cost (old -> new) |
|---|---|---|---|
| centered | 1e-2 | 1.0000 -> 1.0000 | 1.0073 -> 1.0073 |
