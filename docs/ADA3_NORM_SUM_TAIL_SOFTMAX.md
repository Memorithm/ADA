# ADA-A3 norm-order softmax with per-key tail sum (research)

Status: research reference, not production; no novelty claim (no prior-art review).

## Conjecture

The norm-ordered early-termination certificate (`norm_order.rs`) bounds the unread mass by
`(n−j)·exp(B_j − m)` with `B_j` the bound of the *largest* unread norm. Replacing it with the
per-key sum `Σ_{r≥j} exp(b_r − m)` (suffix log-sum-exp over the norm-sorted bounds, no MACs) is
valid and never looser, so the scan stops no later. Falsification: any L1 violation versus a dense
oracle, or any case where it reads more rows than `norm_order`.

## Implementation / evidence

`crates/ada-a3-certified-softmax/src/norm_sum.rs`. Log-domain suffix table (overflow-safe),
1e-9 relative slack on the tail. Independent oracle: dense stable softmax from scalar dots.
Tests: invalid inputs, exhaustive grid (1020 cases, 0 violations), heavy-tailed random sweeps,
extreme-bound (key norm ×1000, scales up to 8) sweep, and a dominance test (reads ≤ norm_order in
every draw; strictly fewer in 136 draws). Heavy loops reduced under `cfg!(miri)`.

## Measurements (n=256, d=64, 40 draws, fraction of rows read; sum / norm_order)

| key log-norm σ | scale | ε | sum | order |
|---|---|---|---|---|
| 0.5 | .125 | 1e-2 | 0.999 | 0.999 |
| 0.5 | .5 | 1e-2 | 0.890 | 0.911 |
| 1 | .125 | 1e-2 | 0.660 | 0.715 |
| 1 | .5 | 1e-2 | 0.371 | 0.403 |
| 1 | .125 | 1e-4 | 0.759 | 0.793 |
| 1.5 | .125 | 1e-2 | 0.204 | 0.241 |
| 1.5 | .5 | 1e-2 | 0.122 | 0.127 |
| 1.5 | .125 | 1e-4 | 0.186 | 0.211 |

Cost: saves up to ~5.5 points of key-row reads (d MACs each); adds a per-query `2n` exp/ln table
(`bound_table_evaluations`, no MACs). Logical counts only; no hardware claim. With equal key norms
it gains nothing (bound is still loose; ≈1.0).

## Verdict

**Small positive, ADAPT-level.** A strictly dominant, cheap refinement of an existing
certificate, worth 0–8 % relative fewer rows in heavy-tailed-norm regimes; does not fix the
Cauchy–Schwarz looseness. Not tested: real Q/K traces, hardware.

## Natural-trace replay (Qwen3-0.6B, A3-E1)

Setup: Qwen3-0.6B (revision `c1899de2`), 16 WikiText-2 validation samples
(frozen E4 row intervals), layers 0/13/27, Q heads 0/5/10/15, query positions
63/127/255/511 → 768 records with 64–512 visible keys, `d = 128`, post-QK-norm
post-RoPE vectors; ε ∈ {1e-2, 1e-4}. Provenance, hashes and the full table:
`evidence/a3-certified-softmax/e1-natural-replay-qwen3/`. Replay:
`cargo run --release -p ada-a5-real-qk-trace --example a3_natural_replay -- TRACE`.
Certificate soundness held on all 9216 checked cases (observed L1 ≤ certificate ≤ ε).
Measured trace geometry: logit std 2.2–2.9 (mean per layer); key-norm
coefficient of variation 0.27 / 0.05 / 0.12 (layers 0/13/27); the Cauchy–Schwarz
logit bound `scale·‖q‖·max‖k‖` exceeds the true max logit by a median 678 / 35 /
98 logits.

Result (**negative on this slice**): The tail-sum refinement read **100 % of key rows** on
every record at both ε (mean and median rows fraction 1.0000 in every layer).
The Cauchy–Schwarz norm bound is tens to hundreds of logits above the real
maximum, so no norm-ordered tail can ever be certified negligible; Qwen3's
Q/K RMS normalization also leaves little norm spread (CV 0.05–0.27). The
synthetic gains above depended on log-normal key norms that this model does
not exhibit. Scope: one small model, 3 layers × 4 heads, n ≤ 512, prefill
captures; other models/longer contexts untested.

### Deterministic re-run (A3-E6)

The numbers above come from the multithreaded, non-bit-exact capture (Q/K trace `f7d05dc4...`). A3-E6 re-ran the same example on a deterministic single-thread capture taken in one pass (Q/K `7c23b20d...`, byte-identical over three captures; see `evidence/a3-certified-softmax/e6-deterministic-prefill-qwen3-f/`). Mean over the 768 records, layer "all"; the old column is the one quoted above. The verdict is unchanged; the largest change in this table is 0.0000. 0 soundness violations on the new trace.

| variant | eps | rows read (old -> new) |
|---|---|---|
| norm_sum | 1e-2 | 1.0000 -> 1.0000 |
