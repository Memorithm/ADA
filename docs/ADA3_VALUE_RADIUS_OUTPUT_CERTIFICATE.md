# ADA-A3 value-radius output-error certificate (research, mixed/modest)

Status: research reference, **ADAPT**. Not a production runtime, no hardware
measurement, no novelty claim (centring/Chebyshev-radius style bounds on convex
combinations are classical; prior-art review not done).

## Conjecture

Probability-L1 certificates ignore the values. For the attention *output*
`o = Σ p_i v_i`, with unread fraction `t = T/(S+T) ≤ t_hi` and truncated output
`ô`: `o − ô = t(õ − ô)`, `õ` a convex combination of unread values. With a
prefill centre `c` (mean of V) and unread-suffix radius `R_j = max ‖v_i − c‖`:
`‖o − ô‖₂ ≤ t_hi (R_j + ‖ô − c‖)` (ô is known exactly at run time). Compare with
the L1-route bound `t_hi · 2·max‖v‖` ("Uncentered"). Expected win: values that
cluster away from the origin (large mean, small spread), with norm-varying keys.

Falsification: ‖o−ô‖ > certificate; no regime where centred modes read fewer rows.

## Implementation

`crates/ada-a3-certified-softmax/src/value_radius.rs`
(`certified_value_radius_attention[_accounted]`, `ValueRadiusMode::{Uncentered,
Centered, SuffixCentered}`, `ValueRadiusCost`). Keys scanned in norm order
(as #71); unread-mass bound in log domain (lesson of the #76 underflow bug).
Oracle: independent dense stable softmax-weighted mean (separate code in tests).

## Results (native f64)

- Fail-closed on 12 invalid-input cases.
- Exhaustive grid (n ≤ 3, d=2, dv=1, 3 key values, 3 value levels, 3 queries incl.
  zero, ε_out ∈ {0, .05, 1, 100}, 3 modes): 0 violations; skipping occurs.
- Adversarial sweep (300 draws × 5 ε × 3 modes; key scale up to 1000, query ×100,
  duplicated keys, 1e6 value outlier on a small-norm key, values clustered at 7):
  0 violations.
- Witness (128 keys, values 100 ± 0.01, ε_out=1e-2): centred reads strictly fewer rows
  than uncentred (test asserts it).
- Fraction of rows read, n=256, d=16, dv=4, 40 draws, ε_out = ε_rel·σ_v
  (unc / centred / suffix-centred):

| values | key log-norm σ | ε_rel | unc | cen | suf |
|---|---|---|---|---|---|
| zero-mean | 0 | .01 | 1.000 | 1.000 | 0.999 |
| zero-mean | 1 | .01 | 0.682 | 0.674 | 0.671 |
| zero-mean | 1.5 | .01 | 0.154 | 0.144 | 0.144 |
| offset 5, σ_v .1 | 1 | .1 | 0.697 | 0.600 | 0.592 |
| offset 5, σ_v .1 | 1.5 | .01 | 0.243 | 0.144 | 0.144 |
| offset 50, σ_v .01 | 1.5 | .01 | 0.448 | 0.144 | 0.144 |
| any | 0 (equal norms) | any | ≈1.000 | ≈1.000 | ≈0.999 |

Cost: identical per-row cost for all modes; centred modes add one O(n·dv) prefill
pass and an O(dv) distance per certificate check; prefill sort O(n log n).

## Verdict

**Modest positive, conditional.** The output certificate is valid and strictly
no worse than the uncentred bound; it matters when values are offset from the
origin and spread is small (up to 3× fewer rows at σ=1.5, offset 50). Suffix
radius adds ≤ 0.01 over global radius. It does nothing for the real bottleneck:
with equal key norms the Cauchy–Schwarz tail bound never lets the scan stop
(1.000). Not tested: real Q/K/V traces (synthetic only), hardware, and
combination with tighter key bounds (cone/box orders), which is the natural next step.

## Natural-trace replay (Qwen3-0.6B, A3-E4)

Setup: same frozen slice and trace as the A3-E1/E2/E3 replays (Qwen3-0.6B
revision `c1899de2`, 16 WikiText-2 validation samples, layers 0/13/27, Q heads
0/5/10/15, positions 63/127/255/511 → 768 records, 64–512 visible keys,
`d = 128`, post-QK-norm post-RoPE vectors; ε ∈ {1e-2, 1e-4}; value-radius budgets below). Provenance,
hashes and the full table: `evidence/a3-certified-softmax/e4-natural-replay-qwen3-d/`.
Replay: `cargo run --release -p ada-a2-real-v-trace --example a3_natural_replay_d -- QK_TRACE V_TRACE`.
Certificate soundness held on every checked case of this mechanism (observed
error ≤ certificate ≤ budget; 0 violations over all 23808 cases of the five
mechanism families). Logical counts only; no wall-clock, hardware, usefulness or
novelty claim.

**Values.** The Q/K trace contains no value vectors, so the V tensors were
captured separately with `tools/capture_qwen3_e3b_v.py` (ADAV01, the
pre-`repeat_kv` V input, 384 records = 16 samples × 3 layers × 8 KV heads,
`d_v = 128`) on the same slice JSONL and model revision, and paired with the Q/K
records by (sample, layer, KV head, position). This is a *second forward pass*
on CPU (bf16): V and K are not from the same pass, and two passes of the same
inputs do not produce identical bytes (V traces `3ae8aeda…` and `9b64b23d…`).
Provenance and hashes are in the evidence folder.

Result (**negative on this slice, one loose-budget exception**). The budget is
the output L2 error `ε_out = ρ · max_i ‖v_i‖` over the visible values
(a convention of this replay; the operator itself takes an absolute budget),
with ρ ∈ {0.5, 0.1, 0.01}. Key rows read / n (equal to value rows read / n, so
also (key+value rows) / 2n):

| mode | ρ = 0.5 | ρ = 0.1 | ρ = 0.01 |
|---|---|---|---|
| uncentered | 1.000 | 1.000 | 1.000 |
| centered | 1.000 | 1.000 | 1.000 |
| suffix-centered | 0.970 | 1.000 | 1.000 |

Only the suffix-centered mode at ρ = 0.5 read fewer rows (layer 13: 0.917; layers
0/27: 0.998 / 0.996; median 1.000), i.e. an output error of up to half the
largest value norm was needed before any row was skipped. This tests the
certificate's tightness on the slice, not the usefulness of any such budget for
the model's output quality (not measured). The largest observed output error / certificate ratio was 0.853
(suffix-centered mode).

Scope: one small model, 3 layers × 4 heads, n ≤ 512, prefill captures, one
slice (a second CPU capture of the same inputs gave the same table to ≤ 0.016,
the largest difference being one value-radius cell at the loosest budget);
longer contexts, decode steps and other models untested.

### Deterministic re-run (A3-E6)

The numbers above come from the multithreaded, non-bit-exact capture (Q/K trace `f7d05dc4...`, V trace `3ae8aeda...`). A3-E6 re-ran the same example on a deterministic single-thread capture taken in one pass (Q/K `7c23b20d...`, V `6137f4d2...`, byte-identical over three captures; see `evidence/a3-certified-softmax/e6-deterministic-prefill-qwen3-f/`). Mean over the 768 records, layer "all"; the old column is the one quoted above. The verdict is unchanged; the largest change in this table is 0.0270. 0 soundness violations on the new trace.

| variant | eps (rho) | rows read (old -> new) |
|---|---|---|
| value_radius_centered | 5e-1 | 1.0000 -> 1.0000 |
| value_radius_centered | 1e-1 | 1.0000 -> 1.0000 |
| value_radius_centered | 1e-2 | 1.0000 -> 1.0000 |
| value_radius_suffix | 5e-1 | 0.9701 -> 0.9431 |
| value_radius_suffix | 1e-1 | 1.0000 -> 1.0000 |
| value_radius_suffix | 1e-2 | 1.0000 -> 1.0000 |
| value_radius_uncentered | 5e-1 | 1.0000 -> 1.0000 |
| value_radius_uncentered | 1e-1 | 1.0000 -> 1.0000 |
| value_radius_uncentered | 1e-2 | 1.0000 -> 1.0000 |

With K and V from the same pass the loosest-budget suffix-centered cell reads fewer rows than before (0.943 vs 0.970 of rows overall; layer 13: 0.836 vs 0.917), the largest observed output error / certificate ratio is 0.805 (old 0.853); every other cell still reads 100 % of rows. Output quality at such budgets remains unmeasured.
