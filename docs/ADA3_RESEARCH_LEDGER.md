# ADA-A3 research ledger

Status: **RESEARCH-ONLY / NOT-ADOPTED / NO-NOVELTY-CLAIM**. Administrative index
only; it is not scientific evidence for any candidate.

This ledger consolidates, in one place, every ADA-A3 research mechanism in
`crates/ada-a3-certified-softmax`, the document that holds its evidence, and the
verdict that document itself states. It exists so that negative and mixed
results stay visible next to the positive ones (see
`docs/RESEARCH_PROTOCOL.md`) and so that the next experiment is not chosen
by re-reading eighteen documents. It does not rewrite or soften any
per-mechanism document: if this ledger and a mechanism document disagree, the
mechanism document wins and this ledger must be corrected.

All savings are **logical** counts (rows read, dots, MACs) on **synthetic**
inputs. No row is a hardware measurement, a usefulness claim, a novelty claim
or a FLAT-adoption claim, and none of the mechanisms replaces
`budgeted_softmax`.

## Verdict classes

- `NEGATIVE`: the certificate is valid but the mechanism does not save cost in
  the tested regimes (or the document says REJECT).
- `MIXED`: valid certificate; a real saving only in a narrow, stated regime.
- `SMALL-POSITIVE`: a cheap, dominant refinement of an existing certificate with a
  small measured gain.
- `ADAPT`: kept as a research reference; the document does not claim a net
  saving beyond its stated witnesses.
- `UNRATED`: the document records results and non-claims but has no verdict
  section.

## Mechanisms

| Module (`src/`) | Document | First merged | Verdict class | One-line outcome (from the document) |
| --- | --- | --- | --- | --- |
| `block_sparse.rs` | [ADA3_CERTIFIED_BLOCK_SPARSE_SOFTMAX.md](ADA3_CERTIFIED_BLOCK_SPARSE_SOFTMAX.md) | 2026-11-10 | UNRATED | 0 violations on 6372 grid cases; skips only with a spike (iid Gaussians: mean skip fraction 0). |
| `two_stat.rs` | [ADA3_TWO_STAT_BLOCK_SPARSE_SOFTMAX.md](ADA3_TWO_STAT_BLOCK_SPARSE_SOFTMAX.md) | 2026-11-10 | UNRATED | Same barrier as first-order on iid data; 54 extra skip cases on the grid; helps on a medium-outlier witness at epsilon 0.1. |
| `qk_box.rs` | [ADA3_QK_BOX_TWO_STAT_SOFTMAX.md](ADA3_QK_BOX_TWO_STAT_SOFTMAX.md) | 2026-11-10 | UNRATED | 0 violations; skip fraction 0 on iid Gaussian keys; no row saving on the small exhaustive grid. |
| `qk_hierarchy.rs` | [ADA3_QK_BOX_HIERARCHICAL_SOFTMAX.md](ADA3_QK_BOX_HIERARCHICAL_SOFTMAX.md) | 2026-11-10 | ADAPT | Leaf skip recovers cold tokens in mixed blocks; extra depth can raise query-time reads; tiny saving on unstructured Gaussians. |
| `norm_order.rs` | [ADA3_NORM_ORDERED_SOFTMAX.md](ADA3_NORM_ORDERED_SOFTMAX.md) | 2026-11-14 | ADAPT | 80-93 % of rows unread with log-normal norm spread (sigma >= 1); about 0 with equal norms; real norm spread unknown. |
| `cone_bucket.rs` | [ADA3_ANGULAR_CONE_BUCKET_SOFTMAX.md](ADA3_ANGULAR_CONE_BUCKET_SOFTMAX.md) | 2026-11-14 | NEGATIVE | Net savings only for tight clusters; elsewhere total dots are 1.07-1.63 x n. |
| `cone_tree.rs` | [ADA3_CONE_TREE_SOFTMAX.md](ADA3_CONE_TREE_SOFTMAX.md) | 2026-11-15 | NEGATIVE | REJECT as a net saver in natural regimes; worse than flat buckets (1.0-1.7 x n dots). |
| `proj_order.rs` | [ADA3_PROJECTION_ORDERED_SOFTMAX.md](ADA3_PROJECTION_ORDERED_SOFTMAX.md) | 2026-11-15 | NEGATIVE | Strict gain only on a designed equal-norm witness; reads more rows than plain norm ordering on mean-shifted Gaussians. |
| `centered.rs` | [ADA3_CENTERED_SOFTMAX.md](ADA3_CENTERED_SOFTMAX.md) | 2026-11-21 | MIXED | Removes the common-offset penalty; 7-8 % MAC saving only at scale 0.5 / epsilon 1e-2; up to +0.4 % overhead elsewhere. |
| `holder.rs` | [ADA3_HOLDER_MIXED_SOFTMAX.md](ADA3_HOLDER_MIXED_SOFTMAX.md) | 2026-11-21 | SMALL-POSITIVE | Free in MACs; at most 2.5 percentage points of rows over norm_sum; nil for dense keys. |
| `norm_sum.rs` | [ADA3_NORM_SUM_TAIL_SOFTMAX.md](ADA3_NORM_SUM_TAIL_SOFTMAX.md) | 2026-11-21 | SMALL-POSITIVE | Strictly dominant refinement of norm ordering; 0-8 % fewer rows with heavy-tailed norms. |
| `pca_rotate.rs` | [ADA3_PCA_ROTATED_SPLIT_SOFTMAX.md](ADA3_PCA_ROTATED_SPLIT_SOFTMAX.md) | 2026-11-21 | NEGATIVE | Rotation works structurally but its d^2 per-query cost exceeds the saving (net 1.18-1.25 x dense). |
| `quant_screen.rs` | [ADA3_QUANT_SCREEN_SOFTMAX.md](ADA3_QUANT_SCREEN_SOFTMAX.md) | 2026-11-21 | MIXED | Skips rows on iid Gaussian keys only when attention is peaky (logit std >= 3); worse than dense fp16 at std 1. |
| `reduced_rank.rs` | [ADA3_REDUCED_RANK_SOFTMAX.md](ADA3_REDUCED_RANK_SOFTMAX.md) | 2026-11-21 | MIXED | Best result of the line: 0.61-0.65 of dense MACs, only with low-rank key energy, peaked softmax and loose epsilon. |
| `split_dim.rs` | [ADA3_SPLIT_DIM_PREFIX_SOFTMAX.md](ADA3_SPLIT_DIM_PREFIX_SOFTMAX.md) | 2026-11-21 | NEGATIVE | Best saving 7 %; tail bounds loose by about sqrt(tail dim). Side effect: fixed a latent underflow bug in #75. |
| `temporal_anchor.rs` | [ADA3_TEMPORAL_ANCHOR_SOFTMAX.md](ADA3_TEMPORAL_ANCHOR_SOFTMAX.md) | 2026-11-21 | NEGATIVE | Gain bounded by softmax concentration; relative query drift >= 0.3 removes it. |
| `value_radius.rs` | [ADA3_VALUE_RADIUS_OUTPUT_CERTIFICATE.md](ADA3_VALUE_RADIUS_OUTPUT_CERTIFICATE.md) | 2026-11-21 | MIXED | Valid output certificate, up to 3 x fewer rows when values are offset and tight; does not fix the equal-norm bottleneck. |
| `two_stage.rs` | [ADA3_TWO_STAGE_RANK_SOFTMAX.md](ADA3_TWO_STAGE_RANK_SOFTMAX.md) | 2026-12-06 | NEGATIVE | Never better than the best single rank in 24 cells; the frontier, not per-key bound tightness, is the bottleneck. |

## What the line as a whole shows

- No mechanism document reports a certificate violation (each reports 0 violations on its exhaustive grids and random sweeps).
- Every saving is bounded by how concentrated the softmax is. Documents repeatedly
  find that almost every key must be read unless attention is peaky or the
  keys have exploitable structure (norm spread, low-rank energy, clusters).
- The strongest results are regime-limited: `reduced_rank` (0.61-0.65 of dense
  MACs) and `norm_order` with `norm_sum` (large row savings, but only with
  heavy-tailed norms).
- Mechanisms that add a per-query setup cost (rotation, trees, anchors, a second
  stage) lost to that cost.

## Open question that gates the line

Nearly every document ends with the same blocker: **real Q/K traces** (alignment,
peakedness, norm spread, query drift) have not been used for any ADA-A3
mechanism. All figures above are synthetic. The Qwen3 capture path
(`docs/A5_E4_QWEN3_CAPTURE.md`, `tools/capture_qwen3_e4.py`) and the A5/A2 natural
slice already exist, but the raw traces are not stored in this repository, so
the A3 mechanisms have not been replayed on them. Since then, PR #86 replayed three of them on a regenerated capture of that slice (see "Natural-trace replay (A3-E1, PR #86)" below). Replaying the two most
promising mechanisms (`reduced_rank`, `norm_order` + `norm_sum`) on a frozen
natural slice was the natural next evidence step; PR #86 did it (results below).
Four more were replayed in A3-E2, five more in A3-E3 and five more in A3-E4, and the last one, `temporal_anchor`, in A3-E5 on a deterministic greedy-decoding capture (below); all eighteen have now been replayed on natural traces. A3-E6 re-ran A3-E1 to A3-E4 on a deterministic single-thread capture (Q, K, V from one pass); the A3-E1 to A3-E4 sections keep the original multithreaded-trace numbers and each section names its trace.

## Natural-trace replay (A3-E1, PR #86)

Trace: multithreaded capture, Q/K trace `f7d05dc4...` (second capture `20c245c0...`), not bit-exact. Deterministic re-run: A3-E6 below.

Scope: Qwen3-0.6B (revision `c1899de2`), CPU capture, 16 WikiText-2 validation
samples (frozen E4 row intervals), layers 0/13/27, Q heads 0/5/10/15, query
positions 63/127/255/511: 768 records, 64-512 visible keys, `d = 128`;
epsilon in {1e-2, 1e-4}. Logical costs only (rows read, per-query MACs); no
wall-clock, hardware, usefulness or novelty claim. Provenance, hashes and full
table: `evidence/a3-certified-softmax/e1-natural-replay-qwen3/`.

- Soundness: 9216 checked cases, 0 violations; largest observed L1 / certificate ratio 0.549.
- `reduced_rank`: NEGATIVE on this slice. Mean per-query MACs / dense: r4 1.061, r8 1.124, r16 1.254, r32 1.505 at epsilon 1e-2 (1.062 / 1.125 / 1.257 / 1.538 at epsilon 1e-4); best rank per record chosen post hoc: 1.061. 0.96-1.00 of rows still completed exactly.
- `norm_order`: NEGATIVE on this slice. 100 % of key rows read on every record at both epsilon.
- `norm_sum`: NEGATIVE on this slice. 100 % of key rows read on every record at both epsilon.
- Measured geometry: logit std 2.2-2.9 (mean per layer); key-norm coefficient of variation 0.27 / 0.05 / 0.12; Cauchy-Schwarz logit bound above the true max logit by a median 678 / 35 / 98 logits (layers 0/13/27).
- Reproducibility caveat: two CPU captures with identical inputs gave different trace bytes (`f7d05dc4...` vs `20c245c0...`); replay tables agree, verdicts unchanged.
- Provenance note (not a correction): the E5c provenance (`evidence/a5-hierarchical-bounds/e5c-geometry-survey/PROVENANCE.md`) cites trace SHA-256 `9e7eda5d...`, captured on Thor with torch 2.10.0+cpu from a JSONL with SHA-256 `7372e74e...`. A3-E1 used trace `f7d05dc4...`, captured on x86_64 with torch 2.15.0+cpu from JSONL `16811cad...`. Same model revision and same selection rule, different serialized inputs, host and torch version; the E5c artifact itself is not available here, so byte equivalence was not checked.
- Scope limits: one small model, 3 layers x 4 heads, n <= 512, prefill captures; longer contexts, decode steps and other models untested.

This partially answers the open question above for three mechanisms on one
small slice.

## Natural-trace replay, part 2 (A3-E2)

Trace: same multithreaded Q/K trace `f7d05dc4...`. Deterministic re-run: A3-E6 below.

Scope: same slice and trace as A3-E1 (Qwen3-0.6B revision `c1899de2`, 16
WikiText-2 validation samples, 768 records, layers 0/13/27, n <= 512, d = 128,
epsilon in {1e-2, 1e-4}); logical costs only; no wall-clock, hardware,
usefulness or novelty claim. Provenance, hashes and full tables:
`evidence/a3-certified-softmax/e2-natural-replay-qwen3-b/`. Verdict classes in
the table above are unchanged; the per-mechanism documents carry the details.

- Soundness: 15360 checked cases over the four mechanisms (holder, centered, quant_screen at 4/6/8 bits, two_stage at five rank pairs), 0 violations. A second CPU capture of the same inputs also gave 0 violations and the same table to <= 0.01.
- `holder`: NEGATIVE on this slice. 100 % of key rows read (cost 1.000 of dense).
- `centered`: NEGATIVE on this slice. 100 % of key rows read; MACs / dense 1.0073 (the extra q.mu dot).
- `two_stage`: NEGATIVE on this slice. MACs / dense 1.124 (2,8), 1.254 (2,16), 1.255 (4,16), 1.506 (4,32), 1.509 (8,32) at epsilon 1e-2; best pair per record chosen post hoc 1.124. Within 0.005 of the single-rank `reduced_rank` values of A3-E1 at the same r2.
- `quant_screen`: MIXED, mostly negative. Net traffic (bits/16 + exact rows / n, fp16 dense = 1) averaged over layers is above 1 in every (bits, epsilon) cell, best 1.147 (8 bits, epsilon 1e-2, 0.647 of rows read exactly). One layer-level cell is below 1: 8 bits, epsilon 1e-2, layer 27, mean 0.896 (median 0.863). That cell was not chosen on held-out data and is descriptive only.
- Reproducibility and provenance notes of A3-E1 apply unchanged (non-bit-exact CPU captures; E5c trace SHA differs).
- Scope limits: one small model, 3 layers x 4 heads, n <= 512, prefill captures; PCA bases are fitted on each record's own keys; longer contexts, decode steps and other models untested.

## Natural-trace replay, part 3 (A3-E3)

Trace: same multithreaded Q/K trace `f7d05dc4...`. Deterministic re-run: A3-E6 below.

Scope: same slice and trace as A3-E1/E2 (Qwen3-0.6B revision `c1899de2`, 16
WikiText-2 validation samples, 768 records, layers 0/13/27, n <= 512, d = 128,
epsilon in {1e-2, 1e-4}); logical costs only; no wall-clock, hardware,
usefulness or novelty claim. Provenance, hashes and full tables:
`evidence/a3-certified-softmax/e3-natural-replay-qwen3-c/`. Verdict classes in the
table above are unchanged; the per-mechanism documents carry the details.

- Soundness: 29184 checked cases over five families (block_sparse and two_stat at B = 8/16/32; qk_box first-order and two-half at B = 8/16/32; qk_hierarchy at B = 16/32, depth 1-3; proj_order), 0 violations. A second CPU capture of the same inputs also gave 0 violations and aggregate rows within 0.006.
- `proj_order`: NEGATIVE on this slice. 100 % of key rows read; MACs / dense 1.0073 (the extra direction dot).
- `qk_box` (first-order and two-half): NEGATIVE on this slice. 100 % of key rows read at every B, both epsilon; logical product count / dense 1.0625-1.25 (first-order) and 1.125-1.5 (two-half) because the box bounds are evaluated for nothing.
- `qk_hierarchy`: NEGATIVE on this slice. 100 % of rows read except B = 16, depth 3 (0.9875 at epsilon 1e-2, 0.9989 at 1e-4), at 1.99 times the dense product count; the other five (B, depth) cells cost 1.125-1.5.
- `block_sparse`, `two_stat`: MIXED, no dot saving. These work on already-formed scores, so dot MACs / dense is 1.000 by construction. At epsilon = 1e-2 the fraction of tokens still exponentiated was 0.735 / 0.821 / 0.896 (block_sparse, B = 8/16/32) and 0.684 / 0.785 / 0.875 (two_stat), mostly from layer 27 (layer 27, B = 8: 0.508 and 0.436); at epsilon = 1e-4 it was 0.959-0.990. Counting the bound exps, exp evaluations / n was 0.860 / 0.884 / 0.927 for block_sparse and 1.059 / 0.973 / 0.969 for two_stat at epsilon 1e-2, and above 1 for most cells at 1e-4. Value-side work is not modelled. Descriptive only.
- Reproducibility and provenance notes of A3-E1 apply unchanged (non-bit-exact CPU captures; E5c trace SHA differs).
- Scope limits: one small model, 3 layers x 4 heads, n <= 512, prefill captures; the box mechanisms use contiguous key blocks in sequence order; longer contexts, decode steps and other models untested.

With A3-E1 to A3-E3, twelve of the eighteen mechanisms have been replayed on a natural slice; none shows a net MAC or row saving averaged over this slice. The only cells below dense are the exp-count and token-count of the score-level mechanisms (which still pay all dots) and one layer-level cell of quant_screen (A3-E2).

## Natural-trace replay, part 4 (A3-E4)

Trace: same multithreaded Q/K trace `f7d05dc4...` and a separately captured multithreaded V trace `3ae8aeda...`. Deterministic re-run with K and V from one pass: A3-E6 below.

Scope: same slice and Q/K trace as A3-E1 to A3-E3 (Qwen3-0.6B revision `c1899de2`,
16 WikiText-2 validation samples, 768 records, layers 0/13/27, n <= 512, d = 128,
epsilon in {1e-2, 1e-4}); logical costs only; no wall-clock, hardware,
usefulness or novelty claim. `value_radius` additionally needs value vectors,
which the Q/K trace does not contain: V was captured separately (ADAV01, same
model revision and slice JSONL, a second CPU forward pass) and paired by
(sample, layer, KV head, position); K and V therefore come from different passes.
Provenance, hashes and full tables: `evidence/a3-certified-softmax/e4-natural-replay-qwen3-d/`.
Verdict classes in the table above are unchanged; the per-mechanism documents
carry the details.

- Soundness: 23808 checked cases over five families, 0 violations. A second CPU capture pair (Q/K and V) also gave 0 violations and aggregate rows within 0.016.
- `split_dim` (axis-aligned, m = 16/32/64): NEGATIVE on this slice. Rows completed and MACs / dense both 1.000 (0.9999 in one cell).
- `pca_rotate` (m = 16/32/64, basis fitted on each record's own keys): NEGATIVE on this slice. Rotation lowers rows completed at m = 64 (0.741 at epsilon 1e-2, from about 1.0 unrotated) but per-query MACs / dense are 1.81-1.94 in every cell, dominated by the d^2 query rotation (d/n of dense, 0.25 to 2.0 at these context lengths).
- `cone_bucket` ((rho, tau) = (1.05, 0.7), (1.1, 0.9), (1.25, 0.5)): NEGATIVE on this slice. Rows read 0.774-0.998 (best: layer 13, (1.1, 0.9), 0.571 at epsilon 1e-2), total dots / dense 1.05-1.43; no cell below 1.027.
- `cone_tree` (leaf 4, 16): NEGATIVE on this slice. Rows read 0.955-0.999, total dots / dense 1.20 (leaf 16) and 1.68-1.71 (leaf 4).
- `value_radius` (output budget rho * max ||v||, rho = 0.5, 0.1, 0.01; three modes): NEGATIVE on this slice with one loose-budget exception. 100 % of rows read in every cell except suffix-centered at rho = 0.5 (0.970 of rows, layer 13: 0.917), i.e. only an output-error budget of half the largest value norm allowed any skipping. Output quality for such budgets was not measured.
- Reproducibility and provenance notes of A3-E1 apply unchanged (non-bit-exact CPU captures, now also for V; E5c trace SHA differs).
- Scope limits: one small model, 3 layers x 4 heads, n <= 512, prefill captures; PCA bases are fitted on each record's own keys; budgets and (rho, tau, leaf, m) values were a small fixed grid and not tuned; longer contexts, decode steps and other models untested.

With A3-E1 to A3-E4, seventeen of the eighteen mechanisms have been replayed on a natural slice (all except `temporal_anchor`, which needs decode-step captures). None shows a net MAC or row saving averaged over this slice; the below-dense cells that exist are the exp-count and token-count of the score-level mechanisms (which still pay all dots, A3-E3), one layer-level cell of `quant_screen` (A3-E2) and one loose-budget cell of `value_radius` (this part).

## Natural decoding replay, part 5 (A3-E5)

Trace: deterministic single-thread decoding trace `d05008cc...` (bit-exact over three captures).

Scope: a new deterministic CPU greedy-decoding capture (Qwen3-0.6B revision
`c1899de2`, bf16, eager attention; first four prompts of the A3-E1 WikiText-2
slice truncated to 128 tokens; 48 greedy steps; layers 0/13/27, query heads
0/5/10/15; 2304 ADAQK01 records, one per decode step, n = 129-176, d = 128);
epsilon in {1e-2, 1e-4}; logical costs only; no wall-clock, hardware,
usefulness or novelty claim. The ADAQK01 format represents decoding unchanged
(one record per step, `key_count = query_position + 1`). Provenance, hashes and
full tables: `evidence/a3-certified-softmax/e5-natural-decode-qwen3-e/`.

- Reproducibility: with one intra-op and one inter-op thread, single-threaded OpenMP/MKL and `torch.use_deterministic_algorithms(True)`, three captures were byte-identical (trace SHA-256 `d05008ccec35c05f0d54cf71f085dd676579927e8c62583ba638deae34c5d2b7`). An 8-thread control on the same host was not (`b142c619…`): K differs in 87-89 % of entries at layers 13/27 already at the first decode step and the greedy continuation diverges for three of four prompts. Only one host and torch build were tested.
- The trace passes `validate_unique_record_identities` (#112); cached keys of consecutive steps are bit-identical prefixes.
- Soundness: 4608 checked cases, 0 violations, 0 step failures (also on the 8-thread control).
- `temporal_anchor`: NEGATIVE on this capture. With anchors present (steps 1-47) mean rows completed 1.0000 at both epsilon (minimum 0.994), mean MACs / dense 1.0066 (maximum 1.012), no step below dense. Measured relative query step between consecutive decode steps: 0.76 / 0.62 / 0.36 (layers 0/13/27), above the 0.3 at which the synthetic study already lost the gain.
- Scope limits: one small model, 4 prompts, 48 greedy steps, n <= 176, 3 layers x 4 heads, CPU bf16, one host; longer contexts, sampling and other models untested.

With A3-E1 to A3-E5, all eighteen mechanisms have been replayed on natural Qwen3-0.6B traces (seventeen on the prefill slice, `temporal_anchor` on the decoding capture). None shows a net MAC or row saving averaged over its slice; the below-dense cells that exist are the exp-count and token-count of the score-level mechanisms (which still pay all dots, A3-E3), one layer-level cell of `quant_screen` (A3-E2) and one loose-budget cell of `value_radius` (A3-E4).

## Deterministic re-run of A3-E1 to A3-E4 (A3-E6)

Scope: a new deterministic CPU prefill capture of the A3-E1 slice (Qwen3-0.6B revision `c1899de2`, bf16, eager; 16 WikiText-2 validation samples, layers 0/13/27, Q heads 0/5/10/15, positions 63/127/255/511, n <= 512, d = 128), with one thread (OMP/MKL = 1, `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, seed 0) and Q, K and V taken from the **same forward pass** (new tool `tools/capture_qwen3_prefill_qkv.py`; unchanged ADAQK01 / ADAV01 formats). The A3-E1 to A3-E4 replay examples were run unchanged on it. Logical costs only; no wall-clock, hardware, usefulness or novelty claim. Provenance, hashes, replays and the full old-vs-new table: `evidence/a3-certified-softmax/e6-deterministic-prefill-qwen3-f/`.

Traces (not committed): Q/K `7c23b20dd5dbf9cdb3776d7fc271ced42ffe8080e2842e94b47ed98bad227d40`, V `6137f4d252164de1d68706f2df957e7fa7e6f2a40fa5ca5387c275ef2722f99e`. Three single-thread captures (two concurrent, one sequential) gave byte-identical files; an 8-thread control gave different bytes (Q/K `d9147f49…`, V `92dfee41…`). One host and torch build only; cross-host bit-exactness untested.

Trace used by each earlier result (kept unchanged above for history):

| part | Q/K trace | V trace | note |
|---|---|---|---|
| A3-E1 to A3-E4 tables | `f7d05dc4…` (8-thread, not bit-exact); second capture `20c245c0…` | E4 value_radius: `3ae8aeda…`; second `9b64b23d…` (separate pass from Q/K) | published numbers |
| A3-E5 (decoding) | `d05008cc…` (1 thread, bit-exact x3) | not captured | not re-run here |
| A3-E6 (this section) | `7c23b20d…` (1 thread, bit-exact x3) | `6137f4d2…` (same pass) | re-run |

Result: **no verdict changes; numbers move slightly.**

- Soundness: same case counts (9216 / 15360 / 29184 / 23808 for the four parts), 0 violations. Largest observed error / certificate ratios: 0.485 (A3-E1 mechanisms; old 0.549), 0.815 (E2; old 0.834), 0.819 (E3; unchanged), 0.999 (E4 cone families; unchanged), value_radius suffix-centered 0.805 (old 0.853).
- Over all 105 (method, epsilon) cells at layer "all", the largest change of mean rows or mean cost is 0.027 (value_radius suffix-centered, rho = 0.5); every other cell moves by less than 0.007 (next largest: quant_screen 8 bits 0.0065, two_stat B = 8 0.0052, block_sparse B = 8 0.0041).
- A3-E1: reduced_rank MACs / dense at epsilon 1e-2: r4 1.0614, r8 1.1241, r16 1.2537, r32 1.5054 (old 1.0614 / 1.1242 / 1.2538 / 1.5052); norm_order and norm_sum still read 100 % of rows. Geometry: logit std 2.90 / 2.49 / 2.23 (old 2.90 / 2.48 / 2.22), key-norm CV 0.269 / 0.052 / 0.119, Cauchy-Schwarz gap median 678 / 34 / 98 logits (old 678 / 35 / 98).
- A3-E2: holder and centered unchanged (1.000 and 1.0073). two_stage best pair 1.1242 (old 1.1242). quant_screen net traffic 8 bits epsilon 1e-2: 1.1403 overall (old 1.1468), layer 27 0.880 (old 0.896): the single layer-level cell below 1 remains, still descriptive only.
- A3-E3: proj_order, qk_box and qk_hierarchy unchanged to within 0.0001 (all still at or above dense cost). Tokens exponentiated at epsilon 1e-2: block_sparse 0.731 / 0.819 / 0.896 for B = 8/16/32 (old 0.735 / 0.821 / 0.896), two_stat 0.679 / 0.783 / 0.873 (old 0.684 / 0.785 / 0.875); layer 27, B = 8: 0.498 and 0.427 (old 0.508 and 0.436). Exp counts including bounds and dots unchanged in direction.
- A3-E4: split_dim 1.000; pca_split m = 16/32/64 MACs / dense 1.935 / 1.909 / 1.806 (old 1.935 / 1.909 / 1.808); cone_bucket rows 0.944 / 0.770 / 0.994 with total dots 1.158 / 1.264 / 1.046 (old 0.944 / 0.774 / 0.994, 1.159 / 1.266 / 1.046), best cell layer 13 (1.1, 0.9) rows 0.570 (old 0.571), total dots 1.456 (old 1.462), no cell below dense cost; cone_tree leaf 4 rows 0.954 / total 1.683, leaf 16 rows 0.999 / total 1.196 (old 0.955 / 1.683, 0.999 / 1.197).
- value_radius, with K and V now from the same pass: still 100 % of rows read in every cell except suffix-centered at rho = 0.5, where the fraction of rows read is 0.943 overall (old 0.970), layer 13 0.836 (old 0.917), layers 0/27 0.998 / 0.996 (old 0.998 / 0.996). This is the one place the earlier non-bit-exact, two-pass trace gave a visibly different number (a 0.027 shift overall, 0.081 at layer 13), in the direction of a larger loose-budget skip; the verdict (negative except for a loose output budget of rho = 0.5, output quality unmeasured) is unchanged.
- Layer-level cells (256 records each) move more than overall means: largest differences of the layer means are 0.081 (value_radius suffix-centered, rho = 0.5, layer 13), 0.016 (quant_screen 8 bits, layer 27, the one cell below dense cost: 0.880 vs 0.896), 0.011 (block_sparse B = 8, layer 27) and 0.010 (two_stat B = 8, layer 27); all other layer means move by less than 0.01. Layer-level medians of the block-count mechanisms move by up to 0.0625 (block_sparse B = 32, layer 27), a one-block step of 16 blocks.
- Scope limits: one small model, 3 layers x 4 heads, n <= 512, prefill, one slice, CPU bf16, one host; the multithreaded traces were not repaired, only superseded for these numbers; longer contexts, other models and sampling untested.

With A3-E6 the published A3-E1 to A3-E4 figures are confirmed on a bit-reproducible trace to within the changes listed above. `temporal_anchor` (A3-E5) already used a bit-reproducible trace.

## Maintenance

`crates/ada-a3-certified-softmax/tests/research_ledger.rs` fails when a
`docs/ADA3_*.md` document or a mechanism module is missing from this table, when a
row links a document that does not exist, or when a verdict class is not one of
the classes above. Adding a mechanism therefore requires adding its row here.
