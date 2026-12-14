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
the A3 mechanisms have not been replayed on them. Replaying the two most
promising mechanisms (`reduced_rank`, `norm_order` + `norm_sum`) on a frozen
natural slice is the natural next evidence step, before any further synthetic
mechanism is added.

## Maintenance

`crates/ada-a3-certified-softmax/tests/research_ledger.rs` fails when a
`docs/ADA3_*.md` document or a mechanism module is missing from this table, when a
row links a document that does not exist, or when a verdict class is not one of
the classes above. Adding a mechanism therefore requires adding its row here.
