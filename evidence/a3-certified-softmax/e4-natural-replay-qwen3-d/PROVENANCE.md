# A3-E4 natural-trace replay (part 4) — provenance

Scope: algorithmic replay of five ADA-A3 mechanism families (`cone_bucket`,
`cone_tree`, `split_dim`, PCA-rotated split-dim, `value_radius`) on the Q/K
vectors of the A3-E1 capture and, for `value_radius` only, on separately captured
V tensors (Qwen3-0.6B, frozen WikiText-2 validation slice). Logical cost
counters only; no wall-clock, hardware or model-quality claim.

## Q/K inputs (identical to A3-E1/E2/E3, see `../e1-natural-replay-qwen3/PROVENANCE.md`)

- Slice JSONL SHA-256 `16811cad3f28a91e37c014c9d981102c3801e0b8f24a13b29a651d2fb8085a03`
  (manifest: `../e1-natural-replay-qwen3/slice-manifest.json`).
- Q/K trace for `replay.txt`: SHA-256 `f7d05dc4f025e7e28fb3617f4f90e6999e155af1ed5c171ee2b137e4a5f4e0b7`
  (95 MB, not committed).
- Q/K trace for `replay-second-capture.txt`: SHA-256 `20c245c0cd5aaa021fba1e961cc5a2f7857d1fe1dd70af4c08eae7fbdf465721`.

## V inputs (new in this part; the Q/K trace holds no values)

- Capture: `tools/capture_qwen3_e3b_v.py --samples-jsonl slice.jsonl --output v.adav --layers 0,13,27 --capture-id qwen3-0.6b-e4-wikitext2raw-val16-v-evidence --metadata-json v.meta.json`
  (CPU, bf16, same model revision `c1899de2` and the same slice JSONL; ADAV01,
  384 records = 16 samples × 3 layers × 8 KV heads, 512 rows × 128). Metadata
  and log: `v-capture-metadata.json`, `v-capture.txt` (first capture).
- V trace for `replay.txt`: SHA-256 `3ae8aeda50139014729f5099fe598f420ba9e0ae295492b5377fd96b75651a89`
  (100 MB, not committed).
- V trace for `replay-second-capture.txt`: SHA-256 `9b64b23d738d5c7647668ad36be239fd3132c498d944221dd8690b7822f0d6f7`
  (a second capture of the same inputs; V bytes differ between captures).
- Pairing: by (sample id, layer, KV head index, absolute position) between the
  Q/K record and the V record. **Caveat:** K and V come from two different
  forward passes of the same inputs, not one pass; CPU bf16 multithreaded
  reductions make passes differ slightly (see the A3-E1 reproducibility caveat),
  so K and V are close but not guaranteed to be consistent to the bit.

## Replay

`cargo run --release -p ada-a2-real-v-trace --example a3_natural_replay_d -- qk.adaqk v.adav`
(about 90 s on one CPU core; the example lives in `ada-a2-real-v-trace` because
that crate already has a dev-dependency on `ada-a5-real-qk-trace` and owns the V
reader). Oracle: dense f64 softmax of the stored visible keys, and its dense
output `Σ p_i v_i` for value-radius. A case is a violation if the certificate
exceeds its budget or the observed error exceeds the certificate (slack 1e-9);
any violation makes the process exit non-zero. Exit status was 0 for both pairs.

Parameters: cone_bucket (norm ratio, cosine threshold) ∈ {(1.05, 0.7), (1.1, 0.9),
(1.25, 0.5)}; cone_tree leaf ∈ {4, 16}; split m ∈ {16, 32, 64} (axis-aligned and
PCA-rotated); ε ∈ {1e-2, 1e-4}. For value_radius the budget is
ε_out = ρ · max_i ‖v_i‖ over the visible values with ρ ∈ {0.5, 0.1, 0.01}
(a convention of this replay, shown as the "eps" column of those rows), three
certificate modes. PCA bases are fitted on each record's own visible keys.

Cost definitions (also in the example header): cone_bucket/cone_tree rows = key
rows read / n, cost = (rows read + centroid dots) / n; split_dim rows = rows
completed / n, cost = total MACs / (n·d); pca_split same with per-query MACs
including the d² query rotation (prefill rotation excluded); value_radius rows =
key rows read / n, cost = (key + value rows) / (2n).

## Result summary

23808 checked cases, 0 violations, on both pairs. The aggregate rows of
`replay.txt` are the numbers quoted in the mechanism documents.
