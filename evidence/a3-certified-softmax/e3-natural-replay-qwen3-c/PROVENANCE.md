# A3-E3 natural-trace replay (part 3) — provenance

Scope: algorithmic replay of five ADA-A3 certified-softmax mechanism families
(`block_sparse`, `two_stat`, `qk_box` first-order and two-half, `qk_hierarchy`,
`proj_order`) on the Q/K vectors of the A3-E1 capture (Qwen3-0.6B, frozen
WikiText-2 validation slice). Logical cost counters only; no wall-clock,
hardware or model-quality claim.

## Inputs (identical to A3-E1/E2, see `../e1-natural-replay-qwen3/PROVENANCE.md`)

- Slice JSONL SHA-256 `16811cad3f28a91e37c014c9d981102c3801e0b8f24a13b29a651d2fb8085a03`
  (manifest: `../e1-natural-replay-qwen3/slice-manifest.json`).
- Trace used for `replay.txt`: SHA-256 `f7d05dc4f025e7e28fb3617f4f90e6999e155af1ed5c171ee2b137e4a5f4e0b7`
  (95 MB, not committed; 768 records; metadata in
  `../e1-natural-replay-qwen3/capture-metadata.json`).
- Trace used for `replay-second-capture.txt`: SHA-256 `20c245c0cd5aaa021fba1e961cc5a2f7857d1fe1dd70af4c08eae7fbdf465721`
  (second CPU capture of the same inputs; trace bytes differ, see the A3-E1
  reproducibility caveat). Aggregate rows of the two tables differ by at most 0.006.

## Replay

`cargo run --release -p ada-a5-real-qk-trace --example a3_natural_replay_c -- trace.adaqk`
(about 2 s). Oracle: dense f64 softmax of the stored visible keys. A case is a
violation if the certificate exceeds ε or the observed L1 error exceeds the
certificate (slack 1e-9); any violation makes the process exit non-zero. Exit
status was 0 for both traces.

Parameters: block size B ∈ {8, 16, 32} for `block_sparse`, `two_stat`, `qk_box`;
(B, depth) ∈ {16, 32} × {1, 2, 3} for `qk_hierarchy`; ε ∈ {1e-2, 1e-4}.
Block/leaf partitions are contiguous in key order (the operators' own rule).

Cost definitions (header of the example has the same text): `block_sparse`,
`two_stat` are score-level, all scores are formed first, so dot MACs / dense = 1;
rows = tokens exponentiated / n, cost = exp evaluations / n. `qk_box`,
`qk_hierarchy`: rows = key rows read / n; cost = (rows·d + box evaluations·2d) /
(n·d), box construction at prefill excluded. `proj_order`: rows / n and
(rows·d + d) / (n·d).

## Result summary

29184 checked cases, 0 violations, on both traces. The aggregate rows of
`replay.txt` are the numbers quoted in the mechanism documents.
