# A3-E2 natural-trace replay (part 2) — provenance

Scope: algorithmic replay of four ADA-A3 certified-softmax mechanisms
(`holder`, `centered`, `quant_screen` at 4/6/8 bits, `two_stage` at rank pairs
(2,8) (2,16) (4,16) (4,32) (8,32)) on the Q/K vectors of the A3-E1 capture
(Qwen3-0.6B, frozen WikiText-2 validation slice). Logical cost counters only;
no wall-clock, hardware or model-quality claim.

## Inputs (identical to A3-E1, see `../e1-natural-replay-qwen3/PROVENANCE.md`)

- Slice JSONL SHA-256 `16811cad3f28a91e37c014c9d981102c3801e0b8f24a13b29a651d2fb8085a03`
  (manifest: `../e1-natural-replay-qwen3/slice-manifest.json`).
- Trace used for `replay.txt`: SHA-256 `f7d05dc4f025e7e28fb3617f4f90e6999e155af1ed5c171ee2b137e4a5f4e0b7`
  (95 MB, not committed; 768 records; capture metadata in
  `../e1-natural-replay-qwen3/capture-metadata.json`).
- Trace used for `replay-second-capture.txt`: SHA-256 `20c245c0cd5aaa021fba1e961cc5a2f7857d1fe1dd70af4c08eae7fbdf465721`
  (a second CPU capture of the same inputs; trace bytes differ between
  captures, see the A3-E1 reproducibility caveat).

## Replay

`cargo run --release -p ada-a5-real-qk-trace --example a3_natural_replay_b -- trace.adaqk`
(about 80 s on one CPU core). Oracle: dense f64 softmax of the stored visible
keys. A case is a violation if the certificate exceeds ε or the observed L1
error exceeds the certificate (slack 1e-9); any violation makes the process
exit non-zero. Exit status was 0 for both traces.

Cost definitions: `holder` = key rows read / n; `centered` = (rows·d + d) / (n·d);
`quant_screen` = exact rows / n and net traffic bits/16 + exact rows / n (fp16
dense baseline, as in the mechanism document; sort and exp/ln work not counted);
`two_stage` = per-query MACs / dense MACs, prefill excluded, basis = leading
PCA rows of each record's own visible keys (the same convention as A3-E1; not a
held-out basis).

## Result summary

15360 checked cases, 0 violations, on both traces. The aggregate rows of
`replay.txt` are the numbers quoted in the mechanism documents.
