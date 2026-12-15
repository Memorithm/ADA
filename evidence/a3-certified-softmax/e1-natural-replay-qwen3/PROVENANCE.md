# A3-E1 natural-trace replay — provenance

Scope: algorithmic replay of three ADA-A3 certified-softmax mechanisms
(`norm_order`, `norm_sum`, `reduced_rank`) on Q/K vectors captured from
Qwen3-0.6B over a frozen WikiText-2 validation slice. Logical cost counters
only; no wall-clock, hardware, or model-quality claim.

## Reproduction (CPU, x86_64)

1. Source parquet: `Salesforce/wikitext`, `wikitext-2-raw-v1/validation-00000-of-00001.parquet`,
   revision `b08601e04326c79dfdd32d625aee71d232d685c3`, SHA-256
   `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c`.
2. Slice: `tools/build_e4_wikitext_slice.py --parquet <parquet> --tokenizer Qwen/Qwen3-0.6B --output slice.jsonl`.
   It reproduces the frozen E4 selection rule and asserts the 16 frozen row
   intervals. Output JSONL SHA-256
   `16811cad3f28a91e37c014c9d981102c3801e0b8f24a13b29a651d2fb8085a03`
   (two runs byte-identical). This differs from the E4 JSONL hash
   `8b3cb29d…` only because the original serialization was not committed;
   the row intervals are identical. Manifest: `slice-manifest.json`.
3. Capture: `tools/capture_qwen3_e4.py --samples-jsonl slice.jsonl --output trace.adaqk --device cpu --capture-id qwen3-0.6b-e4-wikitext2raw-val16-evidence --metadata-json meta.json`
   (default layers 0/13/27, Q heads 0/5/10/15, positions 63/127/255/511 →
   768 records). Environment: torch 2.15.0+cpu, transformers 5.27.1, Python
   3.13.5 (see `capture-metadata.json`). Trace used: SHA-256
   `f7d05dc4f025e7e28fb3617f4f90e6999e155af1ed5c171ee2b137e4a5f4e0b7`
   (95 MB, not committed).
4. Replay: `cargo run --release -p ada-a5-real-qk-trace --example a3_natural_replay -- trace.adaqk` → `replay.txt`.

## Reproducibility caveat

Two back-to-back CPU captures with identical inputs produced different trace
bytes (`f7d05dc4…` vs `20c245c0…`), presumably from multithreaded bf16
reductions. The replay aggregates of the two traces agree to the 3rd–4th
decimal and every verdict below is unchanged; a bit-exact capture would need
a single-threaded/deterministic torch setting (not done here).
