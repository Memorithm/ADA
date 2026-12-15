//! ADA-A3 natural-trace replay, part 5: temporal-anchor certificate reuse on
//! greedy-decoding Qwen3 Q/K records (ADAQK01 v1 traces written by
//! `tools/capture_qwen3_decode.py`). Companion of `a3_natural_replay` to
//! `a3_natural_replay_d`.
//!
//! Usage: `cargo run --release -p ada-a5-real-qk-trace --example a3_natural_replay_e -- TRACE`
//!
//! The trace must pass `validate_unique_record_identities`. Records are grouped
//! into sequences by (sample, layer, query head) and ordered by query position;
//! positions must be consecutive. One `TemporalAnchorScreen` is created per
//! sequence and epsilon and stepped once per decode step over the full cached
//! key store (`key_count = query_position + 1`).
//!
//! Oracle: dense f64 softmax of `score_scale * q.k` over the stored keys. A case
//! is a violation if the certificate exceeds epsilon or the observed L1 error
//! exceeds the certificate (slack 1e-9); a step error (for example a changed
//! stored key row) is counted as a failure. Either makes the process exit
//! non-zero. Costs are logical:
//! - rows = rows completed exactly / n (new rows included);
//! - cost = (anchor-distance MACs + completion MACs) / (n * d); the integrity
//!   guard reads, the sort and the transcendental evaluations are reported by
//!   the library but not included;
//! - step 0 of each sequence has no anchors and completes every row; it is
//!   reported separately ("cold") from steps 1.. ("warm").
//!
//! Geometry: relative query step `|q_t - q_(t-1)| / |q_t|` and cosine between
//! consecutive queries of the same head.
#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::print_stdout,
    clippy::print_stderr
)]

use std::collections::BTreeMap;
use std::env;
use std::process::ExitCode;

use ada_a3_certified_softmax::TemporalAnchorScreen;
use ada_a5_real_qk_trace::{TraceRecord, read_trace_file, validate_unique_record_identities};

const EPSILONS: [f64; 2] = [1.0e-2, 1.0e-4];
const SOUNDNESS_SLACK: f64 = 1.0e-9;

#[derive(Default)]
struct Acc {
    values: Vec<f64>,
}

impl Acc {
    fn push(&mut self, v: f64) {
        self.values.push(v);
    }
    fn mean(&self) -> f64 {
        if self.values.is_empty() {
            f64::NAN
        } else {
            self.values.iter().sum::<f64>() / self.values.len() as f64
        }
    }
    fn median(&self) -> f64 {
        let mut v = self.values.clone();
        if v.is_empty() {
            return f64::NAN;
        }
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    }
    fn frac_below(&self, t: f64) -> f64 {
        if self.values.is_empty() {
            return f64::NAN;
        }
        self.values.iter().filter(|&&v| v < t).count() as f64 / self.values.len() as f64
    }
    fn max(&self) -> f64 {
        self.values.iter().copied().fold(f64::NAN, f64::max)
    }
    fn min(&self) -> f64 {
        self.values.iter().copied().fold(f64::NAN, f64::min)
    }
}

#[derive(Default)]
struct Cell {
    rows: Acc,
    cost: Acc,
    anchors: Acc,
}

fn dense_softmax(record: &TraceRecord) -> Vec<f64> {
    let d = record.head_dim;
    let logits: Vec<f64> = record
        .keys
        .chunks_exact(d)
        .map(|k| record.score_scale * record.query.iter().zip(k).map(|(a, b)| a * b).sum::<f64>())
        .collect();
    let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = logits.iter().map(|z| (z - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|x| x / s).collect()
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn main() -> ExitCode {
    let Some(path) = env::args().nth(1) else {
        eprintln!("usage: a3_natural_replay_e TRACE");
        return ExitCode::from(2);
    };
    let corpus = match read_trace_file(&path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("cannot read trace: {e}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = validate_unique_record_identities(&corpus) {
        eprintln!("{e}");
        return ExitCode::from(2);
    }
    println!("records: {} (unique record identities: ok)", corpus.len());

    let mut seqs: BTreeMap<(String, u32, u32), Vec<&TraceRecord>> = BTreeMap::new();
    for r in corpus.records() {
        seqs.entry((r.sample_id.clone(), r.layer_index, r.query_head_index))
            .or_default()
            .push(r);
    }
    let mut prefix_mismatch = 0_usize;
    for v in seqs.values_mut() {
        v.sort_by_key(|r| r.query_position);
        for w in v.windows(2) {
            if w[1].query_position != w[0].query_position + 1
                || w[0].key_start_position != 0
                || w[1].key_count != w[0].key_count + 1
            {
                eprintln!("non-consecutive decode sequence for {}", w[0].sample_id);
                return ExitCode::from(2);
            }
            let old = &w[0].keys;
            if old
                .iter()
                .zip(&w[1].keys)
                .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                prefix_mismatch += 1;
            }
        }
    }
    let steps_per_seq = seqs.values().map(Vec::len).max().unwrap_or(0);
    println!(
        "sequences: {} (sample x layer x query head), steps per sequence: {steps_per_seq}, cached-key prefix mismatches between consecutive steps: {prefix_mismatch}",
        seqs.len()
    );

    // Geometry of consecutive queries, per layer.
    let mut geo: BTreeMap<u32, (Acc, Acc)> = BTreeMap::new();
    for ((_, layer, _), v) in &seqs {
        let g = geo.entry(*layer).or_default();
        for w in v.windows(2) {
            let (a, b) = (&w[0].query, &w[1].query);
            let diff: Vec<f64> = b.iter().zip(a).map(|(x, y)| x - y).collect();
            g.0.push(norm(&diff) / norm(b));
            let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            g.1.push(dot / (norm(a) * norm(b)));
        }
    }
    println!();
    println!("layer  rel_step_mean  rel_step_median  cos_mean  cos_median");
    for (layer, (s, c)) in &geo {
        println!(
            "{layer:>5}  {:>13.3}  {:>15.3}  {:>8.3}  {:>10.3}",
            s.mean(),
            s.median(),
            c.mean(),
            c.median()
        );
    }

    let mut cases = 0_usize;
    let mut violations = 0_usize;
    let mut failures = 0_usize;
    let mut max_ratio = 0.0_f64;
    // (eps index, layer or u32::MAX for all, warm) -> cell
    let mut cells: BTreeMap<(usize, u32, bool), Cell> = BTreeMap::new();
    for (ei, &eps) in EPSILONS.iter().enumerate() {
        for ((_, layer, _), v) in &seqs {
            let d = v[0].head_dim;
            let Ok(mut screen) = TemporalAnchorScreen::new(d, v[0].score_scale) else {
                failures += 1;
                continue;
            };
            for (t, r) in v.iter().enumerate() {
                let n = r.key_count;
                cases += 1;
                let (sm, cost) = match screen.step(&r.query, &r.keys, eps) {
                    Ok(x) => x,
                    Err(e) => {
                        eprintln!("step error ({} L{} t{t}): {e}", r.sample_id, r.layer_index);
                        failures += 1;
                        break;
                    }
                };
                let dense = dense_softmax(r);
                let l1: f64 = sm
                    .probabilities
                    .iter()
                    .zip(&dense)
                    .map(|(a, b)| (a - b).abs())
                    .sum();
                let cert = sm.certified_l1_bound;
                if cert > eps + SOUNDNESS_SLACK || l1 > cert + SOUNDNESS_SLACK {
                    violations += 1;
                }
                if cert > 0.0 {
                    max_ratio = max_ratio.max(l1 / cert);
                }
                let rows = cost.rows_completed as f64 / n as f64;
                let c = cost.total_macs(d) as f64 / (n * d) as f64;
                let warm = t > 0;
                for key in [(ei, *layer, warm), (ei, u32::MAX, warm)] {
                    let cell = cells.entry(key).or_default();
                    cell.rows.push(rows);
                    cell.cost.push(c);
                    cell.anchors.push(cost.distinct_anchors as f64);
                }
            }
        }
    }

    println!();
    println!(
        "eps     layer  phase  steps  rows_mean  rows_min  cost_mean  cost_median  cost_max  frac_cost<1  anchors_mean"
    );
    for ((ei, layer, warm), cell) in &cells {
        let l = if *layer == u32::MAX {
            "all".to_string()
        } else {
            layer.to_string()
        };
        println!(
            "{:<7.0e} {l:>5}  {:>5}  {:>5}  {:>9.4}  {:>8.4}  {:>9.4}  {:>11.4}  {:>8.4}  {:>11.3}  {:>12.1}",
            EPSILONS[*ei],
            if *warm { "warm" } else { "cold" },
            cell.rows.values.len(),
            cell.rows.mean(),
            cell.rows.min(),
            cell.cost.mean(),
            cell.cost.median(),
            cell.cost.max(),
            cell.cost.frac_below(1.0),
            cell.anchors.mean()
        );
    }
    println!();
    println!(
        "soundness: {cases} checked cases, {violations} violations, {failures} step failures; max observed L1 / certificate {max_ratio:.3}"
    );
    if violations == 0 && failures == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
