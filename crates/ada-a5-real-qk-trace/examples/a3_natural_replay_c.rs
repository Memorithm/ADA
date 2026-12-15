//! ADA-A3 natural-trace replay, part 3: block-sparse, two-statistic block-sparse,
//! QK-box (first-order and two-half), hierarchical QK-box and projection-ordered
//! certified softmax on captured Qwen3 Q/K records (ADAQK01 v1 traces).
//! Companion of `a3_natural_replay` and `a3_natural_replay_b`.
//!
//! Usage: `cargo run --release -p ada-a5-real-qk-trace --example a3_natural_replay_c -- TRACE`
//!
//! For every record the dense f64 softmax of `score_scale * q.k` over the stored
//! visible keys is the oracle. Each candidate must return a certificate
//! `<= eps` and an observed L1 error `<=` its certificate (any violation makes the
//! process exit non-zero). Costs are logical; the table columns are
//! `rows_*` (primary) and `cost_*` (secondary):
//! - `block_sparse_b*`, `two_stat_b*` (score-level): all `n` scores are formed first, so
//!   dot MACs / dense is 1 by construction. rows = tokens exponentiated / n,
//!   cost = exp evaluations / n (dense softmax = 1);
//! - `qk_box_first_b*`, `qk_box_twostat_b*`, `qk_hier_b*_d*`: rows = key rows read at
//!   query time / n; cost = (rows read * d + box evaluations * 2d) / (n * d),
//!   counting each box bound as 2d products (`q_j*kmin_j` and `q_j*kmax_j`),
//!   box construction at prefill excluded;
//! - `proj_order`: rows = key rows read / n; cost = (rows * d + d) / (n * d)
//!   (the one extra direction dot).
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

use ada_a3_certified_softmax::{
    certified_block_sparse_softmax_accounted, certified_proj_order_softmax_accounted,
    certified_qk_box_first_order_softmax_accounted,
    certified_qk_box_hierarchical_softmax_accounted, certified_qk_box_two_stat_softmax_accounted,
    certified_two_stat_softmax_accounted, dense_qk_scores,
};
use ada_a5_real_qk_trace::{TraceRecord, read_trace_file};

const EPSILONS: [f64; 2] = [1.0e-2, 1.0e-4];
const BLOCK_SIZES: [usize; 3] = [8, 16, 32];
const HIER: [(usize, usize); 6] = [(16, 1), (16, 2), (16, 3), (32, 1), (32, 2), (32, 3)];
const SOUNDNESS_SLACK: f64 = 1.0e-9;

#[derive(Default)]
struct Acc {
    n: usize,
    sum: f64,
    values: Vec<f64>,
}

impl Acc {
    fn push(&mut self, v: f64) {
        self.n += 1;
        self.sum += v;
        self.values.push(v);
    }
    fn mean(&self) -> f64 {
        if self.n == 0 {
            f64::NAN
        } else {
            self.sum / self.n as f64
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
}

fn dense_softmax(record: &TraceRecord) -> Vec<f64> {
    let d = record.head_dim;
    let logits: Vec<f64> = record
        .keys
        .chunks_exact(d)
        .map(|k| record.score_scale * k.iter().zip(&record.query).map(|(a, b)| a * b).sum::<f64>())
        .collect();
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|l| (l - max).exp()).collect();
    let total: f64 = exps.iter().sum();
    exps.iter().map(|e| e / total).collect()
}

fn l1(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum()
}

type Table = BTreeMap<(String, u32, usize), (Acc, Acc)>;

fn push(table: &mut Table, label: &str, layer: u32, ei: usize, primary: f64, secondary: f64) {
    let e = table.entry((label.to_string(), layer, ei)).or_default();
    e.0.push(primary);
    e.1.push(secondary);
}

fn main() -> ExitCode {
    let Some(path) = env::args().nth(1) else {
        eprintln!("usage: a3_natural_replay_c TRACE");
        return ExitCode::from(2);
    };
    let corpus = match read_trace_file(&path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("trace error: {e:?}");
            return ExitCode::from(2);
        }
    };
    let meta = corpus.metadata();
    println!("capture_id={}", meta.capture_id);
    println!("model={} revision={}", meta.model_id, meta.model_revision);
    println!("records={}", corpus.len());

    let mut table: Table = BTreeMap::new();
    let mut violations = 0_usize;
    let mut cases = 0_usize;
    let mut per_mech: BTreeMap<String, (usize, usize, f64)> = BTreeMap::new();

    for record in corpus.records() {
        let d = record.head_dim;
        let n = record.key_count;
        let layer = record.layer_index;
        let dense = dense_softmax(record);
        let scores = match dense_qk_scores(&record.query, &record.keys, d, record.score_scale) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("scores error: {e}");
                return ExitCode::from(1);
            }
        };
        for (ei, &eps) in EPSILONS.iter().enumerate() {
            let mut check = |label: &str, probs: &[f64], cert: f64| {
                cases += 1;
                let stat = per_mech.entry(label.to_string()).or_insert((0, 0, 0.0));
                stat.0 += 1;
                let err = l1(probs, &dense);
                if cert > eps * (1.0 + SOUNDNESS_SLACK) || err > cert + SOUNDNESS_SLACK {
                    violations += 1;
                    stat.1 += 1;
                    eprintln!(
                        "VIOLATION {label} sample={} layer={layer} head={} pos={} eps={eps:e} err={err:e} cert={cert:e}",
                        record.sample_id, record.query_head_index, record.query_position
                    );
                }
                if cert > 0.0 {
                    stat.2 = stat.2.max(err / cert);
                }
            };

            for &b in &BLOCK_SIZES {
                match certified_block_sparse_softmax_accounted(&scores, b, eps) {
                    Ok((r, c)) => {
                        let label = format!("block_sparse_b{b}");
                        check(&label, &r.probabilities, r.certified_l1_bound);
                        push(
                            &mut table,
                            &label,
                            layer,
                            ei,
                            c.tokens_exponentiated as f64 / n as f64,
                            c.exp_evaluations as f64 / n as f64,
                        );
                    }
                    Err(e) => {
                        eprintln!("block_sparse error: {e}");
                        return ExitCode::from(1);
                    }
                }
                match certified_two_stat_softmax_accounted(&scores, b, eps) {
                    Ok((r, c)) => {
                        let label = format!("two_stat_b{b}");
                        check(&label, &r.probabilities, r.certified_l1_bound);
                        push(
                            &mut table,
                            &label,
                            layer,
                            ei,
                            c.tokens_exponentiated as f64 / n as f64,
                            c.exp_evaluations as f64 / n as f64,
                        );
                    }
                    Err(e) => {
                        eprintln!("two_stat error: {e}");
                        return ExitCode::from(1);
                    }
                }
                let first = certified_qk_box_first_order_softmax_accounted(
                    &record.query,
                    &record.keys,
                    d,
                    record.score_scale,
                    b,
                    eps,
                );
                let two = certified_qk_box_two_stat_softmax_accounted(
                    &record.query,
                    &record.keys,
                    d,
                    record.score_scale,
                    b,
                    eps,
                );
                for (name, res) in [("qk_box_first", first), ("qk_box_twostat", two)] {
                    match res {
                        Ok((r, c)) => {
                            let label = format!("{name}_b{b}");
                            check(&label, &r.probabilities, r.certified_l1_bound);
                            let rows = c.query_time_key_rows_read as f64 / n as f64;
                            let cost = (c.query_time_key_rows_read * d
                                + c.box_bound_evaluations * 2 * d)
                                as f64
                                / (n * d) as f64;
                            push(&mut table, &label, layer, ei, rows, cost);
                        }
                        Err(e) => {
                            eprintln!("{name} error: {e}");
                            return ExitCode::from(1);
                        }
                    }
                }
            }

            for &(b, depth) in &HIER {
                match certified_qk_box_hierarchical_softmax_accounted(
                    &record.query,
                    &record.keys,
                    d,
                    record.score_scale,
                    b,
                    depth,
                    eps,
                ) {
                    Ok((r, c)) => {
                        let label = format!("qk_hier_b{b}_d{depth}");
                        check(&label, &r.probabilities, r.certified_l1_bound);
                        let rows = c.query_time_key_rows_read as f64 / n as f64;
                        let cost = (c.query_time_key_rows_read * d
                            + c.box_bound_evaluations * 2 * d)
                            as f64
                            / (n * d) as f64;
                        push(&mut table, &label, layer, ei, rows, cost);
                    }
                    Err(e) => {
                        eprintln!("qk_hier error: {e}");
                        return ExitCode::from(1);
                    }
                }
            }

            match certified_proj_order_softmax_accounted(
                &record.query,
                &record.keys,
                d,
                record.score_scale,
                eps,
            ) {
                Ok((r, c)) => {
                    check("proj_order", &r.probabilities, r.certified_l1_bound);
                    let rows = c.query_time_key_rows_read as f64 / n as f64;
                    let cost = (c.query_time_key_rows_read * d + d) as f64 / (n * d) as f64;
                    push(&mut table, "proj_order", layer, ei, rows, cost);
                }
                Err(e) => {
                    eprintln!("proj_order error: {e}");
                    return ExitCode::from(1);
                }
            }
        }
    }

    println!("cases={cases} soundness_violations={violations}");
    for (label, (c, v, ratio)) in &per_mech {
        println!("soundness {label} cases={c} violations={v} max_err_over_cert={ratio:.3e}");
    }
    println!(
        "method	layer	eps	rows_mean	rows_median	cost_mean	cost_median	(see header of a3_natural_replay_c.rs for rows/cost definitions)"
    );
    let mut all: BTreeMap<(String, usize), (Acc, Acc)> = BTreeMap::new();
    for ((label, layer, ei), (r, m)) in &table {
        println!(
            "{label}	{layer}	{:e}	{:.4}	{:.4}	{:.4}	{:.4}",
            EPSILONS[*ei],
            r.mean(),
            r.median(),
            m.mean(),
            m.median()
        );
        let entry = all.entry((label.clone(), *ei)).or_default();
        for v in &r.values {
            entry.0.push(*v);
        }
        for v in &m.values {
            entry.1.push(*v);
        }
    }
    for ((label, ei), (r, m)) in &all {
        println!(
            "{label}	all	{:e}	{:.4}	{:.4}	{:.4}	{:.4}",
            EPSILONS[*ei],
            r.mean(),
            r.median(),
            m.mean(),
            m.median()
        );
    }
    if violations == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
