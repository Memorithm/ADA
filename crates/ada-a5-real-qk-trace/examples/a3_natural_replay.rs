//! ADA-A3 natural-trace replay: norm-order, norm-sum and reduced-rank
//! certified softmax on captured Qwen3 Q/K records (ADAQK01 v1 traces).
//!
//! Usage: `cargo run --release -p ada-a5-real-qk-trace --example a3_natural_replay -- TRACE`
//!
//! For every record the dense f64 softmax of `score_scale * q·k` over the stored
//! visible keys is the oracle. Each candidate must return a certificate
//! `≤ ε` and an observed L1 error `≤` its certificate (soundness is checked,
//! and any violation makes the process exit non-zero). Costs are logical: key
//! rows completed exactly, and for reduced rank the per-query MACs relative to
//! the dense `n·d` MACs (prefill excluded, as in the synthetic study).
#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::print_stdout,
    clippy::print_stderr
)]

use std::collections::BTreeMap;
use std::env;
use std::process::ExitCode;

use ada_a3_certified_softmax::{
    certified_norm_order_softmax_accounted, certified_norm_sum_softmax_accounted,
    certified_reduced_rank_softmax_accounted, pca_rotation,
};
use ada_a5_real_qk_trace::{TraceRecord, read_trace_file};

const EPSILONS: [f64; 2] = [1.0e-2, 1.0e-4];
const RANKS: [usize; 4] = [4, 8, 16, 32];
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

fn dense_softmax(record: &TraceRecord) -> (Vec<f64>, f64) {
    let d = record.head_dim;
    let logits: Vec<f64> = record
        .keys
        .chunks_exact(d)
        .map(|k| record.score_scale * k.iter().zip(&record.query).map(|(a, b)| a * b).sum::<f64>())
        .collect();
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|l| (l - max).exp()).collect();
    let total: f64 = exps.iter().sum();
    let probs: Vec<f64> = exps.iter().map(|e| e / total).collect();
    let mean = logits.iter().sum::<f64>() / logits.len() as f64;
    let var = logits.iter().map(|l| (l - mean).powi(2)).sum::<f64>() / logits.len() as f64;
    (probs, var.sqrt())
}

fn l1(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum()
}

fn main() -> ExitCode {
    let Some(path) = env::args().nth(1) else {
        eprintln!("usage: a3_natural_replay TRACE");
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

    // key: (label, layer, eps index) -> fraction accumulator
    let mut rows: BTreeMap<(String, u32, usize), Acc> = BTreeMap::new();
    let mut macs: BTreeMap<(String, u32, usize), Acc> = BTreeMap::new();
    let mut logit_std: BTreeMap<u32, Acc> = BTreeMap::new();
    let mut norm_cv: BTreeMap<u32, Acc> = BTreeMap::new();
    let mut cs_gap: BTreeMap<u32, Acc> = BTreeMap::new();
    let mut violations = 0_usize;
    let mut cases = 0_usize;
    let mut max_ratio_err_to_cert = 0.0_f64;

    for record in corpus.records() {
        let d = record.head_dim;
        let n = record.key_count;
        let layer = record.layer_index;
        let (dense, std) = dense_softmax(record);
        logit_std.entry(layer).or_default().push(std);
        let norms: Vec<f64> = record
            .keys
            .chunks_exact(d)
            .map(|k| k.iter().map(|v| v * v).sum::<f64>().sqrt())
            .collect();
        let norm_mean = norms.iter().sum::<f64>() / n as f64;
        let norm_var = norms.iter().map(|x| (x - norm_mean).powi(2)).sum::<f64>() / n as f64;
        norm_cv
            .entry(layer)
            .or_default()
            .push(norm_var.sqrt() / norm_mean);
        // Cauchy–Schwarz logit upper bound minus the true max logit (logit units).
        let q_norm = record.query.iter().map(|v| v * v).sum::<f64>().sqrt();
        let max_norm = norms.iter().copied().fold(0.0, f64::max);
        let max_logit = record
            .keys
            .chunks_exact(d)
            .map(|k| {
                record.score_scale * k.iter().zip(&record.query).map(|(a, b)| a * b).sum::<f64>()
            })
            .fold(f64::NEG_INFINITY, f64::max);
        cs_gap
            .entry(layer)
            .or_default()
            .push(record.score_scale * q_norm * max_norm - max_logit);
        let rotation = match pca_rotation(&record.keys, d) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("pca error: {e}");
                return ExitCode::from(1);
            }
        };
        for (ei, &eps) in EPSILONS.iter().enumerate() {
            let mut check = |label: &str, probs: &[f64], cert: f64| {
                cases += 1;
                let err = l1(probs, &dense);
                if cert > eps * (1.0 + SOUNDNESS_SLACK) || err > cert + SOUNDNESS_SLACK {
                    violations += 1;
                    eprintln!(
                        "VIOLATION {label} sample={} layer={layer} head={} pos={} eps={eps:e} err={err:e} cert={cert:e}",
                        record.sample_id, record.query_head_index, record.query_position
                    );
                }
                if cert > 0.0 {
                    max_ratio_err_to_cert = max_ratio_err_to_cert.max(err / cert);
                }
            };
            let (order_out, order_cost) = match certified_norm_order_softmax_accounted(
                &record.query,
                &record.keys,
                d,
                record.score_scale,
                eps,
            ) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("norm_order error: {e}");
                    return ExitCode::from(1);
                }
            };
            check(
                "norm_order",
                &order_out.probabilities,
                order_out.certified_l1_bound,
            );
            let frac = order_cost.query_time_key_rows_read as f64 / n as f64;
            rows.entry(("norm_order".into(), layer, ei))
                .or_default()
                .push(frac);
            macs.entry(("norm_order".into(), layer, ei))
                .or_default()
                .push(frac);

            let (sum_out, sum_cost) = match certified_norm_sum_softmax_accounted(
                &record.query,
                &record.keys,
                d,
                record.score_scale,
                eps,
            ) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("norm_sum error: {e}");
                    return ExitCode::from(1);
                }
            };
            check(
                "norm_sum",
                &sum_out.probabilities,
                sum_out.certified_l1_bound,
            );
            let frac = sum_cost.query_time_key_rows_read as f64 / n as f64;
            rows.entry(("norm_sum".into(), layer, ei))
                .or_default()
                .push(frac);
            macs.entry(("norm_sum".into(), layer, ei))
                .or_default()
                .push(frac);

            let mut best = f64::INFINITY;
            let mut best_rows = 1.0;
            for &rank in &RANKS {
                let basis = &rotation[..rank * d];
                let (rr, rr_cost) = match certified_reduced_rank_softmax_accounted(
                    &record.query,
                    &record.keys,
                    d,
                    record.score_scale,
                    eps,
                    rank,
                    basis,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("reduced_rank error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let label = format!("reduced_rank_r{rank}");
                check(&label, &rr.probabilities, rr.certified_l1_bound);
                let row_frac = rr_cost.rows_completed as f64 / n as f64;
                let mac_frac = rr_cost.per_query_macs() as f64 / rr_cost.dense_macs as f64;
                rows.entry((label.clone(), layer, ei))
                    .or_default()
                    .push(row_frac);
                macs.entry((label, layer, ei)).or_default().push(mac_frac);
                if mac_frac < best {
                    best = mac_frac;
                    best_rows = row_frac;
                }
            }
            rows.entry(("reduced_rank_best_posthoc".into(), layer, ei))
                .or_default()
                .push(best_rows);
            macs.entry(("reduced_rank_best_posthoc".into(), layer, ei))
                .or_default()
                .push(best);
        }
    }

    println!(
        "cases={cases} soundness_violations={violations} max_err_over_cert={max_ratio_err_to_cert:.3e}"
    );
    for (layer, acc) in &logit_std {
        println!(
            "logit_std layer={layer} mean={:.3} median={:.3}",
            acc.mean(),
            acc.median()
        );
    }
    for (layer, acc) in &norm_cv {
        println!(
            "key_norm_cv layer={layer} mean={:.4} median={:.4}",
            acc.mean(),
            acc.median()
        );
    }
    for (layer, acc) in &cs_gap {
        println!(
            "cauchy_schwarz_gap_logits layer={layer} mean={:.3} median={:.3}",
            acc.mean(),
            acc.median()
        );
    }
    println!("method	layer	eps	rows_mean	rows_median	macs_over_dense_mean	macs_over_dense_median");
    let mut all: BTreeMap<(String, usize), (Acc, Acc)> = BTreeMap::new();
    for ((label, layer, ei), r) in &rows {
        let m = &macs[&(label.clone(), *layer, *ei)];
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
