//! ADA-A3 natural-trace replay, part 2: Hölder-mixed, mean-centered,
//! quantized-screen and two-stage reduced-rank certified softmax on captured
//! Qwen3 Q/K records (ADAQK01 v1 traces). Companion of `a3_natural_replay`.
//!
//! Usage: `cargo run --release -p ada-a5-real-qk-trace --example a3_natural_replay_b -- TRACE`
//!
//! For every record the dense f64 softmax of `score_scale * q.k` over the stored
//! visible keys is the oracle. Each candidate must return a certificate
//! `<= eps` and an observed L1 error `<=` its certificate (any violation makes the
//! process exit non-zero). Costs are logical. Per mechanism:
//! - holder: key rows read / n (norms only, no extra MACs);
//! - centered: (rows * d + d) / (n * d), the extra d is the q.mu dot;
//! - `quant_screen`: exact rows / n, and net traffic `bits/16 + exact rows / n`
//!   (fp16 dense baseline, as in the mechanism document);
//! - `two_stage`: per-query MACs / dense MACs (prefill excluded) for the five
//!   rank pairs of the mechanism document, plus the post-hoc best pair.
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
    certified_centered_softmax_accounted, certified_holder_softmax_accounted,
    certified_quant_screen_softmax_accounted, certified_two_stage_softmax_accounted, pca_rotation,
};
use ada_a5_real_qk_trace::{TraceRecord, read_trace_file};

const EPSILONS: [f64; 2] = [1.0e-2, 1.0e-4];
const QUANT_BITS: [u32; 3] = [4, 6, 8];
const RANK_PAIRS: [(usize, usize); 5] = [(2, 8), (2, 16), (4, 16), (4, 32), (8, 32)];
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

/// One accumulator pair per (label, layer, eps index): primary cost and secondary cost.
type Table = BTreeMap<(String, u32, usize), (Acc, Acc)>;

fn push(table: &mut Table, label: &str, layer: u32, ei: usize, primary: f64, secondary: f64) {
    let e = table.entry((label.to_string(), layer, ei)).or_default();
    e.0.push(primary);
    e.1.push(secondary);
}

fn main() -> ExitCode {
    let Some(path) = env::args().nth(1) else {
        eprintln!("usage: a3_natural_replay_b TRACE");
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

    // primary = rows fraction (holder/centered/quant/two_stage), secondary = MAC or traffic fraction.
    let mut table: Table = BTreeMap::new();
    let mut violations = 0_usize;
    let mut cases = 0_usize;
    let mut per_mech: BTreeMap<String, (usize, usize, f64)> = BTreeMap::new();

    for record in corpus.records() {
        let d = record.head_dim;
        let n = record.key_count;
        let layer = record.layer_index;
        let dense = dense_softmax(record);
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

            let (h, hc) = match certified_holder_softmax_accounted(
                &record.query,
                &record.keys,
                d,
                record.score_scale,
                eps,
            ) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("holder error: {e}");
                    return ExitCode::from(1);
                }
            };
            check("holder", &h.probabilities, h.certified_l1_bound);
            let frac = hc.query_time_key_rows_read as f64 / n as f64;
            push(&mut table, "holder", layer, ei, frac, frac);

            let (c, cc) = match certified_centered_softmax_accounted(
                &record.query,
                &record.keys,
                d,
                record.score_scale,
                eps,
            ) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("centered error: {e}");
                    return ExitCode::from(1);
                }
            };
            check("centered", &c.probabilities, c.certified_l1_bound);
            let rows = cc.query_time_key_rows_read as f64 / n as f64;
            let macs =
                (cc.query_time_key_rows_read * d + cc.extra_query_macs) as f64 / (n * d) as f64;
            push(&mut table, "centered", layer, ei, rows, macs);

            for &bits in &QUANT_BITS {
                let (qs, qc) = match certified_quant_screen_softmax_accounted(
                    &record.query,
                    &record.keys,
                    d,
                    record.score_scale,
                    eps,
                    bits,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("quant_screen error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let label = format!("quant_screen_b{bits}");
                check(&label, &qs.probabilities, qs.certified_l1_bound);
                let rows = qc.exact_rows_read as f64 / n as f64;
                let net = f64::from(bits) / 16.0 + rows;
                push(&mut table, &label, layer, ei, rows, net);
            }

            let mut best_macs = f64::INFINITY;
            let mut best_rows = 1.0;
            for &(r1, r2) in &RANK_PAIRS {
                let basis = &rotation[..r2 * d];
                let (ts, tc) = match certified_two_stage_softmax_accounted(
                    &record.query,
                    &record.keys,
                    d,
                    record.score_scale,
                    eps,
                    (r1, r2),
                    basis,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("two_stage error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let label = format!("two_stage_r{r1}_{r2}");
                check(&label, &ts.probabilities, ts.certified_l1_bound);
                let rows = tc.rows_completed as f64 / n as f64;
                let macs = tc.per_query_macs() as f64 / tc.dense_macs as f64;
                push(&mut table, &label, layer, ei, rows, macs);
                if macs < best_macs {
                    best_macs = macs;
                    best_rows = rows;
                }
            }
            push(
                &mut table,
                "two_stage_best_posthoc",
                layer,
                ei,
                best_rows,
                best_macs,
            );
        }
    }

    println!("cases={cases} soundness_violations={violations}");
    for (label, (c, v, ratio)) in &per_mech {
        println!("soundness {label} cases={c} violations={v} max_err_over_cert={ratio:.3e}");
    }
    println!(
        "method	layer	eps	rows_mean	rows_median	cost_mean	cost_median	(cost: holder=rows, centered=MACs/dense, quant_screen=bits/16+rows, two_stage=MACs/dense)"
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
