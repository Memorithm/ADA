//! ADA-A3 natural-trace replay, part 4: angular-cone bucket, cone tree,
//! split-dimension, PCA-rotated split-dimension and value-radius certified
//! softmax/attention on captured Qwen3 Q/K records (ADAQK01 v1) and, for
//! value-radius only, the paired V tensors (ADAV01 v1).
//! Companion of `a3_natural_replay`, `a3_natural_replay_b`, `a3_natural_replay_c`.
//!
//! Usage: `cargo run --release -p ada-a2-real-v-trace --example a3_natural_replay_d -- QK_TRACE V_TRACE`
//!
//! The dense f64 softmax of `score_scale * q.k` over the stored visible keys is the
//! oracle (for value-radius the dense output `sum_i p_i v_i`). Each candidate
//! must return a certificate within its budget and an observed error within its
//! certificate (any violation makes the process exit non-zero). Costs are
//! logical. Table columns `rows_*` (primary) and `cost_*` (secondary):
//! - `cone_bucket_*`: rows = key rows read / n; cost = (rows read + centroid
//!   dots) / n (each a length-d dot; dense = 1);
//! - `cone_tree_leaf*`: same definitions;
//! - `split_dim_m*`: rows = rows completed / n; cost = total MACs / (n*d);
//! - `pca_split_m*`: rows = rows completed / n; cost = per-query MACs (incl. the
//!   d*d query rotation) / (n*d); basis = PCA of each record's own keys;
//! - `value_radius_*`: budget `epsilon_out = rho * max_i ||v_i||` over the visible
//!   values, rho in {5e-1, 1e-1, 1e-2}; rows = key rows read / n; cost = (key rows +
//!   value rows read) / (2n). Values come from a separate capture of the same
//!   inputs (see the evidence PROVENANCE.md), paired by (sample, layer, kv head).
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

use ada_a2_real_v_trace::read_value_trace_file;
use ada_a3_certified_softmax::{
    ValueRadiusInput, ValueRadiusMode, certified_cone_bucket_softmax_accounted,
    certified_cone_tree_softmax_accounted, certified_pca_rotated_softmax_accounted,
    certified_split_dim_softmax_accounted, certified_value_radius_attention_accounted,
    pca_rotation,
};
use ada_a5_real_qk_trace::{TraceRecord, read_trace_file};

const EPSILONS: [f64; 2] = [1.0e-2, 1.0e-4];
const REL_EPS_OUT: [f64; 3] = [5.0e-1, 1.0e-1, 1.0e-2];
const CONE_BUCKET: [(f64, f64); 3] = [(1.05, 0.7), (1.1, 0.9), (1.25, 0.5)];
const LEAF_SIZES: [usize; 2] = [4, 16];
const SPLITS: [usize; 3] = [16, 32, 64];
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

fn l2(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

type Table = BTreeMap<(String, u32, usize), (Acc, Acc)>;

fn push(table: &mut Table, label: &str, layer: u32, ei: usize, primary: f64, secondary: f64) {
    let e = table.entry((label.to_string(), layer, ei)).or_default();
    e.0.push(primary);
    e.1.push(secondary);
}

fn eps_of(label: &str, ei: usize) -> f64 {
    if label.starts_with("value_radius") {
        REL_EPS_OUT[ei]
    } else {
        EPSILONS[ei]
    }
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let (Some(qk_path), Some(v_path)) = (args.next(), args.next()) else {
        eprintln!("usage: a3_natural_replay_d QK_TRACE V_TRACE");
        return ExitCode::from(2);
    };
    let corpus = match read_trace_file(&qk_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("trace error: {e:?}");
            return ExitCode::from(2);
        }
    };
    let vcorpus = match read_value_trace_file(&v_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("value trace error: {e:?}");
            return ExitCode::from(2);
        }
    };
    let meta = corpus.metadata();
    println!("capture_id={}", meta.capture_id);
    println!("model={} revision={}", meta.model_id, meta.model_revision);
    println!("records={}", corpus.len());
    println!("v_capture_id={}", vcorpus.metadata().capture_id);
    println!("v_records={}", vcorpus.len());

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
        let Some(vrec) = vcorpus.find_record(&record.sample_id, layer, record.kv_head_index) else {
            eprintln!(
                "no V record for {} layer {layer} kv {}",
                record.sample_id, record.kv_head_index
            );
            return ExitCode::from(1);
        };
        let mut values = Vec::with_capacity(n * d);
        for p in 0..n as u64 {
            match vrec.row(record.key_start_position + p) {
                Ok(row) => values.extend_from_slice(row),
                Err(e) => {
                    eprintln!("V row error: {e:?}");
                    return ExitCode::from(1);
                }
            }
        }
        let mut dense_out = vec![0.0_f64; d];
        for (p, row) in dense.iter().zip(values.chunks_exact(d)) {
            for (o, v) in dense_out.iter_mut().zip(row) {
                *o += p * v;
            }
        }
        let vmax = values
            .chunks_exact(d)
            .map(|r| r.iter().map(|v| v * v).sum::<f64>().sqrt())
            .fold(0.0_f64, f64::max);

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

            for &(rho, tau) in &CONE_BUCKET {
                match certified_cone_bucket_softmax_accounted(
                    &record.query,
                    &record.keys,
                    d,
                    record.score_scale,
                    eps,
                    rho,
                    tau,
                ) {
                    Ok((r, c)) => {
                        let label = format!("cone_bucket_r{rho}_t{tau}");
                        check(&label, &r.probabilities, r.certified_l1_bound);
                        push(
                            &mut table,
                            &label,
                            layer,
                            ei,
                            c.query_time_key_rows_read as f64 / n as f64,
                            (c.query_time_key_rows_read + c.query_time_centroid_dots) as f64
                                / n as f64,
                        );
                    }
                    Err(e) => {
                        eprintln!("cone_bucket error: {e}");
                        return ExitCode::from(1);
                    }
                }
            }
            for &leaf in &LEAF_SIZES {
                match certified_cone_tree_softmax_accounted(
                    &record.query,
                    &record.keys,
                    d,
                    record.score_scale,
                    eps,
                    leaf,
                ) {
                    Ok((r, c)) => {
                        let label = format!("cone_tree_leaf{leaf}");
                        check(&label, &r.probabilities, r.certified_l1_bound);
                        push(
                            &mut table,
                            &label,
                            layer,
                            ei,
                            c.query_time_key_rows_read as f64 / n as f64,
                            (c.query_time_key_rows_read + c.query_time_centroid_dots) as f64
                                / n as f64,
                        );
                    }
                    Err(e) => {
                        eprintln!("cone_tree error: {e}");
                        return ExitCode::from(1);
                    }
                }
            }
            for &m in &SPLITS {
                match certified_split_dim_softmax_accounted(
                    &record.query,
                    &record.keys,
                    d,
                    record.score_scale,
                    eps,
                    m,
                ) {
                    Ok((r, c)) => {
                        let label = format!("split_dim_m{m}");
                        check(&label, &r.probabilities, r.certified_l1_bound);
                        push(
                            &mut table,
                            &label,
                            layer,
                            ei,
                            c.rows_completed as f64 / n as f64,
                            c.total_macs() as f64 / (n * d) as f64,
                        );
                    }
                    Err(e) => {
                        eprintln!("split_dim error: {e}");
                        return ExitCode::from(1);
                    }
                }
                match certified_pca_rotated_softmax_accounted(
                    &record.query,
                    &record.keys,
                    d,
                    record.score_scale,
                    eps,
                    m,
                    &rotation,
                ) {
                    Ok((r, c)) => {
                        let label = format!("pca_split_m{m}");
                        check(&label, &r.probabilities, r.certified_l1_bound);
                        push(
                            &mut table,
                            &label,
                            layer,
                            ei,
                            c.split.rows_completed as f64 / n as f64,
                            c.per_query_macs() as f64 / (n * d) as f64,
                        );
                    }
                    Err(e) => {
                        eprintln!("pca_split error: {e}");
                        return ExitCode::from(1);
                    }
                }
            }
        }

        for (ei, &rel) in REL_EPS_OUT.iter().enumerate() {
            let eps_out = rel * vmax;
            for (name, mode) in [
                ("uncentered", ValueRadiusMode::Uncentered),
                ("centered", ValueRadiusMode::Centered),
                ("suffix", ValueRadiusMode::SuffixCentered),
            ] {
                let input = ValueRadiusInput {
                    query: &record.query,
                    keys: &record.keys,
                    values: &values,
                    head_dim: d,
                    value_dim: d,
                    score_scale: record.score_scale,
                    epsilon_out: eps_out,
                };
                match certified_value_radius_attention_accounted(&input, mode) {
                    Ok((out, c)) => {
                        let label = format!("value_radius_{name}");
                        cases += 1;
                        let stat = per_mech.entry(label.clone()).or_insert((0, 0, 0.0));
                        stat.0 += 1;
                        let err = l2(&out.output, &dense_out);
                        let cert = out.certified_l2_bound;
                        if cert > eps_out * (1.0 + SOUNDNESS_SLACK) || err > cert + SOUNDNESS_SLACK
                        {
                            violations += 1;
                            stat.1 += 1;
                            eprintln!(
                                "VIOLATION {label} sample={} layer={layer} head={} pos={} rel={rel:e} err={err:e} cert={cert:e}",
                                record.sample_id, record.query_head_index, record.query_position
                            );
                        }
                        if cert > 0.0 {
                            stat.2 = stat.2.max(err / cert);
                        }
                        push(
                            &mut table,
                            &label,
                            layer,
                            ei,
                            c.key_rows_read as f64 / n as f64,
                            (c.key_rows_read + c.value_rows_read) as f64 / (2 * n) as f64,
                        );
                    }
                    Err(e) => {
                        eprintln!("value_radius error: {e}");
                        return ExitCode::from(1);
                    }
                }
            }
        }
    }

    println!("cases={cases} soundness_violations={violations}");
    for (label, (c, v, ratio)) in &per_mech {
        println!("soundness {label} cases={c} violations={v} max_err_over_cert={ratio:.3e}");
    }
    println!(
        "method	layer	eps	rows_mean	rows_median	cost_mean	cost_median	(see header of a3_natural_replay_d.rs for rows/cost definitions; value_radius eps = relative budget rho)"
    );
    let mut all: BTreeMap<(String, usize), (Acc, Acc)> = BTreeMap::new();
    for ((label, layer, ei), (r, m)) in &table {
        println!(
            "{label}	{layer}	{:e}	{:.4}	{:.4}	{:.4}	{:.4}",
            eps_of(label, *ei),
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
            eps_of(label, *ei),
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
