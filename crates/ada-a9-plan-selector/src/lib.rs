//! ADA-A9: deterministic execution-plan selection for exact attention.
//!
//! The selector consumes measurable workload signals and returns one of the
//! qualified exact plans (dense, A4 paged branch-and-bound, A5 hierarchical,
//! A5 content-aware) together with the rationale that drove the choice. All
//! thresholds trace back to the Thor L1/L2 evidence: pruning gains were
//! measured at 1.08x-1.24x on large natural workloads, while small workloads
//! paid more in bookkeeping than they saved.

#![forbid(unsafe_code)]

use ada_core::AttentionCase;

/// The exact execution plans available to the workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionPlan {
    /// Straight dense evaluation (ADA-A1 oracle family).
    Dense,
    /// ADA-A4 paged subset-threshold branch-and-bound.
    PagedBranchAndBound,
    /// ADA-A5 E0/E5 hierarchical key-box controller.
    Hierarchical,
    /// ADA-A5 E2 content-aware hybrid-bound controller.
    ContentAware,
}

/// Why a plan was chosen; carried next to the plan for evidence trails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rationale(pub &'static str);

/// Measurable signals extracted from a concrete workload.
#[derive(Debug, Clone, Copy)]
pub struct PlanSignals {
    /// Number of keys (sequence length).
    pub key_count: usize,
    /// Head dimension.
    pub head_dim: usize,
    /// KV page size available for paged controllers; 0 means "no paging".
    pub page_size: usize,
    /// Largest absolute logit magnitude, used for the certified degenerate-
    /// magnitude check (`ulp((alpha-1) * max |logit|) >= 0.5`).
    pub max_abs_logit: f64,
    /// Softmax/entmax alpha in (1, 2].
    pub alpha: f64,
}

/// Below this key count every measured candidate was slower than dense.
const DENSE_CROSSOVER_KEY_COUNT: usize = 256;
/// Above this ratio of pages-to-load bookkeeping wins dominate hierarchical
/// traversal and content-aware partitioning is preferred.
const HIERARCHICAL_PAGE_RATIO_THRESHOLD: usize = 8;

impl PlanSignals {
    fn validate(&self) -> Result<(), &'static str> {
        if self.key_count == 0 || self.head_dim == 0 {
            return Err("ADA-A9 key_count and head_dim must be non-zero");
        }
        if !self.max_abs_logit.is_finite() {
            return Err("ADA-A9 max_abs_logit must be finite");
        }
        if !(self.alpha > 1.0 && self.alpha <= 2.0) {
            return Err("ADA-A9 alpha must lie in (1, 2]");
        }
        Ok(())
    }

    fn extreme_magnitude(&self) -> bool {
        let scale = self.alpha - 1.0;
        let max_scaled = scale * self.max_abs_logit.abs();
        // ulp(max_scaled) >= 0.5 uses the A4 collapse threshold. A4 evaluates it
        // on the signed maximum of the scaled scores, while this check uses the
        // largest absolute logit, so it triggers whenever A4's bracket collapses
        // and can also trigger when only a large negative logit is present
        // (a conservative superset that falls back to Dense).
        if !max_scaled.is_finite() || max_scaled <= 0.0 {
            return false;
        }
        let next = f64::from_bits(max_scaled.to_bits() + 1);
        next - max_scaled >= 0.5
    }
}

/// Select the execution plan deterministically with its rationale.
///
/// # Errors
///
/// Returns an error when the signals violate the structural contract.
#[must_use = "the selected plan should drive the actual dispatch"]
pub fn select_plan(signals: &PlanSignals) -> Result<(ExecutionPlan, Rationale), &'static str> {
    signals.validate()?;

    if signals.extreme_magnitude() {
        return Ok((
            ExecutionPlan::Dense,
            Rationale(
                "degenerate magnitude regime: bracket collapse makes subset thresholds \
                 unusable, dense path finalizes through the certified normalization",
            ),
        ));
    }

    if signals.key_count < DENSE_CROSSOVER_KEY_COUNT {
        return Ok((
            ExecutionPlan::Dense,
            Rationale(
                "key count below the measured crossover where pruning bookkeeping \
                 costs more than it saves",
            ),
        ));
    }

    if signals.page_size == 0 {
        return Ok((
            ExecutionPlan::Dense,
            Rationale("no page geometry supplied, paged controllers are unavailable"),
        ));
    }

    let pages_per_leaf_window = signals.key_count / signals.page_size.max(1);
    if pages_per_leaf_window >= HIERARCHICAL_PAGE_RATIO_THRESHOLD {
        return Ok((
            ExecutionPlan::ContentAware,
            Rationale(
                "large natural workload: content-aware hybrid bounds pruned most \
                 subtrees in the qualified E4 evidence",
            ),
        ));
    }

    Ok((
        ExecutionPlan::Hierarchical,
        Rationale(
            "moderate paging depth: hierarchical key-box traversal captured the \
             measured gains without partition overhead",
        ),
    ))
}

/// Convenience bridge from an [`AttentionCase`] to plan signals.
///
/// # Errors
///
/// Returns an error when the case fails validation or alpha is out of range.
pub fn signals_from_case(
    case: &AttentionCase,
    alpha: f64,
    page_size: usize,
) -> Result<PlanSignals, &'static str> {
    case.validate()?;
    let max_abs_logit = f64::from(case.logits.iter().fold(0.0_f32, |acc, &l| acc.max(l.abs())));
    #[allow(clippy::cast_precision_loss)]
    Ok(PlanSignals {
        key_count: case.logits.len(),
        head_dim: case.head_dim,
        page_size,
        max_abs_logit,
        alpha,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signals(key_count: usize, page_size: usize) -> PlanSignals {
        PlanSignals {
            key_count,
            head_dim: 64,
            page_size,
            max_abs_logit: 12.0,
            alpha: 2.0,
        }
    }

    #[test]
    fn every_plan_branch_is_reachable_and_deterministic() {
        assert_eq!(
            select_plan(&signals(64, 32)).unwrap(),
            (
                ExecutionPlan::Dense,
                Rationale(
                    "key count below the measured crossover where pruning bookkeeping \
                     costs more than it saves"
                )
            )
        );
        assert_eq!(
            select_plan(&signals(1024, 0)).unwrap().0,
            ExecutionPlan::Dense
        );
        assert_eq!(
            select_plan(&signals(1024, 512)).unwrap().0,
            ExecutionPlan::Hierarchical
        );
        assert_eq!(
            select_plan(&signals(4096, 128)).unwrap().0,
            ExecutionPlan::ContentAware
        );
        // Determinism: identical signals select identical plans.
        assert_eq!(
            select_plan(&signals(4096, 128)),
            select_plan(&signals(4096, 128))
        );
    }

    #[test]
    fn extreme_magnitudes_force_dense_with_certified_finalization() {
        let mut s = signals(4096, 128);
        s.max_abs_logit = 1.0e200;
        let (plan, _) = select_plan(&s).unwrap();
        assert_eq!(plan, ExecutionPlan::Dense);

        // Normal magnitudes stay eligible for pruning plans.
        let mut s = signals(4096, 128);
        s.max_abs_logit = 12.0;
        assert_ne!(select_plan(&s).unwrap().0, ExecutionPlan::Dense);
    }

    #[test]
    fn invalid_signals_fail_closed() {
        let mut s = signals(10, 4);
        s.alpha = 2.5;
        assert!(select_plan(&s).is_err());

        let mut s = signals(0, 4);
        s.alpha = 2.0;
        assert!(select_plan(&s).is_err());

        let mut s = signals(100, 4);
        s.max_abs_logit = f64::INFINITY;
        assert!(select_plan(&s).is_err());
    }

    /// Exact power of two. `2.0_f64.powi` is not exact under Miri, which
    /// returned a value two ulps above 2^51 and broke the boundary checks.
    fn pow2(exponent: i32) -> f64 {
        // 2^exponent for 0 <= exponent < 1023: biased exponent field, zero mantissa.
        let biased = u64::try_from(1023 + exponent).expect("exponent in range");
        f64::from_bits(biased << 52)
    }

    fn next_down_positive(value: f64) -> f64 {
        f64::from_bits(value.to_bits() - 1)
    }

    fn plan_of(s: &PlanSignals) -> ExecutionPlan {
        select_plan(s).unwrap().0
    }

    #[test]
    fn key_count_crossover_is_exactly_256() {
        assert_eq!(plan_of(&signals(255, 1)), ExecutionPlan::Dense);
        assert_ne!(plan_of(&signals(256, 1)), ExecutionPlan::Dense);
        assert_eq!(plan_of(&signals(1, 1)), ExecutionPlan::Dense);
    }

    #[test]
    fn page_ratio_threshold_is_exactly_eight_with_floor_division() {
        // 256 / 32 = 8 pages -> ContentAware; 256 / 33 floors to 7 -> Hierarchical.
        assert_eq!(plan_of(&signals(256, 32)), ExecutionPlan::ContentAware);
        assert_eq!(plan_of(&signals(256, 33)), ExecutionPlan::Hierarchical);
        // A page larger than the key set floors to 0 pages and stays valid.
        assert_eq!(plan_of(&signals(256, 10_000)), ExecutionPlan::Hierarchical);
        assert_eq!(
            plan_of(&signals(256, usize::MAX)),
            ExecutionPlan::Hierarchical
        );
        // page_size == 0 never reaches the division.
        assert_eq!(plan_of(&signals(usize::MAX, 0)), ExecutionPlan::Dense);
    }

    #[test]
    fn extreme_magnitude_boundary_is_the_half_ulp_binade() {
        // alpha = 2: scaled maximum equals the logit. ulp(2^51) = 0.5 is the
        // first binade at or above the collapse threshold; ulp(2^51 - ulp) = 0.25.
        let boundary = pow2(51);
        let mut s = signals(4096, 128);

        s.max_abs_logit = boundary;
        assert_eq!(plan_of(&s), ExecutionPlan::Dense);
        s.max_abs_logit = next_down_positive(boundary);
        assert_eq!(plan_of(&s), ExecutionPlan::ContentAware);

        // The check is symmetric in the sign of the logit.
        s.max_abs_logit = -boundary;
        assert_eq!(plan_of(&s), ExecutionPlan::Dense);
        s.max_abs_logit = -next_down_positive(boundary);
        assert_eq!(plan_of(&s), ExecutionPlan::ContentAware);

        // alpha - 1 scales the logit before the ulp test: at alpha = 1.5 the
        // boundary moves to 2^52.
        s.alpha = 1.5;
        s.max_abs_logit = pow2(52);
        assert_eq!(plan_of(&s), ExecutionPlan::Dense);
        s.max_abs_logit = next_down_positive(pow2(52));
        assert_eq!(plan_of(&s), ExecutionPlan::ContentAware);
    }

    #[test]
    fn extreme_magnitude_handles_zero_and_largest_finite_values() {
        let mut s = signals(4096, 128);
        s.max_abs_logit = 0.0;
        assert_eq!(plan_of(&s), ExecutionPlan::ContentAware);
        s.max_abs_logit = -0.0;
        assert_eq!(plan_of(&s), ExecutionPlan::ContentAware);
        // f64::MAX: the incremented bit pattern is infinity, and the
        // difference is still above the threshold, so Dense is selected.
        s.max_abs_logit = f64::MAX;
        assert_eq!(plan_of(&s), ExecutionPlan::Dense);
        // Same at the smallest alpha above 1, where the scaled product is
        // far below f64::MAX but still above the collapse threshold.
        s.alpha = 1.0 + f64::EPSILON;
        assert_eq!(plan_of(&s), ExecutionPlan::Dense);
    }

    #[test]
    fn extreme_magnitude_takes_precedence_over_the_size_rules() {
        let mut s = signals(1, 0);
        s.max_abs_logit = 1.0e200;
        let (plan, rationale) = select_plan(&s).unwrap();
        assert_eq!(plan, ExecutionPlan::Dense);
        assert!(rationale.0.contains("degenerate magnitude"));
        // Below the crossover the size rule, not the magnitude rule, answers.
        s.max_abs_logit = 12.0;
        let (_, rationale) = select_plan(&s).unwrap();
        assert!(rationale.0.contains("below the measured crossover"));
        // No page geometry has its own rationale.
        let (_, rationale) = select_plan(&signals(1024, 0)).unwrap();
        assert!(rationale.0.contains("no page geometry"));
    }

    #[test]
    fn validation_rejects_every_malformed_signal() {
        let ok = signals(1024, 64);
        assert!(select_plan(&ok).is_ok());

        let mut s = ok;
        s.head_dim = 0;
        assert!(select_plan(&s).is_err());

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut s = ok;
            s.max_abs_logit = bad;
            assert!(select_plan(&s).is_err(), "max_abs_logit {bad}");
        }
        for bad in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.0,
            0.0,
            -1.5,
            next_down_positive(1.0),
            2.0 + f64::EPSILON * 2.0,
        ] {
            let mut s = ok;
            s.alpha = bad;
            assert!(select_plan(&s).is_err(), "alpha {bad}");
        }
        for good in [1.0 + f64::EPSILON, 1.5, 2.0] {
            let mut s = ok;
            s.alpha = good;
            assert!(select_plan(&s).is_ok(), "alpha {good}");
        }
    }

    #[test]
    fn deterministic_sweep_obeys_the_rule_table_for_every_signal() {
        // Fixed xorshift stream: no external dependencies, reproducible.
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..4096 {
            let key_count = usize::try_from(next() % 8192).unwrap() + 1;
            let page_size = usize::try_from(next() % 600).unwrap();
            let exponent = i32::try_from(next() % 120).unwrap() - 20;
            let max_abs_logit = 1.5_f64.powi(exponent) * if next() % 2 == 0 { 1.0 } else { -1.0 };
            #[allow(clippy::cast_precision_loss)]
            let alpha = 1.0 + (1 + next() % 1000) as f64 / 1000.0;
            let s = PlanSignals {
                key_count,
                head_dim: 64,
                page_size,
                max_abs_logit,
                alpha,
            };
            let first = select_plan(&s).unwrap();
            assert_eq!(first, select_plan(&s).unwrap());

            let extreme = {
                let scaled = (alpha - 1.0) * max_abs_logit.abs();
                scaled.is_finite()
                    && scaled > 0.0
                    && f64::from_bits(scaled.to_bits() + 1) - scaled >= 0.5
            };
            let expected = if extreme || key_count < 256 || page_size == 0 {
                ExecutionPlan::Dense
            } else if key_count / page_size >= 8 {
                ExecutionPlan::ContentAware
            } else {
                ExecutionPlan::Hierarchical
            };
            assert_eq!(first.0, expected, "{s:?}");
            // The current rule table never emits paged branch-and-bound.
            assert_ne!(first.0, ExecutionPlan::PagedBranchAndBound);
        }
    }

    #[test]
    fn signals_from_case_extracts_shape_and_largest_absolute_logit() {
        let case = AttentionCase {
            logits: vec![1.0, -7.5, 3.0, 0.0],
            values: vec![0.0; 8],
            head_dim: 2,
        };
        let s = signals_from_case(&case, 1.5, 16).unwrap();
        assert_eq!(s.key_count, 4);
        assert_eq!(s.head_dim, 2);
        assert_eq!(s.page_size, 16);
        assert!((s.max_abs_logit - 7.5).abs() < f64::EPSILON);
        assert!((s.alpha - 1.5).abs() < f64::EPSILON);
    }

    #[test]
    fn signals_from_case_rejects_invalid_cases_before_selection() {
        let valid = AttentionCase {
            logits: vec![1.0, 2.0],
            values: vec![0.0; 4],
            head_dim: 2,
        };
        assert!(signals_from_case(&valid, 2.0, 0).is_ok());

        let mut empty = valid.clone();
        empty.logits.clear();
        empty.values.clear();
        assert!(signals_from_case(&empty, 2.0, 0).is_err());

        let mut zero_dim = valid.clone();
        zero_dim.head_dim = 0;
        assert!(signals_from_case(&zero_dim, 2.0, 0).is_err());

        let mut wrong_values = valid.clone();
        wrong_values.values.pop();
        assert!(signals_from_case(&wrong_values, 2.0, 0).is_err());

        let mut non_finite = valid.clone();
        non_finite.logits[0] = f32::NAN;
        assert!(signals_from_case(&non_finite, 2.0, 0).is_err());

        // An out-of-range alpha passes the bridge but fails selection.
        let s = signals_from_case(&valid, 3.0, 0).unwrap();
        assert!(select_plan(&s).is_err());
    }
}
