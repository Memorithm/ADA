use super::{
    ReplayCaseSpec, ReplayError, ReplayReferenceInput, decode_graduation_fixtures,
    verify_ada_reference_replay,
};
use ada_a10_evidence_schema::{
    EvidenceWorkloadFingerprint, SemanticEvidenceRecord, SemanticEvidenceSpec,
};
use ada_cegis::{CegisConfig, CegisEngine};
use ada_core::{
    DiagnosticEvidenceKind, ImplementationCandidateId, QualificationVerdict, SemanticId,
};
use ada_cost_model::{CostAssumptions, OperationProfile};
use ada_graduation::{FlatGraduationBundle, GraduationObjectives};
use ada_implementation::{
    AlgorithmPlan, Buffering, ExpStrategy, ImplementationPlan, MemoryLevel, MemoryPlan,
    ReductionTopology, SchedulePlan, TileShape, WorkPartition,
};
use ada_objective::{MeasuredCost, ObjectiveDirection, QualityMetric};
use ada_qualification::{
    BoundedOracleQualification, EvidenceBoundQualification, NoAdversarialGenerator,
    SemanticWorkloadCase, SemanticWorkloadOracle,
};
use ada_search::{
    MAX_PROGRAM_COST, SearchBudget, SearchEngine, SemanticSearchConfig, SemanticSearchSpace,
};
use ada_semantic::{
    InputTransform, MaskRule, ReferenceInput, ReferenceInputSpec, SelectionRule, SemanticProgram,
    WeightRule,
};
use ada_workload::{
    AttentionGeometry, AttentionTopology, GeometrySpec, HeadGrouping, MaskKind, MaskSpec,
    PrecisionPolicy, ScalarPrecision, SequenceLengths, WorkloadContract, WorkloadOptions,
};

fn workload() -> WorkloadContract {
    let geometry = AttentionGeometry::new(GeometrySpec {
        sequence_lengths: SequenceLengths::uniform(1, 1, 2).unwrap(),
        query_heads: 1,
        kv_heads: 1,
        qk_dimension: Some(1),
        value_dimension: 1,
        topology: AttentionTopology::CrossAttention,
        head_grouping: HeadGrouping::MultiHead,
    })
    .unwrap();
    WorkloadContract::new(
        geometry,
        WorkloadOptions {
            mask: MaskSpec::new(MaskKind::None).unwrap(),
            precision: PrecisionPolicy::new(
                ScalarPrecision::F64,
                ScalarPrecision::F64,
                ScalarPrecision::F64,
                ScalarPrecision::F64,
            ),
            ..WorkloadOptions::default()
        },
    )
    .unwrap()
}

fn replay_input(query: f64) -> ReplayReferenceInput {
    ReplayReferenceInput::new(ReferenceInputSpec {
        query_count: 1,
        key_count: 2,
        q_dimension: 1,
        value_dimension: 1,
        queries: vec![query],
        keys: vec![1.0, -1.0],
        values: vec![2.0, 4.0],
        external_mask: None,
    })
    .unwrap()
}

fn search() -> SearchEngine<SemanticSearchSpace> {
    let space = SemanticSearchSpace::new(SemanticSearchConfig {
        seed: 29,
        input_transforms: vec![InputTransform::Identity],
        affinity_scales: vec![1.0],
        masks: vec![MaskRule::Unmasked],
        selections: vec![SelectionRule::All],
        weights: vec![WeightRule::Softmax],
    })
    .unwrap();
    SearchEngine::new(space, SearchBudget::new(4, 4, MAX_PROGRAM_COST).unwrap()).unwrap()
}

fn replayable_cegis() -> ada_cegis::CegisResult<SemanticProgram, SemanticWorkloadCase> {
    let fixture = ReplayCaseSpec {
        workload: workload(),
        input: replay_input(0.0),
        expected_output: vec![3.0],
        max_abs_tolerance: 0.0,
    }
    .into_fixture("equal-score-control")
    .unwrap();
    CegisEngine::new(
        search(),
        SemanticWorkloadOracle,
        NoAdversarialGenerator,
        CegisConfig::default(),
        vec![fixture],
    )
    .unwrap()
    .run_to_end()
    .unwrap()
}

fn opaque_cegis() -> ada_cegis::CegisResult<SemanticProgram, SemanticWorkloadCase> {
    let input = ReferenceInput::new(ReferenceInputSpec {
        query_count: 1,
        key_count: 2,
        q_dimension: 1,
        value_dimension: 1,
        queries: vec![0.0],
        keys: vec![1.0, -1.0],
        values: vec![2.0, 4.0],
        external_mask: None,
    })
    .unwrap();
    let fixture = SemanticWorkloadCase::new(workload(), input, "opaque", vec![3.0], 0.0)
        .unwrap()
        .into_fixture("legacy-opaque")
        .unwrap();
    CegisEngine::new(
        search(),
        SemanticWorkloadOracle,
        NoAdversarialGenerator,
        CegisConfig::default(),
        vec![fixture],
    )
    .unwrap()
    .run_to_end()
    .unwrap()
}

fn evidence(
    semantic: SemanticId,
    workload_fingerprint: EvidenceWorkloadFingerprint,
) -> SemanticEvidenceRecord {
    SemanticEvidenceRecord::new(SemanticEvidenceSpec {
        semantic,
        workload: workload_fingerprint,
        kind: DiagnosticEvidenceKind::TaskBehavior,
        producer_repository: "Memorithm/ADA".into(),
        producer_revision: "a".repeat(40),
        artifact_identity: "replay-test-v1".into(),
        intervention_identity: None,
        observation_horizon: None,
        metric_identity: "exact-replay-v1".into(),
        sha256_evidence: "b".repeat(64),
        metrics: vec![("fixture_pass".into(), 1.0)],
    })
    .unwrap()
}

fn qualified(
    result: &ada_cegis::CegisResult<SemanticProgram, SemanticWorkloadCase>,
) -> EvidenceBoundQualification {
    let survivor = &result.survivors()[0];
    let oracle =
        BoundedOracleQualification::from_cegis_result(result, survivor.fingerprint(), &workload())
            .unwrap();
    let record = evidence(
        survivor.candidate().descriptor().id().clone(),
        oracle.workload_fingerprint(),
    );
    oracle.attach_evidence(vec![record]).unwrap()
}

fn implementation(semantic: SemanticId) -> ImplementationPlan {
    ImplementationPlan::new(
        ImplementationCandidateId::new(semantic, "reference-blocked", 1).unwrap(),
        AlgorithmPlan::DenseBlocked,
        SchedulePlan {
            tile: TileShape {
                queries: 1,
                keys: 2,
                values: 1,
            },
            partition: WorkPartition::Serial,
            reduction: ReductionTopology::Serial,
            exp_strategy: ExpStrategy::Standard,
            pipeline_stages: 1,
            vector_width: 1,
            buffering: Buffering::Single,
        },
        MemoryPlan {
            query: MemoryLevel::Global,
            key: MemoryLevel::Global,
            value: MemoryLevel::Global,
            output: MemoryLevel::Global,
            accumulator: MemoryLevel::Register,
            workspace_bytes: 0,
            alignment_bytes: 8,
            kv_page_rows: None,
        },
    )
    .unwrap()
}

fn graduation(
    result: &ada_cegis::CegisResult<SemanticProgram, SemanticWorkloadCase>,
) -> FlatGraduationBundle {
    let qualification = qualified(result);
    let semantic = qualification
        .oracle()
        .candidate()
        .candidate()
        .descriptor()
        .id()
        .clone();
    FlatGraduationBundle::new(
        &qualification,
        result,
        implementation(semantic),
        OperationProfile::scaled_dot_softmax(1).unwrap(),
        CostAssumptions::default(),
        GraduationObjectives {
            measured: MeasuredCost::default(),
            quality: vec![
                QualityMetric::new("fixture_pass", Some(1.0), ObjectiveDirection::Maximize)
                    .unwrap(),
            ],
        },
        QualificationVerdict::ContinueResearch,
    )
    .unwrap()
}

#[test]
fn exact_reference_input_round_trips_bits_and_mask() {
    let original = ReplayReferenceInput::new(ReferenceInputSpec {
        query_count: 2,
        key_count: 2,
        q_dimension: 2,
        value_dimension: 1,
        queries: vec![-0.0, f64::from_bits(1), 1.5, -2.0],
        keys: vec![3.0, -4.0, 5.0, 6.0],
        values: vec![7.0, -8.0],
        external_mask: Some(vec![true, false, false, true]),
    })
    .unwrap();
    let text = original.to_canonical_text();
    let decoded = ReplayReferenceInput::from_canonical_text(&text).unwrap();
    assert_eq!(decoded.to_canonical_text(), text);
    assert_eq!(decoded.queries()[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(decoded.queries()[1].to_bits(), 1);
    assert_eq!(
        decoded.external_mask(),
        Some([true, false, false, true].as_slice())
    );
}

#[test]
fn replayable_fixture_fingerprint_binds_exact_query_bits() {
    let first = ReplayCaseSpec {
        workload: workload(),
        input: replay_input(0.0),
        expected_output: vec![3.0],
        max_abs_tolerance: 0.0,
    }
    .into_fixture("same-id")
    .unwrap();
    let second = ReplayCaseSpec {
        workload: workload(),
        input: replay_input(f64::from_bits(1)),
        expected_output: vec![3.0],
        max_abs_tolerance: 0.0,
    }
    .into_fixture("same-id")
    .unwrap();
    assert_ne!(first.fingerprint(), second.fingerprint());
    assert_ne!(first.canonical_text(), second.canonical_text());
}

#[test]
fn graduated_replayable_fixture_reconstructs_and_replays_exactly() {
    let result = replayable_cegis();
    let bundle = graduation(&result);
    let cases = decode_graduation_fixtures(&bundle).unwrap();
    assert_eq!(cases.len(), 1);
    assert_eq!(cases[0].id(), "equal-score-control");
    assert_eq!(cases[0].input().queries()[0].to_bits(), 0.0_f64.to_bits());
    assert_eq!(cases[0].expected_output(), &[3.0]);
    let report = verify_ada_reference_replay(&bundle).unwrap();
    assert_eq!(report.fixture_count(), 1);
    assert_eq!(report.worst_max_abs_error().to_bits(), 0.0_f64.to_bits());
}

#[test]
fn legacy_opaque_fixture_is_valid_qualification_but_not_replayable() {
    let result = opaque_cegis();
    let bundle = graduation(&result);
    assert_eq!(
        decode_graduation_fixtures(&bundle).unwrap_err(),
        ReplayError::NonReplayableFixture
    );
}

#[test]
fn decoder_rejects_nonfinite_bit_pattern_and_noncanonical_trailing_field() {
    let text = replay_input(0.0).to_canonical_text();
    let nonfinite = text.replacen("0000000000000000", "7ff0000000000000", 1);
    assert!(ReplayReferenceInput::from_canonical_text(&nonfinite).is_err());

    let mut trailing = text;
    trailing.push_str("extra=1\n");
    assert!(ReplayReferenceInput::from_canonical_text(&trailing).is_err());
}

/// Re-encode a graduation bundle after editing its first retained qualification
/// case and recomputing that fixture's retained fingerprint, as a forger who
/// controls the artifact bytes (but not the evaluator) would.
fn forge_first_case(
    bundle: &FlatGraduationBundle,
    edit: impl Fn(&[String]) -> Vec<String>,
) -> String {
    let fixture = &bundle.oracle_fixtures()[0];
    let case_lines: Vec<String> = fixture
        .canonical_text()
        .lines()
        .map(str::to_owned)
        .collect();
    let mut forged_case = edit(&case_lines).join("\n");
    forged_case.push('\n');
    let rebuilt =
        ada_cegis::Fixture::new(fixture.id().to_owned(), forged_case.clone(), ()).unwrap();
    let fingerprint = rebuilt.fingerprint();
    let new_fingerprint = format!(
        "{:016x}-{:016x}-{:016x}",
        fingerprint.primary(),
        fingerprint.secondary(),
        fingerprint.length()
    );
    let mut out = String::new();
    for line in bundle.to_canonical_text().lines() {
        if line.starts_with("oracle_fixture_0_fingerprint=") {
            out.push_str("oracle_fixture_0_fingerprint=");
            out.push_str(&new_fingerprint);
            out.push('\n');
        } else if line.starts_with("oracle_fixture_0_text=") {
            out.push_str("oracle_fixture_0_text=");
            out.push_str(&hex_text(&forged_case));
            out.push('\n');
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn hex_text(value: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::new();
    for byte in value.bytes() {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    out
}

fn replace_case_field(lines: &[String], key: &str, value: &str) -> Vec<String> {
    let prefix = format!("{key}=");
    assert!(lines.iter().any(|line| line.starts_with(&prefix)));
    lines
        .iter()
        .map(|line| {
            if line.starts_with(&prefix) {
                format!("{prefix}{value}")
            } else {
                line.clone()
            }
        })
        .collect()
}

fn bits(value: f64) -> String {
    format!("{:016x}", value.to_bits())
}

fn forged_bundle(
    bundle: &FlatGraduationBundle,
    edit: impl Fn(&[String]) -> Vec<String>,
) -> FlatGraduationBundle {
    FlatGraduationBundle::from_canonical_text(&forge_first_case(bundle, edit)).unwrap()
}

#[test]
fn forged_expected_output_with_valid_fingerprint_fails_replay_verification() {
    let result = replayable_cegis();
    let bundle = graduation(&result);
    let forged = forged_bundle(&bundle, |lines| {
        replace_case_field(lines, "expected_bits", &bits(4.0))
    });
    // Retained fingerprints are self-consistent, so only replay can notice.
    assert!(decode_graduation_fixtures(&forged).is_ok());
    let error = verify_ada_reference_replay(&forged).unwrap_err();
    assert_eq!(
        error,
        ReplayError::OracleReplayMismatch {
            fixture_id: "equal-score-control".into(),
            max_abs_error_bits: 1.0_f64.to_bits(),
            tolerance_bits: 0.0_f64.to_bits(),
        }
    );
    assert_eq!(
        error.to_string(),
        "fixture equal-score-control replay failed: max_abs_error_bits=3ff0000000000000;tolerance_bits=0000000000000000"
    );
}

#[test]
fn replay_tolerance_boundary_is_inclusive_and_exact() {
    let result = replayable_cegis();
    let bundle = graduation(&result);
    let edit = |tolerance: f64| {
        move |lines: &[String]| {
            let lines = replace_case_field(lines, "expected_bits", &bits(4.0));
            replace_case_field(&lines, "max_abs_tolerance_bits", &bits(tolerance))
        }
    };
    let at_boundary = forged_bundle(&bundle, edit(1.0));
    let report = verify_ada_reference_replay(&at_boundary).unwrap();
    assert_eq!(report.fixture_count(), 1);
    assert_eq!(report.worst_max_abs_error().to_bits(), 1.0_f64.to_bits());

    let just_below = f64::from_bits(1.0_f64.to_bits() - 1);
    let below = forged_bundle(&bundle, edit(just_below));
    assert!(matches!(
        verify_ada_reference_replay(&below),
        Err(ReplayError::OracleReplayMismatch { .. })
    ));
}

#[test]
fn forged_nonfinite_expected_output_or_bad_tolerance_never_verifies() {
    let result = replayable_cegis();
    let bundle = graduation(&result);
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let forged = forged_bundle(&bundle, |lines| {
            replace_case_field(lines, "expected_bits", &bits(value))
        });
        assert!(matches!(
            verify_ada_reference_replay(&forged),
            Err(ReplayError::Qualification(_))
        ));
    }
    for value in [f64::NAN, f64::INFINITY, -1.0, -0.5] {
        let forged = forged_bundle(&bundle, |lines| {
            replace_case_field(lines, "max_abs_tolerance_bits", &bits(value))
        });
        assert!(matches!(
            verify_ada_reference_replay(&forged),
            Err(ReplayError::MalformedCanonical(_))
        ));
    }
}

#[test]
fn forged_case_structure_is_rejected_by_replay_decoding() {
    let result = replayable_cegis();
    let bundle = graduation(&result);
    let original_case = bundle.oracle_fixtures()[0].canonical_text().to_owned();
    let base: Vec<String> = original_case.lines().map(str::to_owned).collect();
    let input_hex = original_case
        .lines()
        .find_map(|line| line.strip_prefix("input="))
        .unwrap()
        .to_owned();

    let cases: Vec<(&str, Vec<String>)> = vec![
        (
            "shape disagrees with exact input",
            replace_case_field(&base, "shape", "1:2:1:2"),
        ),
        (
            "shape has extra component",
            replace_case_field(&base, "shape", "1:2:1:1:1"),
        ),
        (
            "shape missing component",
            replace_case_field(&base, "shape", "1:2:1"),
        ),
        (
            "expected vector too short",
            replace_case_field(&base, "expected_bits", ""),
        ),
        (
            "expected vector too long",
            replace_case_field(
                &base,
                "expected_bits",
                &format!("{},{}", bits(3.0), bits(3.0)),
            ),
        ),
        (
            "expected bits not 16 digits",
            replace_case_field(&base, "expected_bits", "4008"),
        ),
        (
            "expected bits uppercase",
            replace_case_field(&base, "expected_bits", "400800000000000A"),
        ),
        (
            "input hex is not lowercase",
            replace_case_field(&base, "input", &input_hex.to_uppercase()),
        ),
        (
            "input hex has odd length",
            replace_case_field(&base, "input", &input_hex[1..]),
        ),
        (
            "input is not an ADA reference input",
            replace_case_field(&base, "input", &hex_text("opaque")),
        ),
    ];
    let stride = if cfg!(miri) { 4 } else { 1 };
    for (label, lines) in cases.into_iter().step_by(stride) {
        let text = forge_first_case(&bundle, |_| lines.clone());
        match FlatGraduationBundle::from_canonical_text(&text) {
            // The graduation decoder may already refuse it; otherwise replay must.
            Err(_) => {}
            Ok(forged) => assert!(
                decode_graduation_fixtures(&forged).is_err()
                    && verify_ada_reference_replay(&forged).is_err(),
                "forged case accepted: {label}"
            ),
        }
    }

    // Structural forgeries of the case envelope itself.
    let envelopes: Vec<(&str, Vec<String>)> = vec![
        ("unsupported header", {
            let mut lines = base.clone();
            lines[0] = "ADA-QUALIFICATION-CASE-V9".into();
            lines
        }),
        ("trailing field", {
            let mut lines = base.clone();
            lines.push("extra=1".into());
            lines
        }),
        ("missing tolerance", base[..base.len() - 1].to_vec()),
        ("swapped shape/input", {
            let mut lines = base.clone();
            lines.swap(2, 3);
            lines
        }),
    ];
    for (label, lines) in envelopes.into_iter().step_by(stride) {
        let text = forge_first_case(&bundle, |_| lines.clone());
        match FlatGraduationBundle::from_canonical_text(&text) {
            Err(_) => {}
            Ok(forged) => assert!(
                decode_graduation_fixtures(&forged).is_err(),
                "forged envelope accepted: {label}"
            ),
        }
    }
}

#[test]
fn replay_error_messages_name_the_failure() {
    let cases = [
        (
            ReplayError::ReferenceInput("r".into()),
            "reference-input error: r",
        ),
        (
            ReplayError::Qualification("q".into()),
            "qualification error: q",
        ),
        (ReplayError::Fixture("f".into()), "fixture error: f"),
        (
            ReplayError::MalformedCanonical("m".into()),
            "malformed replay artifact: m",
        ),
        (
            ReplayError::WorkloadMismatch,
            "replay fixture workload mismatch",
        ),
        (ReplayError::ShapeMismatch, "replay fixture shape mismatch"),
        (
            ReplayError::FixtureFingerprintMismatch,
            "replay fixture does not reproduce retained CEGIS identity",
        ),
        (
            ReplayError::NonReplayableFixture,
            "qualification input is opaque and not ADA-REFERENCE-INPUT-V1",
        ),
    ];
    for (error, message) in cases {
        assert_eq!(error.to_string(), message);
    }
}

/// Every single-edit mutation of a valid exact reference input is rejected.
#[test]
fn reference_input_decoder_rejects_every_single_edit_mutation() {
    let original = ReplayReferenceInput::new(ReferenceInputSpec {
        query_count: 2,
        key_count: 2,
        q_dimension: 2,
        value_dimension: 1,
        queries: vec![-0.0, f64::from_bits(1), 1.5, -2.0],
        keys: vec![3.0, -4.0, 5.0, 6.0],
        values: vec![7.0, -8.0],
        external_mask: Some(vec![true, false, false, true]),
    })
    .unwrap();
    let text = original.to_canonical_text();
    let lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let join = |lines: &[String]| {
        let mut joined = lines.join("\n");
        joined.push('\n');
        joined
    };
    let mut mutants: Vec<(String, String)> = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let (key, value) = line.split_once('=').unwrap_or((line.as_str(), ""));
        let edit = |replacement: Option<String>| {
            let mut edited = lines.clone();
            match replacement {
                Some(new_line) => edited[index] = new_line,
                None => {
                    edited.remove(index);
                }
            }
            join(&edited)
        };
        mutants.push((format!("delete {key}"), edit(None)));
        mutants.push((format!("empty {key}"), edit(Some(format!("{key}=")))));
        mutants.push((format!("append {key}"), edit(Some(format!("{line}0")))));
        mutants.push((format!("rename {key}"), edit(Some(format!("x{line}")))));
        mutants.push((format!("equals {key}"), edit(Some(format!("{line}=")))));
        if !value.is_empty() {
            mutants.push((
                format!("drop first {key}"),
                edit(Some(format!("{key}={}", &value[1..]))),
            ));
            mutants.push((
                format!("drop last {key}"),
                edit(Some(format!("{key}={}", &value[..value.len() - 1]))),
            ));
            for replacement in ["+", " ", "G", "-", "A"] {
                let mut edited = value.to_owned();
                edited.replace_range(0..1, replacement);
                mutants.push((
                    format!("first char {replacement:?} in {key}"),
                    edit(Some(format!("{key}={edited}"))),
                ));
            }
        }
        let mut duplicated = lines.clone();
        duplicated.insert(index, line.clone());
        mutants.push((format!("duplicate {key}"), join(&duplicated)));
    }
    mutants.push(("no final newline".into(), text.trim_end().to_owned()));
    mutants.push(("CRLF".into(), text.replace('\n', "\r\n")));
    mutants.push(("trailing field".into(), format!("{text}extra=1\n")));
    mutants.push(("blank line".into(), format!("{text}\n")));
    for cut in (0..text.len()).step_by(if cfg!(miri) { 11 } else { 1 }) {
        mutants.push((format!("truncate {cut}"), text[..cut].to_owned()));
    }
    let mut accepted = Vec::new();
    let stride = if cfg!(miri) { 5 } else { 1 };
    for (label, mutant) in mutants.into_iter().step_by(stride) {
        if mutant == text {
            continue;
        }
        if ReplayReferenceInput::from_canonical_text(&mutant).is_ok() {
            accepted.push(label);
        }
    }
    assert!(accepted.is_empty(), "accepted mutants: {accepted:?}");
}
