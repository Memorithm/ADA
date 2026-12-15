use crate::{
    EvidenceBinding, ExperimentError, ExperimentIndex, ExperimentRecord, ExperimentSpec,
    ProducerProvenance,
};
use ada_core::{
    DiagnosticEvidenceKind, DiagnosticEvidenceRef, ImplementationCandidateId, SemanticFamily,
    SemanticId,
};
use ada_implementation::{
    AlgorithmPlan, Buffering, ExpStrategy, ImplementationPlan, MemoryLevel, MemoryPlan,
    ReductionTopology, SchedulePlan, TileShape, WorkPartition,
};
use ada_objective::{
    AlgorithmicError, CorrectnessStatus, EstimatedCost, LogicalCost, MeasuredCost,
    NumericalObjectives, ObjectiveDirection, ObjectiveVector, QualityMetric,
};
use ada_semantic::{MaskRule, SelectionRule, SemanticProgram};
use ada_workload::{
    AttentionGeometry, AttentionTopology, GeometrySpec, HeadGrouping, PrecisionPolicy,
    ScalarPrecision, SequenceLengths, WorkloadContract, WorkloadOptions,
};

fn components() -> (SemanticProgram, WorkloadContract, ImplementationPlan) {
    let semantic_id =
        SemanticId::new(SemanticFamily::StandardSoftmax, "experiment-softmax", 1).unwrap();
    let semantic = SemanticProgram::standard_softmax(
        semantic_id.clone(),
        MaskRule::Unmasked,
        SelectionRule::All,
        1.0,
    )
    .unwrap();
    let geometry = AttentionGeometry::new(GeometrySpec {
        sequence_lengths: SequenceLengths::uniform(1, 2, 2).unwrap(),
        query_heads: 1,
        kv_heads: 1,
        qk_dimension: Some(4),
        value_dimension: 4,
        topology: AttentionTopology::SelfAttention,
        head_grouping: HeadGrouping::MultiHead,
    })
    .unwrap();
    let workload = WorkloadContract::new(
        geometry,
        WorkloadOptions {
            precision: PrecisionPolicy::new(
                ScalarPrecision::F64,
                ScalarPrecision::F64,
                ScalarPrecision::F64,
                ScalarPrecision::F64,
            ),
            ..WorkloadOptions::default()
        },
    )
    .unwrap();
    let implementation = ImplementationPlan::new(
        ImplementationCandidateId::new(semantic_id, "blocked", 1).unwrap(),
        AlgorithmPlan::DenseBlocked,
        SchedulePlan {
            tile: TileShape {
                queries: 2,
                keys: 2,
                values: 4,
            },
            partition: WorkPartition::QueryTiles,
            reduction: ReductionTopology::Tree,
            exp_strategy: ExpStrategy::Standard,
            pipeline_stages: 2,
            vector_width: 4,
            buffering: Buffering::Double,
        },
        MemoryPlan {
            query: MemoryLevel::Shared,
            key: MemoryLevel::Shared,
            value: MemoryLevel::Shared,
            output: MemoryLevel::Global,
            accumulator: MemoryLevel::Register,
            workspace_bytes: 0,
            alignment_bytes: 16,
            kv_page_rows: None,
        },
    )
    .unwrap();
    (semantic, workload, implementation)
}

fn provenance() -> ProducerProvenance {
    ProducerProvenance::new(
        "Memorithm/ADA",
        "0123456789abcdef0123456789abcdef01234567",
        "unit-fixture",
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    )
    .unwrap()
}

fn evidence(kind: DiagnosticEvidenceKind, artifact: &str) -> EvidenceBinding {
    let reference =
        DiagnosticEvidenceRef::new(kind, "Memorithm/ADA", artifact, "git:0123456789abcdef")
            .unwrap();
    EvidenceBinding::from_reference(&reference).unwrap()
}

#[test]
fn experiment_round_trip_binds_all_identity_layers() {
    let (semantic, workload, implementation) = components();
    let objective = ObjectiveVector::from_parts(
        CorrectnessStatus::Provisional,
        AlgorithmicError::empty(),
        NumericalObjectives {
            max_abs_error: Some(0.0),
            ..NumericalObjectives::default()
        },
        LogicalCost {
            flops: Some(128),
            ..LogicalCost::default()
        },
        EstimatedCost {
            bytes_moved: Some(1_024),
            ..EstimatedCost::default()
        },
        MeasuredCost::default(),
        Vec::new(),
    )
    .unwrap();
    let record = ExperimentRecord::new(ExperimentSpec {
        semantic,
        workload,
        implementation,
        objective,
        provenance: provenance(),
        evidence: vec![evidence(
            DiagnosticEvidenceKind::LogicalCost,
            "logical-cost",
        )],
    })
    .unwrap();
    let text = record.to_canonical_text();
    let decoded = ExperimentRecord::from_canonical_text(&text).unwrap();
    assert_eq!(decoded, record);
    assert_eq!(decoded.fingerprint(), record.fingerprint());
}

#[test]
fn measured_cost_fails_closed_without_hardware_evidence() {
    let (semantic, workload, implementation) = components();
    let objective = ObjectiveVector::new(CorrectnessStatus::Provisional)
        .with_measured(MeasuredCost {
            latency_ns: Some(42),
            energy_nj: None,
        })
        .unwrap();
    let result = ExperimentRecord::new(ExperimentSpec {
        semantic,
        workload,
        implementation,
        objective,
        provenance: provenance(),
        evidence: Vec::new(),
    });
    assert_eq!(result, Err(ExperimentError::MissingHardwareEvidence));
}

#[test]
fn observed_quality_requires_behavioral_provenance() {
    let (semantic, workload, implementation) = components();
    let quality = QualityMetric::new("accuracy", Some(0.9), ObjectiveDirection::Maximize).unwrap();
    let objective = ObjectiveVector::new(CorrectnessStatus::Provisional)
        .with_quality(vec![quality])
        .unwrap();
    let result = ExperimentRecord::new(ExperimentSpec {
        semantic,
        workload,
        implementation,
        objective,
        provenance: provenance(),
        evidence: vec![evidence(DiagnosticEvidenceKind::LogicalCost, "logical")],
    });
    assert_eq!(result, Err(ExperimentError::MissingQualityEvidence));
}

#[test]
fn index_is_deterministic_queryable_and_round_trips() {
    let (semantic, workload, implementation) = components();
    let semantic_id = semantic.descriptor().id().clone();
    let workload_fingerprint = workload.fingerprint();
    let implementation_id = implementation.id().clone();
    let objective = ObjectiveVector::new(CorrectnessStatus::Provisional)
        .with_measured(MeasuredCost {
            latency_ns: Some(42),
            energy_nj: Some(7),
        })
        .unwrap();
    let record = ExperimentRecord::new(ExperimentSpec {
        semantic,
        workload,
        implementation,
        objective,
        provenance: provenance(),
        evidence: vec![evidence(DiagnosticEvidenceKind::HardwareCost, "hardware")],
    })
    .unwrap();
    let mut index = ExperimentIndex::new();
    let fingerprint = index.insert(record).unwrap();
    assert_eq!(index.records_for_semantic(&semantic_id).len(), 1);
    assert_eq!(index.records_for_workload(workload_fingerprint).len(), 1);
    assert_eq!(
        index.records_for_implementation(&implementation_id).len(),
        1
    );
    assert_eq!(index.records_with_measured_cost().len(), 1);
    assert!(index.get(fingerprint).is_some());
    let text = index.to_canonical_text();
    let decoded = ExperimentIndex::from_canonical_text(&text).unwrap();
    assert_eq!(decoded.to_canonical_text(), text);
}

const ALL_KINDS: [DiagnosticEvidenceKind; 9] = [
    DiagnosticEvidenceKind::TaskBehavior,
    DiagnosticEvidenceKind::StaticOperator,
    DiagnosticEvidenceKind::ItdStructural,
    DiagnosticEvidenceKind::TdiRecovery,
    DiagnosticEvidenceKind::Adversarial,
    DiagnosticEvidenceKind::LogicalCost,
    DiagnosticEvidenceKind::HardwareCost,
    DiagnosticEvidenceKind::Generalization,
    DiagnosticEvidenceKind::PriorArt,
];

fn record_with(objective: ObjectiveVector, evidence: Vec<EvidenceBinding>) -> ExperimentRecord {
    let (semantic, workload, implementation) = components();
    ExperimentRecord::new(ExperimentSpec {
        semantic,
        workload,
        implementation,
        objective,
        provenance: provenance(),
        evidence,
    })
    .unwrap()
}

/// Miri runs a strided subset of the (many) mutants; native runs use all of them.
const MUTANT_STRIDE: usize = if cfg!(miri) { 1009 } else { 1 };

fn rich_record() -> ExperimentRecord {
    let objective = ObjectiveVector::new(CorrectnessStatus::Provisional)
        .with_measured(MeasuredCost {
            latency_ns: Some(42),
            energy_nj: Some(7),
        })
        .unwrap();
    record_with(
        objective,
        ALL_KINDS
            .iter()
            .map(|&kind| evidence(kind, "kind-artifact"))
            .collect(),
    )
}

/// All single-edit mutations of a canonical text, as (label, mutant) pairs.
fn single_edit_mutants(text: &str) -> Vec<(String, String)> {
    let lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let join = |lines: &[String]| {
        let mut joined = lines.join("\n");
        joined.push('\n');
        joined
    };
    let mut mutants = Vec::new();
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
        mutants.push((format!("delete {index} {key}"), edit(None)));
        mutants.push((
            format!("empty {index} {key}"),
            edit(Some(format!("{key}="))),
        ));
        mutants.push((
            format!("append {index} {key}"),
            edit(Some(format!("{line}0"))),
        ));
        mutants.push((
            format!("rename {index} {key}"),
            edit(Some(format!("x{line}"))),
        ));
        mutants.push((
            format!("equals {index} {key}"),
            edit(Some(format!("{line}="))),
        ));
        if !value.is_empty() {
            mutants.push((
                format!("drop first {index} {key}"),
                edit(Some(format!("{key}={}", &value[1..]))),
            ));
            mutants.push((
                format!("drop last {index} {key}"),
                edit(Some(format!("{key}={}", &value[..value.len() - 1]))),
            ));
            for replacement in ["+", " ", "G", "-", "A"] {
                let mut edited = value.to_owned();
                edited.replace_range(0..1, replacement);
                mutants.push((
                    format!("first char {replacement:?} {index} {key}"),
                    edit(Some(format!("{key}={edited}"))),
                ));
            }
        }
        let mut duplicated = lines.clone();
        duplicated.insert(index, line.clone());
        mutants.push((format!("duplicate {index} {key}"), join(&duplicated)));
        if index + 1 < lines.len() {
            let mut swapped = lines.clone();
            swapped.swap(index, index + 1);
            mutants.push((format!("swap {index} {key}"), join(&swapped)));
        }
    }
    mutants.push(("no final newline".into(), text.trim_end().to_owned()));
    mutants.push(("CRLF".into(), text.replace('\n', "\r\n")));
    mutants.push(("trailing field".into(), format!("{text}extra=1\n")));
    mutants.push(("blank trailing line".into(), format!("{text}\n")));
    mutants.push(("empty".into(), String::new()));
    mutants
}

#[test]
fn every_evidence_kind_round_trips_with_its_diagnostic_kind() {
    let record = rich_record();
    assert_eq!(record.evidence().len(), ALL_KINDS.len());
    let mut seen: Vec<DiagnosticEvidenceKind> = record
        .evidence()
        .iter()
        .map(EvidenceBinding::kind)
        .collect();
    seen.sort_by_key(|kind| ALL_KINDS.iter().position(|other| other == kind));
    assert_eq!(seen, ALL_KINDS);
    let text = record.to_canonical_text();
    let decoded = ExperimentRecord::from_canonical_text(&text).unwrap();
    assert_eq!(decoded, record);
    assert_eq!(decoded.to_canonical_text(), text);
    assert_eq!(decoded.fingerprint(), record.fingerprint());
    for binding in decoded.evidence() {
        assert_eq!(binding.artifact(), "kind-artifact");
        assert_eq!(binding.repository(), "Memorithm/ADA");
        assert_eq!(binding.revision_binding(), "git:0123456789abcdef");
    }
}

#[test]
fn experiment_decoder_rejects_every_single_edit_mutation() {
    let record = rich_record();
    let text = record.to_canonical_text();
    let mut accepted = Vec::new();
    for (label, mutant) in single_edit_mutants(&text)
        .into_iter()
        .step_by(MUTANT_STRIDE)
    {
        if mutant == text {
            continue;
        }
        if ExperimentRecord::from_canonical_text(&mutant).is_ok() {
            accepted.push(label);
        }
    }
    assert!(accepted.is_empty(), "accepted mutants: {accepted:?}");
    // Every proper prefix is rejected too.
    for cut in (0..text.len()).step_by(if cfg!(miri) { 4999 } else { 7 }) {
        assert!(
            ExperimentRecord::from_canonical_text(&text[..cut]).is_err(),
            "prefix {cut} accepted"
        );
    }
}

#[test]
fn tampered_evidence_cannot_satisfy_measured_or_quality_requirements() {
    let objective = ObjectiveVector::new(CorrectnessStatus::Provisional)
        .with_measured(MeasuredCost {
            latency_ns: Some(1),
            energy_nj: None,
        })
        .unwrap();
    let record = record_with(
        objective,
        vec![evidence(DiagnosticEvidenceKind::HardwareCost, "hw")],
    );
    let text = record.to_canonical_text();
    assert!(text.contains("hardware-cost"));
    // Relabelling the only hardware binding must fail closed.
    let relabelled = text.replacen("hardware-cost", "logical-cost", 1);
    assert_ne!(relabelled, text);
    assert!(ExperimentRecord::from_canonical_text(&relabelled).is_err());
    let unknown = text.replacen("hardware-cost", "hardware-costs", 1);
    assert_eq!(
        ExperimentRecord::from_canonical_text(&unknown).unwrap_err(),
        ExperimentError::MalformedCanonical("unknown evidence kind".into())
    );
}

#[test]
fn duplicate_evidence_bindings_are_rejected() {
    let (semantic, workload, implementation) = components();
    let binding = evidence(DiagnosticEvidenceKind::LogicalCost, "dup");
    let result = ExperimentRecord::new(ExperimentSpec {
        semantic,
        workload,
        implementation,
        objective: ObjectiveVector::new(CorrectnessStatus::Provisional),
        provenance: provenance(),
        evidence: vec![binding.clone(), binding],
    });
    assert_eq!(result, Err(ExperimentError::DuplicateEvidenceBinding));
}

// Builds 1025 bindings: a pure size test, too slow for Miri's interpreter.
#[test]
#[cfg_attr(miri, ignore)]
fn excessive_evidence_bindings_are_rejected() {
    let (semantic, workload, implementation) = components();
    let many: Vec<EvidenceBinding> = (0..=crate::model::MAX_EVIDENCE_BINDINGS)
        .map(|index| {
            evidence(
                DiagnosticEvidenceKind::PriorArt,
                &format!("artifact-{index}"),
            )
        })
        .collect();
    let result = ExperimentRecord::new(ExperimentSpec {
        semantic,
        workload,
        implementation,
        objective: ObjectiveVector::new(CorrectnessStatus::Provisional),
        provenance: provenance(),
        evidence: many,
    });
    assert_eq!(result, Err(ExperimentError::TooManyEvidenceBindings));
}

#[test]
fn implementation_for_another_semantic_is_rejected() {
    let (_, workload, implementation) = components();
    let other_id = SemanticId::new(SemanticFamily::StandardSoftmax, "another-softmax", 1).unwrap();
    let other =
        SemanticProgram::standard_softmax(other_id, MaskRule::Unmasked, SelectionRule::All, 1.0)
            .unwrap();
    let result = ExperimentRecord::new(ExperimentSpec {
        semantic: other,
        workload,
        implementation,
        objective: ObjectiveVector::new(CorrectnessStatus::Provisional),
        provenance: provenance(),
        evidence: Vec::new(),
    });
    assert_eq!(result, Err(ExperimentError::SemanticImplementationMismatch));
}

#[test]
fn provenance_rejects_malformed_identity_fields() {
    let revision = "0123456789abcdef0123456789abcdef01234567";
    let digest = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    assert!(ProducerProvenance::new("Memorithm/ADA", revision, "id", digest).is_ok());
    for repository in [
        "",
        "Memorithm",
        "Memorithm/",
        "/ADA",
        "a/b/c",
        "Memo rithm/ADA",
        "Memorithm/AD\u{e9}",
        "Memorithm/ADA\n",
    ] {
        assert!(
            ProducerProvenance::new(repository, revision, "id", digest).is_err(),
            "repository {repository:?} accepted"
        );
    }
    for bad_revision in [
        "",
        &revision[..39],
        &format!("{revision}0"),
        &revision.to_uppercase(),
        "g123456789abcdef0123456789abcdef01234567",
    ] {
        assert_eq!(
            ProducerProvenance::new("Memorithm/ADA", bad_revision, "id", digest),
            Err(ExperimentError::InvalidProducerRevision),
            "revision {bad_revision:?}"
        );
    }
    for bad_digest in [
        "",
        &digest[..63],
        &format!("{digest}0"),
        &digest.to_uppercase(),
    ] {
        assert_eq!(
            ProducerProvenance::new("Memorithm/ADA", revision, "id", bad_digest),
            Err(ExperimentError::InvalidArtifactDigest),
            "digest {bad_digest:?}"
        );
    }
    let long = "a".repeat(crate::model::MAX_IDENTIFIER_BYTES + 1);
    let at_limit = "a".repeat(crate::model::MAX_IDENTIFIER_BYTES);
    assert!(ProducerProvenance::new("Memorithm/ADA", revision, &at_limit, digest).is_ok());
    for identity in [
        "",
        "has space",
        "tab\there",
        "new\nline",
        "nul\0",
        long.as_str(),
    ] {
        assert!(
            ProducerProvenance::new("Memorithm/ADA", revision, identity, digest).is_err(),
            "identity {identity:?} accepted"
        );
    }
}

#[test]
fn experiment_error_messages_are_distinct() {
    let errors = [
        ExperimentError::InvalidField("f"),
        ExperimentError::InvalidProducerRevision,
        ExperimentError::InvalidArtifactDigest,
        ExperimentError::Semantic("s".into()),
        ExperimentError::Workload("w".into()),
        ExperimentError::Implementation("i".into()),
        ExperimentError::Objective("o".into()),
        ExperimentError::SemanticImplementationMismatch,
        ExperimentError::MissingHardwareEvidence,
        ExperimentError::MissingQualityEvidence,
        ExperimentError::TooManyEvidenceBindings,
        ExperimentError::DuplicateEvidenceBinding,
        ExperimentError::UnsupportedVersion(7),
        ExperimentError::MalformedCanonical("m".into()),
        ExperimentError::IndexFull,
        ExperimentError::DuplicateExperiment,
        ExperimentError::FingerprintCollision,
    ];
    let messages: std::collections::BTreeSet<String> =
        errors.iter().map(ToString::to_string).collect();
    assert_eq!(messages.len(), errors.len());
    assert!(messages.iter().all(|message| !message.is_empty()));
}

#[test]
fn index_rejects_duplicates_and_reports_estimated_cost_records() {
    let plain = record_with(
        ObjectiveVector::new(CorrectnessStatus::Provisional),
        Vec::new(),
    );
    let estimated = record_with(
        ObjectiveVector::new(CorrectnessStatus::Provisional)
            .with_estimated(EstimatedCost {
                workspace_bytes: Some(64),
                ..EstimatedCost::default()
            })
            .unwrap(),
        Vec::new(),
    );
    let mut index = ExperimentIndex::new();
    assert!(index.is_empty());
    let first = index.insert(plain.clone()).unwrap();
    assert_eq!(
        index.insert(plain.clone()),
        Err(ExperimentError::DuplicateExperiment)
    );
    index.insert(estimated.clone()).unwrap();
    assert_eq!(index.len(), 2);
    assert_eq!(index.records_with_estimated_cost().len(), 1);
    assert_eq!(
        index.records_with_estimated_cost()[0].fingerprint(),
        estimated.fingerprint()
    );
    assert_eq!(index.records_with_measured_cost().len(), 0);
    assert_eq!(index.get(first), Some(&plain));
    assert_eq!(
        first.length(),
        u64::try_from(plain.to_canonical_text().len()).unwrap()
    );
    assert_eq!(
        first.to_string(),
        format!(
            "{:016x}-{:016x}-{:016x}",
            first.primary(),
            first.secondary(),
            first.length()
        )
    );
}

#[test]
fn index_decoder_rejects_every_single_edit_and_structural_forgery() {
    let first = record_with(
        ObjectiveVector::new(CorrectnessStatus::Provisional),
        Vec::new(),
    );
    let second = rich_record();
    let mut index = ExperimentIndex::new();
    index.insert(first).unwrap();
    index.insert(second).unwrap();
    let text = index.to_canonical_text();
    let decoded = ExperimentIndex::from_canonical_text(&text).unwrap();
    assert_eq!(decoded.len(), 2);
    assert_eq!(decoded.to_canonical_text(), text);

    let mut accepted = Vec::new();
    for (label, mutant) in single_edit_mutants(&text)
        .into_iter()
        .step_by(MUTANT_STRIDE)
    {
        if mutant != text && ExperimentIndex::from_canonical_text(&mutant).is_ok() {
            accepted.push(label);
        }
    }
    assert!(accepted.is_empty(), "accepted mutants: {accepted:?}");

    let lines: Vec<&str> = text.lines().collect();
    let rebuild = |lines: &[String]| {
        let mut joined = lines.join("\n");
        joined.push('\n');
        joined
    };
    let owned: Vec<String> = lines.iter().map(|line| (*line).to_owned()).collect();
    // Same two entries in the opposite order are not the canonical encoding.
    let mut reordered = owned.clone();
    reordered.swap(3, 4);
    assert!(ExperimentIndex::from_canonical_text(&rebuild(&reordered)).is_err());
    // Duplicate entry (count adjusted) is a duplicate experiment.
    let mut duplicate = owned.clone();
    duplicate[2] = "count=2".into();
    duplicate[4] = duplicate[3].clone().replace("entry_0", "entry_1");
    assert_eq!(
        ExperimentIndex::from_canonical_text(&rebuild(&duplicate)).unwrap_err(),
        ExperimentError::DuplicateExperiment
    );
    // Declared count beyond the maximum is refused before reading entries.
    let mut huge = owned.clone();
    huge[2] = format!("count={}", crate::index::MAX_INDEX_ENTRIES + 1);
    assert_eq!(
        ExperimentIndex::from_canonical_text(&rebuild(&huge)).unwrap_err(),
        ExperimentError::IndexFull
    );
    // Unsupported version is reported as such.
    let mut version = owned;
    version[1] = "version=2".into();
    assert_eq!(
        ExperimentIndex::from_canonical_text(&rebuild(&version)).unwrap_err(),
        ExperimentError::UnsupportedVersion(2)
    );
    // The empty index is canonical and round-trips.
    let empty = ExperimentIndex::new().to_canonical_text();
    assert!(
        ExperimentIndex::from_canonical_text(&empty)
            .unwrap()
            .is_empty()
    );
}
