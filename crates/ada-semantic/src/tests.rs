use super::*;

fn semantic_id(family: SemanticFamily, name: &str) -> SemanticId {
    SemanticId::new(family, name, 1).expect("test semantic identity is valid")
}

fn input(external_mask: Option<Vec<bool>>) -> ReferenceInput {
    ReferenceInput::new(ReferenceInputSpec {
        query_count: 2,
        key_count: 3,
        q_dimension: 2,
        value_dimension: 1,
        queries: vec![1.0, 0.0, 0.0, 1.0],
        keys: vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        values: vec![10.0, 20.0, 30.0],
        external_mask,
    })
    .expect("test reference input is valid")
}

fn standard() -> SemanticProgram {
    SemanticProgram::standard_softmax(
        semantic_id(SemanticFamily::StandardSoftmax, "dense-softmax"),
        MaskRule::Unmasked,
        SelectionRule::All,
        1.0,
    )
    .expect("test semantic program is valid")
}

fn f64_workload() -> WorkloadContract {
    let geometry = ada_workload::AttentionGeometry::new(ada_workload::GeometrySpec {
        sequence_lengths: ada_workload::SequenceLengths::uniform(1, 2, 3).unwrap(),
        query_heads: 1,
        kv_heads: 1,
        qk_dimension: Some(2),
        value_dimension: 1,
        topology: AttentionTopology::SelfAttention,
        head_grouping: ada_workload::HeadGrouping::MultiHead,
    })
    .unwrap();
    WorkloadContract::new(
        geometry,
        ada_workload::WorkloadOptions {
            precision: ada_workload::PrecisionPolicy::new(
                ScalarPrecision::F64,
                ScalarPrecision::F64,
                ScalarPrecision::F64,
                ScalarPrecision::F64,
            ),
            inputs: InputRepresentation::ExplicitQkv,
            ..ada_workload::WorkloadOptions::default()
        },
    )
    .unwrap()
}

#[test]
fn standard_reference_matches_direct_f64_softmax() {
    let output = standard().evaluate(&input(None)).unwrap();
    let denominator = 2.0 * 1.0_f64.exp() + 1.0;
    let expected_first = (10.0 * 1.0_f64.exp() + 20.0 + 30.0 * 1.0_f64.exp()) / denominator;
    let expected_second = (10.0 + 20.0 * 1.0_f64.exp() + 30.0 * 1.0_f64.exp()) / denominator;
    // The reference uses max-shifted exponentials; the direct expression
    // uses an unshifted denominator. Both are f64 paths, but Miri's
    // soft-float exp implementation can accumulate more rounding error
    // than native libm while remaining well within f64 reference accuracy.
    let direct_softmax_tolerance = 1.0e-13;
    assert!((output.output()[0] - expected_first).abs() < direct_softmax_tolerance);
    assert!((output.output()[1] - expected_second).abs() < direct_softmax_tolerance);
    for row in output.weights().chunks_exact(3) {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1.0e-15);
    }
    assert!(matches!(
        output.normalizations()[0],
        NormalizationSummary::Softmax { .. }
    ));
}

#[test]
fn two_composable_weighting_semantics_are_distinct() {
    let signed = SemanticProgram::signed_difference(
        semantic_id(SemanticFamily::DifferentialSigned, "signed-difference"),
        MaskRule::Unmasked,
        SelectionRule::All,
        1.0,
        1.0,
        0.5,
    )
    .unwrap();
    let softmax = standard().evaluate(&input(None)).unwrap();
    let signed_output = signed.evaluate(&input(None)).unwrap();
    assert_ne!(softmax.output(), signed_output.output());
    assert!(
        signed_output
            .weights()
            .chunks_exact(3)
            .all(|row| row.iter().sum::<f64>().abs() < 1.0e-15)
    );
    assert!(matches!(
        signed_output.normalizations()[0],
        NormalizationSummary::SignedDifference { .. }
    ));
}

#[test]
fn mask_window_and_top_k_selection_are_explicit_and_deterministic() {
    let causal = SemanticProgram::standard_softmax(
        semantic_id(SemanticFamily::StandardSoftmax, "causal-softmax"),
        MaskRule::Causal,
        SelectionRule::All,
        1.0,
    )
    .unwrap();
    let causal_output = causal.evaluate(&input(None)).unwrap();
    assert_eq!(causal_output.selected_keys(), &[vec![0], vec![0, 1]]);

    let top_k = SemanticProgram::standard_softmax(
        semantic_id(SemanticFamily::StandardSoftmax, "top-k-softmax"),
        MaskRule::Unmasked,
        SelectionRule::TopK { k: 2 },
        1.0,
    )
    .unwrap();
    let top_k_output = top_k.evaluate(&input(None)).unwrap();
    assert_eq!(top_k_output.selected_keys(), &[vec![0, 2], vec![1, 2]]);

    let window = SemanticProgram::standard_softmax(
        semantic_id(SemanticFamily::StandardSoftmax, "window-softmax"),
        MaskRule::Unmasked,
        SelectionRule::Window { radius: 0 },
        1.0,
    )
    .unwrap();
    assert_eq!(
        window.evaluate(&input(None)).unwrap().selected_keys(),
        &[vec![0], vec![1]]
    );
}

#[test]
fn input_transform_and_external_mask_have_reference_paths() {
    let descriptor = SemanticDescriptor::new(
        semantic_id(SemanticFamily::Experimental, "centered-softmax"),
        MaskContract::Bidirectional,
        StateContract::Stateless,
        WeightContract::ProbabilitySimplex,
    );
    let centered = SemanticProgram::new(SemanticProgramSpec {
        descriptor,
        input_transform: InputTransform::CenterRows,
        affinity: AffinityRule::ScaledDotProduct { scale: 1.0 },
        mask: MaskRule::Unmasked,
        selection: SelectionRule::All,
        weight: WeightRule::Softmax,
        value_mix: ValueMixRule::WeightedSum,
        output: OutputRule::Identity,
    })
    .unwrap();
    assert!(centered.evaluate(&input(None)).is_ok());

    let external = SemanticProgram::standard_softmax(
        semantic_id(SemanticFamily::StandardSoftmax, "external-softmax"),
        MaskRule::External {
            identity: "mask-v1".into(),
        },
        SelectionRule::All,
        1.0,
    )
    .unwrap();
    assert_eq!(
        external.evaluate(&input(None)),
        Err(SemanticIrError::MissingExternalMask)
    );
    assert_eq!(
        external.evaluate(&input(Some(vec![false; 6]))),
        Err(SemanticIrError::EmptyVisibleSelection(0))
    );
    let masked = external.evaluate(&input(Some(vec![true, true, false, false, true, true])));
    assert_eq!(masked.unwrap().selected_keys(), &[vec![0, 1], vec![1, 2]]);
}

#[test]
fn canonical_codec_round_trip_and_fingerprint_are_stable() {
    let program = SemanticProgram::signed_difference(
        semantic_id(SemanticFamily::DifferentialSigned, "signed.codec"),
        MaskRule::External {
            identity: "external-mask-v1".into(),
        },
        SelectionRule::TopK { k: 2 },
        0.125,
        1.0,
        0.5,
    )
    .unwrap();
    let text = program.to_canonical_text();
    assert_eq!(text, program.to_canonical_text());
    let decoded = SemanticProgram::from_canonical_text(&text).unwrap();
    assert_eq!(decoded, program);
    assert_eq!(decoded.to_canonical_text(), text);
    assert_eq!(decoded.fingerprint(), program.fingerprint());
    assert_eq!(format!("{}", program.fingerprint()).len(), 16 * 3 + 2);

    let mut malformed = text.clone();
    malformed.push_str("unknown=field\n");
    assert!(SemanticProgram::from_canonical_text(&malformed).is_err());
    let duplicate = format!("{text}output=identity\n");
    assert!(SemanticProgram::from_canonical_text(&duplicate).is_err());
    let future_version = text.replacen("ADA-SEMANTIC-V1", "ADA-SEMANTIC-V2", 1);
    assert_eq!(
        SemanticProgram::from_canonical_text(&future_version),
        Err(SemanticIrError::UnsupportedVersion(2))
    );
}

#[test]
fn invalid_programs_and_inputs_fail_closed() {
    let descriptor = SemanticDescriptor::new(
        semantic_id(SemanticFamily::StandardSoftmax, "bad-descriptor"),
        MaskContract::Bidirectional,
        StateContract::Stateless,
        WeightContract::Signed,
    );
    assert!(
        SemanticProgram::new(SemanticProgramSpec {
            descriptor,
            input_transform: InputTransform::Identity,
            affinity: AffinityRule::ScaledDotProduct { scale: 1.0 },
            mask: MaskRule::Unmasked,
            selection: SelectionRule::All,
            weight: WeightRule::Softmax,
            value_mix: ValueMixRule::WeightedSum,
            output: OutputRule::Identity,
        })
        .is_err()
    );
    assert!(
        SemanticProgram::standard_softmax(
            semantic_id(SemanticFamily::StandardSoftmax, "bad-scale"),
            MaskRule::Unmasked,
            SelectionRule::All,
            0.0,
        )
        .is_err()
    );
    assert!(
        ReferenceInput::new(ReferenceInputSpec {
            query_count: 1,
            key_count: 1,
            q_dimension: 2,
            value_dimension: 1,
            queries: vec![0.0],
            keys: vec![0.0, 0.0],
            values: vec![0.0],
            external_mask: None,
        })
        .is_err()
    );
    assert!(
        ReferenceInput::new(ReferenceInputSpec {
            query_count: 1,
            key_count: 1,
            q_dimension: 2,
            value_dimension: 1,
            queries: vec![f64::NAN, 0.0],
            keys: vec![0.0, 0.0],
            values: vec![0.0],
            external_mask: None,
        })
        .is_err()
    );
}

#[test]
fn floating_point_identity_uses_bits_for_hashable_contracts() {
    let nan = AffinityRule::ScaledDotProduct { scale: f64::NAN };
    assert_eq!(nan, nan);
    assert_ne!(
        AffinityRule::ScaledDotProduct { scale: 0.0 },
        AffinityRule::ScaledDotProduct { scale: -0.0 }
    );
    let signed = WeightRule::SignedDifference {
        positive_scale: 1.0,
        negative_scale: f64::NAN,
    };
    assert_eq!(signed, signed);
}

#[test]
fn extreme_affinity_overflow_is_not_silently_accepted() {
    let input = ReferenceInput::new(ReferenceInputSpec {
        query_count: 1,
        key_count: 1,
        q_dimension: 2,
        value_dimension: 1,
        queries: vec![1.0e308, 0.0],
        keys: vec![1.0e308, 0.0],
        values: vec![1.0],
        external_mask: None,
    })
    .unwrap();
    assert_eq!(
        standard().evaluate(&input),
        Err(SemanticIrError::NonFiniteValue("affinity"))
    );
}

#[test]
fn reference_score_budget_rejects_explosive_shapes_before_allocation() {
    let result = ReferenceInput::new(ReferenceInputSpec {
        query_count: MAX_REFERENCE_QUERIES,
        key_count: MAX_REFERENCE_QUERIES,
        q_dimension: 1,
        value_dimension: 1,
        queries: Vec::new(),
        keys: Vec::new(),
        values: Vec::new(),
        external_mask: None,
    });
    assert_eq!(
        result,
        Err(SemanticIrError::ExceedsLimit {
            field: "score matrix",
            value: MAX_REFERENCE_QUERIES * MAX_REFERENCE_QUERIES,
            maximum: MAX_REFERENCE_SCORE_ELEMENTS,
        })
    );
}

#[test]
fn top_k_cannot_silently_relax_after_masking() {
    let program = SemanticProgram::standard_softmax(
        semantic_id(SemanticFamily::StandardSoftmax, "masked-top-k"),
        MaskRule::External {
            identity: "mask-v1".into(),
        },
        SelectionRule::TopK { k: 2 },
        1.0,
    )
    .unwrap();
    assert_eq!(
        program.evaluate(&input(Some(vec![true, false, false, false, true, false]))),
        Err(SemanticIrError::InvalidField(
            "selection.k exceeds visible keys",
        ))
    );
}

#[test]
fn semantic_identity_is_separate_from_implementation_details_and_workload_limits_are_explicit() {
    let softmax = standard();
    let signed = SemanticProgram::signed_difference(
        semantic_id(SemanticFamily::DifferentialSigned, "signed-difference"),
        MaskRule::Unmasked,
        SelectionRule::All,
        1.0,
        1.0,
        0.5,
    )
    .unwrap();
    assert_ne!(softmax.descriptor().id(), signed.descriptor().id());
    assert!(softmax.validate_for_workload(&f64_workload()).is_ok());

    let f32_workload = WorkloadContract::new(
        f64_workload().geometry().clone(),
        ada_workload::WorkloadOptions {
            precision: ada_workload::PrecisionPolicy::new(
                ScalarPrecision::F32,
                ScalarPrecision::F32,
                ScalarPrecision::F32,
                ScalarPrecision::F32,
            ),
            ..ada_workload::WorkloadOptions::default()
        },
    )
    .unwrap();
    assert!(matches!(
        softmax.validate_for_workload(&f32_workload),
        Err(SemanticIrError::UnsupportedWorkload(_))
    ));
}

#[test]
fn canonical_codec_rejects_non_canonical_spellings() {
    let program = SemanticProgram::signed_difference(
        semantic_id(SemanticFamily::DifferentialSigned, "signed.codec"),
        MaskRule::External {
            identity: "external-mask-v1".into(),
        },
        SelectionRule::TopK { k: 2 },
        0.125,
        1.0,
        0.5,
    )
    .unwrap();
    let text = program.to_canonical_text();
    assert_eq!(
        SemanticProgram::from_canonical_text(&text).unwrap(),
        program
    );

    let mut lines: Vec<&str> = text.lines().collect();
    lines.swap(1, 2);
    let reordered = lines.join(
        "
",
    ) + "
";
    let variants = [
        reordered,
        text.replacen("ADA-SEMANTIC-V1", "ADA-SEMANTIC-V01", 1),
        text.replacen(
            "
semantic_revision=1
",
            "
semantic_revision=01
",
            1,
        ),
        text.replacen(
            "
semantic_revision=1
",
            "
semantic_revision=+1
",
            1,
        ),
        text.replacen(
            "
selection_value=2
",
            "
selection_value=02
",
            1,
        ),
        text.replacen(
            "
selection_value=2
",
            "
selection_value=+2
",
            1,
        ),
    ];
    for variant in variants {
        assert_ne!(variant, text);
        assert_eq!(
            SemanticProgram::from_canonical_text(&variant),
            Err(SemanticIrError::MalformedCanonicalText(
                "text is not in canonical form".into()
            )),
            "{variant}"
        );
    }
}

fn replace_field(text: &str, key: &str, value: &str) -> String {
    let prefix = format!("{key}=");
    assert!(text.lines().any(|line| line.starts_with(&prefix)), "{key}");
    let mut out = String::new();
    for line in text.lines() {
        if line.starts_with(&prefix) {
            out.push_str(&prefix);
            out.push_str(value);
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

#[test]
fn every_rule_combination_round_trips_through_canonical_text() {
    let masks = [
        MaskRule::Unmasked,
        MaskRule::Causal,
        MaskRule::External {
            identity: "mask-v1".into(),
        },
    ];
    let selections = [
        SelectionRule::All,
        SelectionRule::Window { radius: 0 },
        SelectionRule::Window { radius: 3 },
        SelectionRule::TopK { k: 1 },
        SelectionRule::TopK { k: 4096 },
    ];
    let transforms = [InputTransform::Identity, InputTransform::CenterRows];
    let weights = [
        WeightRule::Softmax,
        WeightRule::SignedDifference {
            positive_scale: 1.0,
            negative_scale: 0.5,
        },
    ];
    let mut round_tripped = 0_usize;
    for mask in &masks {
        for selection in selections {
            for transform in transforms {
                for weight in weights {
                    let weight_contract = match weight {
                        WeightRule::Softmax => WeightContract::ProbabilitySimplex,
                        WeightRule::SignedDifference { .. } => WeightContract::Signed,
                    };
                    let descriptor = SemanticDescriptor::new(
                        semantic_id(SemanticFamily::Experimental, "combo"),
                        mask.descriptor_contract(),
                        StateContract::Stateless,
                        weight_contract,
                    );
                    let program = SemanticProgram::new(SemanticProgramSpec {
                        descriptor,
                        input_transform: transform,
                        affinity: AffinityRule::ScaledDotProduct { scale: 0.125 },
                        mask: mask.clone(),
                        selection,
                        weight,
                        value_mix: ValueMixRule::WeightedSum,
                        output: OutputRule::Identity,
                    })
                    .unwrap();
                    let text = program.to_canonical_text();
                    let decoded = SemanticProgram::from_canonical_text(&text).unwrap();
                    assert_eq!(decoded, program);
                    assert_eq!(decoded.to_canonical_text(), text);
                    assert_eq!(decoded.fingerprint(), program.fingerprint());
                    round_tripped += 1;
                }
            }
        }
    }
    assert_eq!(round_tripped, 3 * 5 * 2 * 2);
}

#[test]
fn every_semantic_family_round_trips() {
    for family in [
        SemanticFamily::StandardSoftmax,
        SemanticFamily::DifferentialSigned,
        SemanticFamily::ToeplitzStructured,
        SemanticFamily::ProlateConcentration,
        SemanticFamily::GroundStateGreen,
        SemanticFamily::SpectralFlow,
        SemanticFamily::RecurrentMemory,
        SemanticFamily::Hybrid,
        SemanticFamily::Experimental,
    ] {
        let program = SemanticProgram::standard_softmax(
            semantic_id(family, "family"),
            MaskRule::Unmasked,
            SelectionRule::All,
            1.0,
        )
        .unwrap();
        let text = program.to_canonical_text();
        assert_eq!(
            SemanticProgram::from_canonical_text(&text)
                .unwrap()
                .descriptor()
                .id()
                .family(),
            family
        );
    }
}

#[test]
fn semantic_decoder_rejects_structural_single_edit_mutations() {
    let program = SemanticProgram::signed_difference(
        semantic_id(SemanticFamily::DifferentialSigned, "mutation-target"),
        MaskRule::External {
            identity: "mask-v1".into(),
        },
        SelectionRule::TopK { k: 2 },
        0.5,
        1.0,
        0.25,
    )
    .unwrap();
    let text = program.to_canonical_text();
    assert_eq!(
        SemanticProgram::from_canonical_text(&text).unwrap(),
        program
    );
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
        mutants.push((format!("rename {key}"), edit(Some(format!("x{line}")))));
        mutants.push((
            format!("double equals {key}"),
            edit(Some(format!("{line}="))),
        ));
        mutants.push((format!("no equals {key}"), edit(Some(key.to_owned()))));
        for replacement in ["+", " ", "G", "="] {
            if !value.is_empty() {
                let mut edited = value.to_owned();
                edited.replace_range(0..1, replacement);
                mutants.push((
                    format!("first char {replacement:?} of {key}"),
                    edit(Some(format!("{key}={edited}"))),
                ));
            }
        }
        let mut duplicated = lines.clone();
        duplicated.insert(index, line.clone());
        mutants.push((format!("duplicate {key}"), join(&duplicated)));
        if index + 1 < lines.len() {
            let mut swapped = lines.clone();
            swapped.swap(index, index + 1);
            mutants.push((format!("swap {key}"), join(&swapped)));
        }
    }
    mutants.push(("no final newline".into(), text.trim_end().to_owned()));
    mutants.push(("CRLF".into(), text.replace('\n', "\r\n")));
    mutants.push(("trailing field".into(), format!("{text}extra=1\n")));
    mutants.push(("blank trailing line".into(), format!("{text}\n")));
    mutants.push(("plus version".into(), text.replacen("-V1", "-V+1", 1)));
    mutants.push(("padded version".into(), text.replacen("-V1", "-V01", 1)));
    mutants.push(("empty".into(), String::new()));
    let step = if cfg!(miri) { 17 } else { 1 };
    for cut in (0..text.len()).step_by(step) {
        mutants.push((format!("truncate {cut}"), text[..cut].to_owned()));
    }
    let stride = if cfg!(miri) { 7 } else { 1 };
    for (label, mutant) in mutants.into_iter().step_by(stride) {
        if mutant != text {
            assert!(
                SemanticProgram::from_canonical_text(&mutant).is_err(),
                "accepted mutant: {label}"
            );
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn semantic_decoder_rejects_each_invalid_field_value() {
    let signed = SemanticProgram::signed_difference(
        semantic_id(SemanticFamily::DifferentialSigned, "invalid-values"),
        MaskRule::External {
            identity: "m".into(),
        },
        SelectionRule::Window { radius: 2 },
        0.5,
        1.0,
        0.25,
    )
    .unwrap();
    let signed_text = signed.to_canonical_text();
    let softmax_text = standard().to_canonical_text();
    let nan = format!("0x{:016x}", f64::NAN.to_bits());
    let inf = format!("0x{:016x}", f64::INFINITY.to_bits());
    let zero = format!("0x{:016x}", 0.0_f64.to_bits());
    let negative = format!("0x{:016x}", (-1.0_f64).to_bits());
    let uppercase = format!("0x{:016X}", 1.0_f64.to_bits());
    let one = format!("0x{:016x}", 1.0_f64.to_bits());
    let cases: Vec<(&str, &str, &str, String)> = vec![
        (
            "signed",
            "semantic_family",
            "unknown",
            "unknown family".into(),
        ),
        ("signed", "semantic_name", "", "empty name".into()),
        ("signed", "semantic_name", "zz", "non-hex name".into()),
        ("signed", "semantic_name", "ff", "non-utf8 name".into()),
        (
            "signed",
            "semantic_name",
            "ABCD",
            "uppercase hex name".into(),
        ),
        (
            "signed",
            "semantic_revision",
            "4294967296",
            "revision overflow".into(),
        ),
        (
            "signed",
            "semantic_revision",
            "01",
            "padded revision".into(),
        ),
        (
            "signed",
            "semantic_revision",
            "-1",
            "negative revision".into(),
        ),
        ("signed", "descriptor_state", "stateful", "stateful".into()),
        (
            "signed",
            "descriptor_mask",
            "bogus",
            "descriptor mask".into(),
        ),
        (
            "signed",
            "descriptor_weights",
            "bogus",
            "descriptor weights".into(),
        ),
        ("signed", "input_transform", "bogus", "transform".into()),
        ("signed", "affinity_kind", "bogus", "affinity".into()),
        ("signed", "affinity_value", &nan, "nan scale".into()),
        ("signed", "affinity_value", &inf, "inf scale".into()),
        ("signed", "affinity_value", &zero, "zero scale".into()),
        (
            "signed",
            "affinity_value",
            &negative,
            "negative scale".into(),
        ),
        (
            "signed",
            "affinity_value",
            &uppercase,
            "uppercase float".into(),
        ),
        ("signed", "affinity_value", "0x3ff", "short float".into()),
        (
            "signed",
            "affinity_value",
            "3ff0000000000000",
            "float without prefix".into(),
        ),
        ("signed", "affinity_value", "1.0", "decimal float".into()),
        ("signed", "mask_kind", "bogus", "mask kind".into()),
        ("signed", "mask_value", "", "empty external identity".into()),
        ("signed", "mask_value", "-", "dash external identity".into()),
        (
            "signed",
            "mask_value",
            "abc",
            "odd external identity".into(),
        ),
        ("signed", "selection_kind", "bogus", "selection kind".into()),
        ("signed", "selection_value", "-", "dash window".into()),
        ("signed", "selection_value", "+2", "plus radius".into()),
        ("signed", "selection_value", "02", "padded radius".into()),
        (
            "signed",
            "selection_value",
            "99999999999999999999999",
            "overflow radius".into(),
        ),
        ("signed", "weight_kind", "bogus", "weight kind".into()),
        (
            "signed",
            "weight_positive_scale",
            &zero,
            "zero positive scale".into(),
        ),
        (
            "signed",
            "weight_positive_scale",
            &nan,
            "nan positive scale".into(),
        ),
        (
            "signed",
            "weight_negative_scale",
            &negative,
            "negative negative scale".into(),
        ),
        (
            "signed",
            "weight_negative_scale",
            "-",
            "dash negative scale".into(),
        ),
        ("signed", "value_mix", "bogus", "value mix".into()),
        ("signed", "output", "bogus", "output".into()),
        ("softmax", "mask_value", "x", "unmasked with value".into()),
        ("softmax", "selection_value", "1", "all with value".into()),
        (
            "softmax",
            "weight_positive_scale",
            &one,
            "softmax with positive scale".into(),
        ),
        (
            "softmax",
            "weight_negative_scale",
            &one,
            "softmax with negative scale".into(),
        ),
        (
            "softmax",
            "selection_kind",
            "top-k",
            "top-k without k".into(),
        ),
        (
            "softmax",
            "selection_kind",
            "window",
            "window without radius".into(),
        ),
    ];
    let mut failures = Vec::new();
    for (which, key, value, label) in cases {
        let base = if which == "signed" {
            &signed_text
        } else {
            &softmax_text
        };
        let mutant = replace_field(base, key, value);
        if SemanticProgram::from_canonical_text(&mutant).is_ok() {
            failures.push(label);
        }
    }
    assert!(failures.is_empty(), "accepted: {failures:?}");
    // Selection rules with a zero top-k are invalid.
    let top_k = SemanticProgram::standard_softmax(
        semantic_id(SemanticFamily::StandardSoftmax, "top-k"),
        MaskRule::Unmasked,
        SelectionRule::TopK { k: 1 },
        1.0,
    )
    .unwrap()
    .to_canonical_text();
    assert!(
        SemanticProgram::from_canonical_text(&replace_field(&top_k, "selection_value", "0"))
            .is_err()
    );
}

#[test]
fn semantic_decoder_rejects_descriptor_that_contradicts_rules() {
    let text = standard().to_canonical_text();
    // A descriptor that claims another mask or weight contract than the rules
    // implement must never decode to a program with that descriptor.
    for (key, value) in [
        ("descriptor_mask", "causal"),
        ("descriptor_mask", "external"),
        ("descriptor_weights", "signed"),
    ] {
        let mutant = replace_field(&text, key, value);
        let decoded = SemanticProgram::from_canonical_text(&mutant);
        assert!(decoded.is_err(), "{key}={value} accepted: {decoded:?}");
    }
}
