//! Keeps `docs/ADA3_RESEARCH_LEDGER.md` in sync with the ADA-A3 mechanisms.
//!
//! The ledger is administrative only. This test checks that every mechanism
//! module and every `docs/ADA3_*.md` document is listed, that each row links
//! an existing document, and that each row carries a known verdict class.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

const VERDICT_CLASSES: [&str; 5] = ["NEGATIVE", "MIXED", "SMALL-POSITIVE", "ADAPT", "UNRATED"];
const LEDGER_NAME: &str = "ADA3_RESEARCH_LEDGER.md";

fn has_extension(name: &str, ext: &str) -> bool {
    Path::new(name)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// One parsed ledger table row: (module file, linked document, verdict class).
fn ledger_rows(ledger: &str) -> Vec<(String, String, String)> {
    let mut rows = Vec::new();
    for line in ledger.lines() {
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        // A mechanism row is `| \`mod.rs\` | [DOC](DOC) | date | CLASS | text |`.
        if cells.len() < 6 || !cells[1].starts_with('`') || !cells[1].ends_with(".rs`") {
            continue;
        }
        let module = cells[1].trim_matches('`').to_string();
        let doc = cells[2]
            .split("](")
            .nth(1)
            .and_then(|rest| rest.strip_suffix(')'))
            .unwrap_or("")
            .to_string();
        rows.push((module, doc, cells[4].to_string()));
    }
    rows
}

#[test]
#[cfg_attr(miri, ignore = "reads repository files; Miri isolation forbids it")]
fn ledger_lists_every_mechanism_and_document() {
    let root = repo_root();
    let ledger = fs::read_to_string(root.join("docs").join(LEDGER_NAME)).expect("ledger readable");
    let rows = ledger_rows(&ledger);
    assert!(!rows.is_empty(), "ledger has no mechanism rows");

    let ledger_modules: BTreeSet<&str> = rows.iter().map(|r| r.0.as_str()).collect();
    let ledger_docs: BTreeSet<&str> = rows.iter().map(|r| r.1.as_str()).collect();
    assert_eq!(
        ledger_modules.len(),
        rows.len(),
        "duplicate module row in ledger"
    );
    assert_eq!(
        ledger_docs.len(),
        rows.len(),
        "duplicate document row in ledger"
    );

    let src = root.join("crates/ada-a3-certified-softmax/src");
    for entry in fs::read_dir(&src).expect("src readable") {
        let name = entry
            .expect("dir entry")
            .file_name()
            .to_string_lossy()
            .into_owned();
        if has_extension(&name, "rs") && name != "lib.rs" {
            assert!(
                ledger_modules.contains(name.as_str()),
                "mechanism module {name} missing from docs/{LEDGER_NAME}"
            );
        }
    }
    for module in &ledger_modules {
        assert!(
            src.join(module).is_file(),
            "ledger lists unknown module {module}"
        );
    }

    for entry in fs::read_dir(root.join("docs")).expect("docs readable") {
        let name = entry
            .expect("dir entry")
            .file_name()
            .to_string_lossy()
            .into_owned();
        if name.starts_with("ADA3_") && has_extension(&name, "md") && name != LEDGER_NAME {
            assert!(
                ledger_docs.contains(name.as_str()),
                "document {name} missing from docs/{LEDGER_NAME}"
            );
        }
    }
    for doc in &ledger_docs {
        assert!(
            root.join("docs").join(doc).is_file(),
            "ledger links missing document {doc}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore = "reads repository files; Miri isolation forbids it")]
fn ledger_verdict_classes_are_known() {
    let ledger =
        fs::read_to_string(repo_root().join("docs").join(LEDGER_NAME)).expect("ledger readable");
    for (module, _, class) in ledger_rows(&ledger) {
        assert!(
            VERDICT_CLASSES.contains(&class.as_str()),
            "module {module} has unknown verdict class {class:?}"
        );
    }
}
