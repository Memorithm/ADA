#!/usr/bin/env python3
"""Plan the Miri job matrix for .github/workflows/ci.yml.

Outputs (appended to $GITHUB_OUTPUT, and printed for the log):
  mode    full | scoped | none
  matrix  JSON for strategy.matrix: {"include":[{"name": "...", "packages": "-p a -p b"}]}

Policy (soundness first, speed second):
  * push to main, schedule, workflow_dispatch, or any unknown event: full workspace.
  * pull_request: diff against the PR base.
      - A change to the workspace manifest/lockfile/toolchain/lint config, to this
        planner, or to the CI workflow runs the full workspace.
      - A change that only touches known non-Rust paths (docs, evidence, README, tools,
        scripts, fuzz, the pin-check script) runs no Miri.
      - A change under crates/<name>/ runs Miri on that crate and on every workspace crate
        that depends on it (reverse-dependency closure from cargo metadata).
      - Any other path is treated as unknown and runs the full workspace.
  * Selected crates are packed into shards balanced by weight, so wall time is about the
    slowest shard rather than the sum.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_SHARDS = 3
# Crates whose Miri time dominates are split into test-module groups, plus one
# remainder job that runs everything the groups did NOT name (--skip), so no test can be lost even
# if a module is added or renamed (lib.rs tests, integration tests, doc tests).
#
# Measured on the CI runner (seconds of Miri test time per module, run 49429561559, #88):
#   reduced_rank 2759 (one test, witness_wins_on_hidden_low_rank_structure, is ~2690 s),
#   proj_order 342, quant_screen 216, value_radius 181, cone_bucket 163, pca_rotate 136,
#   cone_tree 103, two_stage 93, holder 78, norm_sum 47, norm_order 45, centered 41,
#   split_dim 22, qk_box 15, two_stat 8, block_sparse 5, qk_hierarchy 4, temporal_anchor 4.
# Balancing by #[test] count put reduced_rank together with three other modules in a 48 min shard.
#
# Per-test measurement of reduced_rank on three CI runs (jobs 152242919313, 152283499184,
# 152413881770): witness_wins_on_hidden_low_rank_structure 4056 s, 4019 s, 2221 s (it is a
# single test, n=1024, d=64, not shrunk under Miri); the six other tests of the module take
# 103 s, 101 s and 57 s in total. The slow test therefore runs alone in its own shard, with
# exactly the same code and size under Miri, and the module's other tests are spread over the
# ordinary groups. It still sets the floor of a full run, since a test cannot be split.
SLOW_TESTS = {
    "ada-a3-certified-softmax": ["reduced_rank::tests::witness_wins_on_hidden_low_rank_structure"],
}
MODULE_SECONDS = {
    "ada-a3-certified-softmax": {
        "reduced_rank": 100, "proj_order": 342, "quant_screen": 216, "value_radius": 181,
        "cone_bucket": 163, "pca_rotate": 136, "cone_tree": 103, "two_stage": 93,
        "holder": 78, "norm_sum": 47, "norm_order": 45, "centered": 41,
        "split_dim": 22, "qk_box": 15, "two_stat": 8, "block_sparse": 5,
        "qk_hierarchy": 4, "temporal_anchor": 4,
    }
}
# Target seconds per module group; the group count follows from the measured total.
SPLIT_TARGET_SECONDS = 500
SPLIT_MAX_GROUPS = 6
SPLIT_CRATES = ("ada-a3-certified-softmax",)
# Seconds of Miri time per crate when known (see .github/miri-weights.json); missing crates
# fall back to a weight derived from the number of #[test] functions.
WEIGHTS_FILE = ROOT / ".github" / "miri-weights.json"

FULL_TRIGGER_EXACT = {
    "Cargo.toml",
    "Cargo.lock",
    "clippy.toml",
    "rust-toolchain",
    "rust-toolchain.toml",
    ".github/workflows/ci.yml",
    ".github/scripts/miri-plan.py",
    ".github/miri-weights.json",
}
NO_MIRI_PREFIXES = (
    "docs/",
    "evidence/",
    "investigations/",
    "tools/",
    "scripts/",
    "fuzz/",
    ".github/copilot-instructions.md",
    ".github/scripts/verify-action-pins.sh",
    ".github/workflows/native-aarch64.yml",
    ".github/workflows/research-tier.yml",
)
NO_MIRI_EXACT = {"README.md", "AGENTS.md", "LICENSE", ".gitignore"}


def run(*cmd):
    return subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout


def workspace_packages():
    meta = json.loads(run("cargo", "metadata", "--format-version", "1", "--locked", "--no-deps"))
    members = set(meta["workspace_members"])
    pkgs = {p["name"]: p for p in meta["packages"] if p["id"] in members}
    by_dir = {}
    for name, p in pkgs.items():
        rel = Path(p["manifest_path"]).parent.relative_to(ROOT).as_posix()
        by_dir[rel] = name
    deps = {name: {d["name"] for d in p["dependencies"] if d["name"] in pkgs} for name, p in pkgs.items()}
    return pkgs, by_dir, deps


def reverse_closure(seed, deps):
    selected = set(seed)
    changed = True
    while changed:
        changed = False
        for name, ds in deps.items():
            if name not in selected and ds & selected:
                selected.add(name)
                changed = True
    return selected


def classify(files, by_dir, pkgs, deps):
    """Return ('full'|'none'|'scoped', set_of_packages)."""
    seeds = set()
    for f in files:
        if f in FULL_TRIGGER_EXACT:
            return "full", set(pkgs)
        if f in NO_MIRI_EXACT or f.endswith(".md") or f.startswith(NO_MIRI_PREFIXES):
            continue
        owner = None
        for d, name in by_dir.items():
            if d != "." and (f == d or f.startswith(d + "/")):
                owner = name
                break
        if owner is None:
            return "full", set(pkgs)  # unknown path: be conservative
        seeds.add(owner)
    if not seeds:
        return "none", set()
    return "scoped", reverse_closure(seeds, deps)


def weight_of(name, pkgs, table):
    if name in table:
        return float(table[name])
    manifest_dir = Path(pkgs[name]["manifest_path"]).parent
    tests = 0
    for p in manifest_dir.rglob("*.rs"):
        tests += len(re.findall(r"#\[test\]", p.read_text(errors="ignore")))
    return 5.0 + 4.0 * tests


def module_weights(name, pkgs):
    """Seconds per module: measured when known, else derived from the #[test] count."""
    src = Path(pkgs[name]["manifest_path"]).parent / "src"
    known = MODULE_SECONDS.get(name, {})
    weights = {}
    for f in sorted(src.glob("*.rs")):
        if f.stem in ("lib", "main"):
            continue
        tests = len(re.findall(r"#\[test\]", f.read_text(errors="ignore")))
        weights[f.stem] = float(known.get(f.stem, 5.0 + 4.0 * tests))
    return weights


def module_groups(name, pkgs):
    """Split a crate's src/*.rs modules into groups balanced by measured Miri seconds.

    A module heavier than the target gets a group of its own; the others are packed
    greedily (longest first) into the remaining groups.
    """
    weights = module_weights(name, pkgs)
    if not weights:
        return []
    total = sum(weights.values())
    groups = max(1, min(SPLIT_MAX_GROUPS, -(-int(total) // SPLIT_TARGET_SECONDS)))
    heavy = sorted((m for m, w in weights.items() if w > SPLIT_TARGET_SECONDS), key=lambda m: -weights[m])
    light = sorted((m for m in weights if m not in heavy), key=lambda m: (-weights[m], m))
    result = [[m] for m in heavy]
    slots = max(1, groups - len(heavy)) if light else 0
    bins = [[0.0, []] for _ in range(slots)]
    for m in light:
        b = min(bins, key=lambda b: b[0])
        b[0] += weights[m]
        b[1].append(m)
    result += [sorted(b[1]) for b in bins if b[1]]
    return result


def shard(selected, pkgs, table):
    include = []
    rest = set(selected)
    for name in SPLIT_CRATES:
        if name not in rest:
            continue
        rest.discard(name)
        slow = SLOW_TESTS.get(name, [])
        mods = module_groups(name, pkgs)
        for i, group in enumerate(mods):
            filters = " ".join(f"{m}::" for m in group)
            # A group that contains a module with a slow test must not run that test itself
            # (the filter is a substring match); it has its own shard below.
            skips = " ".join(f"--skip {t}" for t in slow if t.split("::")[0] in group)
            args = f"{filters} {skips}".strip()
            include.append({"name": f"{name} part {i + 1}", "packages": f"-p {name} -- {args}"})
        for t in slow:
            include.append({"name": f"{name} slow {t.split('::')[-1]}", "packages": f"-p {name} -- --exact {t}"})
        skips = " ".join(f"--skip {m}::" for g in mods for m in g)
        include.append({"name": f"{name} remainder", "packages": f"-p {name} -- {skips}"})
    include += pack(rest, pkgs, table)
    return include


def pack(selected, pkgs, table):
    weighted = sorted(((weight_of(n, pkgs, table), n) for n in selected), reverse=True)
    k = max(1, min(MAX_SHARDS, len(weighted)))
    bins = [[0.0, []] for _ in range(k)]
    for w, n in weighted:
        lightest = min(bins, key=lambda b: b[0])
        lightest[0] += w
        lightest[1].append(n)
    include = []
    for i, (w, names) in enumerate(b for b in bins if b[1]):
        names.sort()
        include.append(
            {
                "name": f"crates {i + 1} ({len(names)})",
                "packages": " ".join(f"-p {n}" for n in names),
            }
        )
    return include


def main():
    event = os.environ.get("GITHUB_EVENT_NAME", "")
    base = os.environ.get("BASE_SHA", "")
    head = os.environ.get("HEAD_SHA", "HEAD")
    pkgs, by_dir, deps = workspace_packages()
    table = json.loads(WEIGHTS_FILE.read_text()) if WEIGHTS_FILE.exists() else {}

    if event == "pull_request" and base:
        files = run("git", "diff", "--name-only", f"{base}...{head}").split("\n")
        files = [f for f in files if f]
        mode, selected = classify(files, by_dir, pkgs, deps)
        print(f"changed files: {len(files)}", file=sys.stderr)
    else:
        mode, selected = "full", set(pkgs)

    include = shard(selected, pkgs, table) if selected else []
    matrix = json.dumps({"include": include}, separators=(",", ":"))
    print(f"mode={mode} crates={len(selected)} shards={len(include)}")
    for item in include:
        print(f"  {item['name']}: {item['packages']}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as fh:
            fh.write(f"mode={mode}\n")
            fh.write(f"matrix={matrix}\n")
            fh.write(f"has_work={'true' if include else 'false'}\n")


if __name__ == "__main__":
    main()
