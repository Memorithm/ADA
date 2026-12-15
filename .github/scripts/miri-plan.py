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
# Crates whose Miri time dominates are split into this many test-module groups, plus one
# remainder job that runs everything the groups did NOT name (--skip), so no test can be lost even
# if a module is added or renamed (lib.rs tests, integration tests, doc tests).
SPLIT_CRATES = {"ada-a3-certified-softmax": 4}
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


def module_groups(name, pkgs, groups):
    """Split a crate's src/*.rs modules into balanced groups by #[test] count."""
    src = Path(pkgs[name]["manifest_path"]).parent / "src"
    counts = {}
    for f in sorted(src.glob("*.rs")):
        if f.stem in ("lib", "main"):
            continue
        counts[f.stem] = len(re.findall(r"#\[test\]", f.read_text(errors="ignore")))
    bins = [[0, []] for _ in range(groups)]
    for mod, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        lightest = min(bins, key=lambda b: b[0])
        lightest[0] += c
        lightest[1].append(mod)
    return [sorted(b[1]) for b in bins if b[1]]


def shard(selected, pkgs, table):
    include = []
    rest = set(selected)
    for name, groups in SPLIT_CRATES.items():
        if name not in rest:
            continue
        rest.discard(name)
        mods = module_groups(name, pkgs, groups)
        for i, group in enumerate(mods):
            filters = " ".join(f"{m}::" for m in group)
            include.append({"name": f"{name} part {i + 1}", "packages": f"-p {name} -- {filters}"})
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
