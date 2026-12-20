# -*- coding: utf-8 -*-
"""verify_final.py — Final verification of DAPR-YOLO26 repo vs paper."""
import csv, json, subprocess, sys
from pathlib import Path

REPO = Path(r"D:\DAPR-YOLO26")

# What the paper says should exist (relative to repo root)
EXPECTED = {
    # Top-level
    "README.md": "paper/repo overview",
    "LICENSE": "MIT license",
    "requirements.txt": "dependencies",
    ".gitignore": "git ignore rules",
    # Configs — EAGLE (4) + VEDAI (4)
    "configs/EAGLE/yolo26s_p2_eagle_3head.yaml": "EAGLE 3-head config",
    "configs/EAGLE/yolo26s_p2_eagle_4head.yaml": "EAGLE 4-head config",
    "configs/EAGLE/yolo26s_p2_dapr_3head_eagle.yaml": "EAGLE DAPR 3-head",
    "configs/EAGLE/yolo26s_p2_dapr_4head_eagle.yaml": "EAGLE DAPR 4-head",
    "configs/VEDAI/yolo26s_p2_vedai_3head.yaml": "VEDAI 3-head",
    "configs/VEDAI/yolo26s_p2_vedai_4head.yaml": "VEDAI 4-head",
    "configs/VEDAI/yolo26s_p2_dapr_3head_vedai.yaml": "VEDAI DAPR 3-head",
    "configs/VEDAI/yolo26s_p2_dapr_4head_vedai.yaml": "VEDAI DAPR 4-head",
    # EAGLE manifests
    "manifests/runs_summary.csv": "EAGLE 21 runs",
    "manifests/checkpoint_fitness_summary.csv": "EAGLE fitness",
    "manifests/ancestry_audit.json": "campaign overlap audit",
    # VEDAI manifests
    "manifests/VEDAI/class_mapping.json": "VEDAI class mapping",
    "manifests/VEDAI/split_manifest.json": "VEDAI splits",
    "manifests/VEDAI/val_counts.json": "VEDAI val counts",
    "manifests/VEDAI/runs_summary.csv": "VEDAI 12 runs",
    "manifests/VEDAI/checkpoint_fitness_summary.csv": "VEDAI fitness",
    # Scripts
    "scripts/generate_splits.py": "EAGLE split generator",
    "scripts/filter_original_test.py": "EAGLE original filter",
    "scripts/convert_eagle_obb_to_hbb.py": "EAGLE HBB converter",
    "scripts/convert_vedai_to_yolo.py": "VEDAI converter",
    "scripts/generate_vedai_splits.py": "VEDAI split generator",
    # Code
    "ultralytics/nn/modules/block.py": "DAPR_only_v3 + ablations",
    # VEDAI results
    "results/VEDAI/all_runs.json": "VEDAI per-run results",
    "results/VEDAI/per_class_test.csv": "VEDAI per-class",
    "results/VEDAI/summary.csv": "VEDAI summary",
    # Docs
    "docs/VEDAI_README.md": "VEDAI readme",
    # Splits
    "splits/README.md": "split docs",
}

# Files that must NOT exist (license / repo hygiene)
FORBIDDEN = [
    "figures/vedai_sample_scenes.png",
    "_backup_",
]

def h(t): print("\n" + "="*78 + "\n  " + t + "\n" + "="*78)

def check_exists():
    h("1. EXPECTED FILES")
    ok = miss = 0
    for rel, desc in EXPECTED.items():
        p = REPO / rel
        if p.exists():
            print(f"  [OK]   {rel}  ({desc})")
            ok += 1
        else:
            print(f"  [MISS] {rel}  ({desc})")
            miss += 1
    print(f"\n  Result: {ok}/{len(EXPECTED)} present, {miss} missing")
    return miss

def check_forbidden():
    h("2. FORBIDDEN FILES")
    bad = []
    for p in REPO.rglob("*"):
        if not p.is_file(): continue
        r = p.relative_to(REPO).as_posix()
        for f in FORBIDDEN:
            if f in r or r.startswith("_backup_"):
                bad.append(r); break
    if bad:
        for r in bad: print(f"  [WARN] forbidden: {r}")
    else:
        print("  [OK] no forbidden files")
    return len(bad)

def check_runs():
    h("3. RUN COUNTS")
    # EAGLE: 7 models x 3 seeds = 21
    p = REPO / "manifests/runs_summary.csv"
    if p.exists():
        with p.open("r", encoding="utf-8-sig") as f:
            n = sum(1 for _ in csv.DictReader(f))
        status = "OK" if n == 21 else "WARN"
        print(f"  [{status}] manifests/runs_summary.csv: {n} rows (paper: 21)")
    else:
        print("  [MISS] manifests/runs_summary.csv")
    # VEDAI: 4 models x 3 seeds = 12
    p = REPO / "manifests/VEDAI/runs_summary.csv"
    if p.exists():
        with p.open("r", encoding="utf-8-sig") as f:
            n = sum(1 for _ in csv.DictReader(f))
        status = "OK" if n == 12 else "WARN"
        print(f"  [{status}] manifests/VEDAI/runs_summary.csv: {n} rows (paper: 12)")
    else:
        print("  [MISS] manifests/VEDAI/runs_summary.csv")

def check_vedai_summary():
    h("4. VEDAI summary.csv — Rare/Frequent columns")
    p = REPO / "results/VEDAI/summary.csv"
    if not p.exists():
        print("  [MISS] not found"); return
    with p.open("r", encoding="utf-8-sig") as f:
        r = csv.DictReader(f); rows = list(r); cols = list(r.fieldnames or [])
    has_rare = any("rare" in c.lower() for c in cols)
    has_freq = any("frequent" in c.lower() or "freq" in c.lower() for c in cols)
    print(f"  Rows: {len(rows)}")
    print(f"  Has Rare column:     {'OK' if has_rare else 'MISS'}")
    print(f"  Has Frequent column: {'OK' if has_freq else 'MISS'}")
    if has_rare and has_freq:
        print("  Columns:", ", ".join(cols))

def check_block_py():
    h("5. ultralytics/nn/modules/block.py")
    p = REPO / "ultralytics/nn/modules/block.py"
    if not p.exists():
        print("  [MISS] file not found"); return
    txt = p.read_text(encoding="utf-8", errors="ignore")
    for cls in ["DAPR_only_v3", "DAPR_noPosition", "DAPR_noDelta",
                "DAPR_noGate", "DAPR_noClassPart"]:
        print(f"  [{'OK' if cls in txt else 'MISS'}] class {cls}")
    print(f"  File size: {p.stat().st_size} bytes")

def check_git():
    h("6. GIT STATUS")
    try:
        r = subprocess.run(["git", "status", "--short"],
                           cwd=REPO, capture_output=True, text=True)
        out = r.stdout.strip()
        if not out:
            print("  [OK] working tree clean")
        else:
            print("  [WARN] uncommitted changes:")
            for line in out.splitlines()[:20]:
                print(f"    {line}")
        r2 = subprocess.run(["git", "tag", "--list"],
                            cwd=REPO, capture_output=True, text=True)
        tags = [t.strip() for t in r2.stdout.splitlines() if t.strip()]
        print(f"  Tags: {tags}")
        for need in ["v1.0-submission"]:
            print(f"  [{'OK' if need in tags else 'WARN'}] tag {need}")
    except FileNotFoundError:
        print("  [WARN] git not found")

def check_weights():
    h("7. WEIGHTS (.pt) — should be in GitHub Releases, not Git")
    pts = list(REPO.rglob("*.pt"))
    if not pts:
        print("  [INFO] no .pt files in repo (expected — use GitHub Releases)")
    else:
        total = sum(p.stat().st_size for p in pts)
        print(f"  [WARN] {len(pts)} .pt files in tree, total {total/1e6:.1f} MB")
        print("  These should be moved to GitHub Releases, not Git.")
    # check .gitignore covers weights
    gi = REPO / ".gitignore"
    if gi.exists():
        txt = gi.read_text(encoding="utf-8", errors="ignore")
        if "*.pt" in txt: print("  [OK] .gitignore has *.pt")
        else: print("  [WARN] .gitignore missing *.pt")

def main():
    print(f"VERIFYING: {REPO}\n")
    if not REPO.exists():
        print("ERROR: repo not found"); sys.exit(1)
    miss = check_exists()
    bad  = check_forbidden()
    check_runs()
    check_vedai_summary()
    check_block_py()
    check_git()
    check_weights()

    h("SUMMARY")
    issues = []
    if miss: issues.append(f"{miss} expected files missing")
    if bad:  issues.append(f"{bad} forbidden files present")
    if issues:
        print("  PROBLEMS FOUND:")
        for i in issues: print(f"    - {i}")
        print("\n  Fix the [MISS]/[WARN] lines above, then re-run.")
    else:
        print("  ALL CHECKS PASSED — repo is ready.")
        print("\n  Next: commit, push, and upload .pt weights to GitHub Releases.")
        print("  git add . && git commit -m '...' && git push origin main")

if __name__ == "__main__":
    main()