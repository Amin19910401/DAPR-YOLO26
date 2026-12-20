# -*- coding: utf-8 -*-
"""complete_vedai_setup.py — fixes VEDAI, merges into repo, handles block.py."""
import argparse, csv, json, re, shutil, sys
from pathlib import Path
from collections import defaultdict

RARE = ["plane", "pickup", "tractor", "van"]
FREQ = ["boat", "camping_car", "car", "truck", "other"]

def h(t): print("\n" + "="*78 + "\n  " + t + "\n" + "="*78)

def parse_run(name):
    m = re.match(r"^(.*?)_VEDAI_seed(\d+)_\d{8}_\d{6}$", str(name))
    return (m.group(1), m.group(2)) if m else (None, None)

def read_csv(p):
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f); rows = list(r)
        return rows, list(r.fieldnames or [])

def write_csv(p, rows, cols):
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for row in rows: w.writerow({k: row.get(k, "") for k in cols})

def canonical_model(name):
    n = str(name).lower()
    has_dapr = "dapr" in n
    has_3h = ("3head" in n) or ("3h" in n and "4h" not in n and "4head" not in n)
    if has_dapr: return "DAPR-YOLO26-3H" if has_3h else "DAPR-YOLO26-4H"
    return "YOLO26s-P2-3Head" if has_3h else "YOLO26s-P2-4Head"

def fix_runs(vedai_root, dry):
    h("FIX 1: Deduplicate VEDAI runs (keep highest fitness per model+seed)")
    runs_p = vedai_root / "manifests/VEDAI/runs_summary.csv"
    fit_p  = vedai_root / "manifests/VEDAI/checkpoint_fitness_summary.csv"
    if not runs_p.exists() or not fit_p.exists():
        print("  [SKIP] runs/fitness CSVs not found"); return
    runs_rows, runs_cols = read_csv(runs_p)
    fit_rows, fit_cols = read_csv(fit_p)
    fitness = {}
    for r in fit_rows:
        if r.get("best_fitness"):
            try: fitness[r["run"]] = float(r["best_fitness"])
            except ValueError: pass
    groups = defaultdict(list)
    for r in runs_rows:
        name = r.get("run", "")
        model, seed = parse_run(name)
        if model: groups[(model, seed)].append((name, fitness.get(name, -1)))
    kept, removed = set(), []
    for (model, seed), items in groups.items():
        items.sort(key=lambda x: x[1], reverse=True)
        kept.add(items[0][0])
        for name, fit in items[1:]:
            removed.append((model, seed, name, fit))
    print(f"  Total runs: {len(runs_rows)} | groups: {len(groups)} | keep: {len(kept)} | remove: {len(removed)}")
    for m, s, n, f in removed: print(f"    - {n} (fitness={f})")
    if not dry:
        runs_new = [r for r in runs_rows if r.get("run") in kept]
        fit_new  = [r for r in fit_rows  if r.get("run") in kept]
        write_csv(runs_p, runs_new, runs_cols)
        write_csv(fit_p,  fit_new,  fit_cols)
        print(f"  Saved: runs_summary.csv ({len(runs_new)}), fitness ({len(fit_new)})")

def expand_summary(vedai_root, dry):
    h("FIX 2: Expand summary.csv with Rare/Frequent")
    summary_p = vedai_root / "results/VEDAI/summary.csv"
    pc_p      = vedai_root / "results/VEDAI/per_class_test.csv"
    if not summary_p.exists() or not pc_p.exists():
        print("  [SKIP] summary.csv or per_class_test.csv not found"); return
    pc_rows, pc_cols = read_csv(pc_p)
    print(f"  per_class_test.csv: {len(pc_rows)} rows, cols={pc_cols}")
    model_col = next((c for c in pc_cols if any(x in c.lower() for x in ["model","arch"])), None)
    class_col = next((c for c in pc_cols if "class" in c.lower()), None)
    value_col = next((c for c in pc_cols if "50" in c and "95" in c), None) or next((c for c in pc_cols if "ap" in c.lower()), None)
    if not (model_col and class_col and value_col):
        print(f"  [SKIP] cannot detect columns; rows[0]={pc_rows[0] if pc_rows else None}"); return
    print(f"  Columns: model={model_col}, class={class_col}, value={value_col}")
    by_model = defaultdict(lambda: defaultdict(list))
    for r in pc_rows:
        try:
            m = canonical_model(r[model_col]); cl = r[class_col].lower().strip(); v = float(r[value_col])
            by_model[m][cl].append(v)
        except (KeyError, ValueError): continue
    rare_m, freq_m = {}, {}
    for m, classes in by_model.items():
        rv = [sum(classes[c])/len(classes[c]) for c in RARE if c in classes]
        fv = [sum(classes[c])/len(classes[c]) for c in FREQ if c in classes]
        rare_m[m] = sum(rv)/len(rv) if rv else 0
        freq_m[m] = sum(fv)/len(fv) if fv else 0
    for m in sorted(rare_m):
        print(f"    {m}: rare={rare_m[m]:.4f}, freq={freq_m[m]:.4f}")
    s_rows, s_cols = read_csv(summary_p)
    arch_col = next((c for c in s_cols if any(x in c.lower() for x in ["arch","model"])), None)
    if not arch_col:
        print("  [SKIP] no arch/model column in summary.csv"); return
    new_cols = list(s_cols)
    for nc in ["test_rare_mAP50_95", "test_frequent_mAP50_95"]:
        if nc not in new_cols: new_cols.append(nc)
    for row in s_rows:
        arch = canonical_model(row[arch_col])
        row["test_rare_mAP50_95"] = f"{rare_m.get(arch,0):.4f}"
        row["test_frequent_mAP50_95"] = f"{freq_m.get(arch,0):.4f}"
    if not dry:
        write_csv(summary_p, s_rows, new_cols)
        print("  Saved: summary.csv updated")

def delete_fig(vedai_root, dry):
    h("FIX 3: Delete figures/vedai_sample_scenes.png")
    p = vedai_root / "figures/vedai_sample_scenes.png"
    if not p.exists(): print("  [OK] not present"); return
    print(f"  Found: {p} ({p.stat().st_size/1e6:.1f} MB)")
    if not dry: p.unlink(); print("  Deleted")
    else: print("  [DRY-RUN] would delete")

def merge(vedai_root, repo_root, dry):
    h("MERGE: Copy VEDAI + EAGLE configs into repo")
    for sub in ["configs/VEDAI", "manifests/VEDAI", "results/VEDAI"]:
        src = vedai_root / sub
        if not src.exists(): print(f"  [SKIP] {sub}"); continue
        for f in sorted(src.rglob("*")):
            if not f.is_file(): continue
            rel = f.relative_to(vedai_root).as_posix()
            tgt = repo_root / rel; tgt.parent.mkdir(parents=True, exist_ok=True)
            if tgt.exists():
                if tgt.read_bytes() == f.read_bytes(): continue
                print(f"  [OVERWRITE] {rel}")
            else:
                print(f"  [NEW] {rel}")
            if not dry: shutil.copy2(f, tgt)
    ec = vedai_root / "configs/EAGLE"
    if ec.exists():
        for f in sorted(ec.glob("*.yaml")):
            tgt = repo_root / "configs/EAGLE" / f.name
            tgt.parent.mkdir(parents=True, exist_ok=True)
            if not tgt.exists(): print(f"  [NEW] configs/EAGLE/{f.name}")
            elif tgt.read_bytes() != f.read_bytes(): print(f"  [OVERWRITE] configs/EAGLE/{f.name}")
            else: continue
            if not dry: shutil.copy2(f, tgt)
    rv = vedai_root / "README_VEDAI.md"
    if rv.exists():
        tgt = repo_root / "docs/VEDAI_README.md"; tgt.parent.mkdir(parents=True, exist_ok=True)
        if not tgt.exists() or tgt.read_bytes() != rv.read_bytes():
            print("  [NEW] docs/VEDAI_README.md")
            if not dry: shutil.copy2(rv, tgt)

def handle_block(repo_root, dry):
    h("BLOCK.PY: utils/dapr.py -> ultralytics/nn/modules/block.py")
    src = repo_root / "utils/dapr.py"
    if not src.exists(): print("  [SKIP] utils/dapr.py not found"); return
    tgt = repo_root / "ultralytics/nn/modules/block.py"
    if tgt.exists():
        if tgt.read_bytes() == src.read_bytes(): print("  [SAME] already in place"); return
        print("  [DIFF] exists but different")
    else: print("  [NEW] ultralytics/nn/modules/block.py")
    if not dry:
        tgt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, tgt)
        print("  Copied. Verify DAPR_only_v3 + ablation variants exist.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("vedai")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    repo, vedai = Path(a.repo), Path(a.vedai)
    if not repo.exists(): print(f"ERROR: {repo} not found"); sys.exit(1)
    if not vedai.exists(): print(f"ERROR: {vedai} not found"); sys.exit(1)
    dry = a.dry_run
    print(f"{'DRY-RUN' if dry else 'APPLY'} | repo={repo} | vedai={vedai}")
    fix_runs(vedai, dry); expand_summary(vedai, dry); delete_fig(vedai, dry)
    merge(vedai, repo, dry); handle_block(repo, dry)
    h("DONE")
    print("""
Next:
  1. Review output, then re-run WITHOUT --dry-run
  2. git status; git diff
  3. Still manual (if you have them):
     - scripts/convert_eagle_obb_to_hbb.py
     - scripts/convert_vedai_to_yolo.py
     - results/EAGLE/
     - .pt weights -> GitHub Releases
""")

if __name__ == "__main__":
    main()