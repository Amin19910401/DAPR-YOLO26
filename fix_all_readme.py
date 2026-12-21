# -*- coding: utf-8 -*-
"""fix_all_readme.py — delete temp files, fix README issues, commit, push."""
import re, subprocess, sys
from pathlib import Path

REPO   = Path(r"D:\DAPR-YOLO26")
README = REPO / "README.md"

# Files to remove from GitHub (temp scripts/reports, not mentioned in paper)
DELETE_FILES = [
    "apply.txt",
    "dryrun.txt",
    "verify.txt",
    "complete_vedai_setup.py",
    "merge_vedai_into_repo.py",
    "verify_final.py",
]

def run(cmd):
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)

# ---------------------------------------------------------------- Step 1: delete
print("=" * 78)
print("STEP 1 — Delete temp files")
print("=" * 78)
for f in DELETE_FILES:
    p = REPO / f
    if not p.exists():
        print(f"  [skip] {f} (not present)")
        continue
    r = run(["git", "rm", f])
    if r.returncode == 0:
        print(f"  [git rm] {f}")
    else:
        # not tracked -> delete locally
        try:
            p.unlink()
            print(f"  [deleted] {f} (was untracked)")
        except Exception as e:
            print(f"  [ERR] {f}: {e}")

# ---------------------------------------------------------------- Step 2: README
print("\n" + "=" * 78)
print("STEP 2 — Fix README.md")
print("=" * 78)
if not README.exists():
    print("ERROR: README.md not found"); sys.exit(1)

txt = README.read_text(encoding="utf-8")
orig = txt
changes = []

# 2a. Fix results table numbers (context-aware; skip if ambiguous)
table_fixes = [
    (r'(YOLO26s(?!-P2)[^|\n]*\|\s*)0\.762\s*\|\s*0\.506\s*\|\s*5\.10',
     r'\g<1>0.767 | 0.509 | 5.72'),
    (r'(YOLO26s-P2(?!-3Head)[^|\n]*\|\s*)0\.778\s*\|\s*0\.524\s*\|\s*6\.25',
     r'\g<1>0.784 | 0.528 | 7.15'),
    (r'(DAPR-YOLO26 \(3-head\)[^|\n]*\|\s*)0\.783\s*\|\s*0\.532\s*\|\s*6\.67',
     r'\g<1>0.788 | 0.536 | 7.62'),
]
for pat, rep in table_fixes:
    txt, n = re.subn(pat, rep, txt)
    if n:
        changes.append(f"Table row updated ({n}x)")

# fallback: simple replace only when value appears exactly once
if not changes:
    print("  [WARN] context patterns not matched; trying simple replace")
    for old, new in [("0.762","0.767"),("0.778","0.784"),("0.783","0.788"),
                     ("0.506","0.509"),("0.524","0.528"),("0.532","0.536"),
                     ("5.10","5.72"),("6.25","7.15"),("6.67","7.62")]:
        c = txt.count(old)
        if c == 1:
            txt = txt.replace(old, new)
            changes.append(f"replaced {old} -> {new} (1x)")
        elif c > 1:
            print(f"  [WARN] '{old}' appears {c}x in README; skipping")

# 2b. Remove journal name from citation BibTeX
txt, n = re.subn(
    r'^\s*journal\s*=\s*\{[^}]*\},?\s*\n',
    '',
    txt,
    flags=re.MULTILINE,
)
if n:
    changes.append(f"Removed journal field ({n}x)")

# 2c. @article -> @misc if journal was the only one removed
if "@article{doustali" in txt and "journal =" not in txt:
    txt = txt.replace("@article{doustali", "@misc{doustali")
    changes.append("Changed @article -> @misc (BibTeX valid without journal)")

# 2d. utils/dapr.py -> ultralytics/nn/modules/block.py
if "utils/dapr.py" in txt:
    txt = txt.replace(
        "utils/dapr.py",
        "ultralytics/nn/modules/block.py"
    )
    changes.append("Updated utils/dapr.py -> ultralytics/nn/modules/block.py")

# 2e. config filename reference
if "dapr_yolo26s_3head.yaml" in txt:
    txt = txt.replace(
        "dapr_yolo26s_3head.yaml",
        "configs/EAGLE/yolo26s_p2_dapr_3head_eagle.yaml"
    )
    changes.append("Updated config filename -> configs/EAGLE/...")

if txt != orig:
    README.write_text(txt, encoding="utf-8")
    print("  README updated:")
    for c in changes: print(f"    - {c}")
else:
    print("  [WARN] no changes applied (patterns not found). Inspect README manually.")

# ---------------------------------------------------------------- Step 3: commit
print("\n" + "=" * 78)
print("STEP 3 — Commit and push")
print("=" * 78)
run(["git", "add", "-A"])
r = run(["git", "commit", "-m", "Fix README: update results, remove journal, fix refs; remove temp files"])
print(r.stdout.strip() or r.stderr.strip())
r = run(["git", "push", "origin", "main"])
print(r.stdout.strip() or r.stderr.strip() or "push done")

print("\nDONE. Run 'git status' to confirm clean tree.")