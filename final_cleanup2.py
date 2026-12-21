# -*- coding: utf-8 -*-
"""final_cleanup2.py — reads README_new.md, removes extras, commits, pushes, moves tag."""
import subprocess, sys
from pathlib import Path

REPO = Path(r"D:\DAPR-YOLO26")

def run(cmd, check=True):
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    print(">", " ".join(cmd))
    if r.stdout.strip(): print(r.stdout.strip())
    if r.stderr.strip(): print("  [stderr]", r.stderr.strip())
    if check and r.returncode != 0:
        print("FAILED:", cmd); sys.exit(1)
    return r

# Step 1: remove extras
print("=" * 78); print("STEP 1: Remove extra files"); print("=" * 78)
for f in ["fix_all_readme.py", "configs/dapr_yolo26s_3head.yaml"]:
    if (REPO / f).exists():
        run(["git", "rm", f])
    else:
        run(["git", "rm", "--cached", f], check=False)

# Step 2: compare dapr.py vs block.py
print("\n" + "=" * 78); print("STEP 2: Compare utils/dapr.py vs block.py"); print("=" * 78)
u = REPO / "utils/dapr.py"
b = REPO / "ultralytics/nn/modules/block.py"
if u.exists() and b.exists():
    if u.read_bytes() == b.read_bytes():
        print("  IDENTICAL -> removing utils/dapr.py")
        run(["git", "rm", "utils/dapr.py"])
    else:
        print(f"  DIFFER (dapr.py={u.stat().st_size}B, block.py={b.stat().st_size}B)")
        print("  Keeping both; block.py is canonical per paper Section 4.2")
else:
    print("  One missing; skipping")

# Step 3: copy README_new.md -> README.md
print("\n" + "=" * 78); print("STEP 3: Install new README"); print("=" * 78)
src = REPO / "README_new.md"
dst = REPO / "README.md"
if not src.exists():
    print("ERROR: README_new.md not found"); sys.exit(1)
dst.write_bytes(src.read_bytes())
print(f"  README.md updated from README_new.md ({dst.stat().st_size} bytes)")
# remove README_new.md from repo (it was only a staging file)
if src.exists():
    src.unlink()
    print("  README_new.md removed")

# Step 4: commit + push
print("\n" + "=" * 78); print("STEP 4: Commit & push"); print("=" * 78)
run(["git", "add", "-A"])
r = run(["git", "commit", "-m", "Clean repo: remove temp files, update README to match paper"], check=False)
if r.returncode != 0 and "nothing to commit" in (r.stdout + r.stderr).lower():
    print("  Nothing to commit")
r = run(["git", "push", "origin", "main"], check=False)
if r.returncode != 0:
    print("  [WARN] push failed; check network/auth")

# Step 5: move tag
print("\n" + "=" * 78); print("STEP 5: Move tag v1.0-submission to HEAD"); print("=" * 78)
run(["git", "tag", "-f", "v1.0-submission", "HEAD"])
run(["git", "push", "-f", "origin", "v1.0-submission"])

# Step 6: print final hash
print("\n" + "=" * 78); print("FINAL COMMIT HASH"); print("=" * 78)
r = run(["git", "log", "-1", "--format=%H"])
print("\nNEW_HASH:", r.stdout.strip())
print("\nReplace [OLD_HASH] in the paper (Section 5.2 and Data Availability) with the hash above.")