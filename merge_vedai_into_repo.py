# -*- coding: utf-8 -*-
import argparse, hashlib, shutil, sys
from pathlib import Path

SUBDIRS = ["configs/VEDAI", "manifests/VEDAI", "results/VEDAI"]
SKIP_FILES = {
    "LICENSE", "requirements.txt", "README.md", "README_VEDAI.md",
    "figures/vedai_sample_scenes.png",
}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]

def should_skip(rel):
    r = rel.replace("\\", "/")
    if r in SKIP_FILES:
        return "in skip list"
    if r.startswith("figures/"):
        return "figures/ excluded"
    if r.startswith("_backup_"):
        return "backup folder"
    return ""

def dry_run(src, dst):
    print("\n[DRY-RUN] Nothing will be modified.\n")
    for rel in SUBDIRS:
        s = src / rel
        if not s.exists():
            print(f"  [MISS] {rel}"); continue
        for f in sorted(s.rglob("*")):
            if not f.is_file(): continue
            r = f.relative_to(src).as_posix()
            d = dst / r
            if d.exists():
                tag = "SAME" if sha(f) == sha(d) else "DIFF"
                print(f"  [{tag}] {r}")
            else:
                print(f"  [NEW]  {r}")

def apply(src, dst):
    for rel in SUBDIRS:
        s = src / rel
        if not s.exists():
            print(f"  [MISS] {rel}"); continue
        for f in sorted(s.rglob("*")):
            if not f.is_file(): continue
            r = f.relative_to(src).as_posix()
            reason = should_skip(r)
            if reason:
                print(f"  [SKIP] {r} ({reason})"); continue
            d = dst / r
            d.parent.mkdir(parents=True, exist_ok=True)
            if d.exists() and sha(f) == sha(d):
                print(f"  [SAME] {r}"); continue
            print(f"  [{'OVERWRITE' if d.exists() else 'NEW'}]  {r}")
            shutil.copy2(f, d)
    rv = src / "README_VEDAI.md"
    if rv.exists():
        target = dst / "docs/VEDAI_README.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(rv, target)
        print("  [NEW]  docs/VEDAI_README.md")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("vedai")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    repo, vedai = Path(args.repo), Path(args.vedai)
    if not repo.exists() or not vedai.exists():
        print("ERROR: path not found"); sys.exit(1)
    print(f"Repo:  {repo}\nVEDAI: {vedai}\n")
    (dry_run if args.dry_run else apply)(vedai, repo)

if __name__ == "__main__":
    main()