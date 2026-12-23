# -*- coding: utf-8 -*-
"""clean_all.py — strip comments, remove Persian, fix EAGLE nc, report, commit."""
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(r"D:\DAPR-YOLO26")
PERSIAN_RE = re.compile(r'[\u0600-\u06FF\u200C\u200D\uFB50-\uFDFF\uFE70-\uFEFF]')

# ---------- comment strippers ----------
def strip_py_comments(src):
    lines = src.split('\n')
    out = []
    in_string = None
    for line in lines:
        new_line = ''
        i = 0
        while i < len(line):
            if in_string is None:
                if line[i] == '#':
                    break
                if line[i:i+3] == '"""':
                    in_string = '"""'; new_line += '"""'; i += 3; continue
                if line[i:i+3] == "'''":
                    in_string = "'''"; new_line += "'''"; i += 3; continue
                if line[i] == '"':
                    in_string = '"'; new_line += '"'; i += 1; continue
                if line[i] == "'":
                    in_string = "'"; new_line += "'"; i += 1; continue
            else:
                if in_string in ('"""', "'''"):
                    if line[i:i+3] == in_string:
                        new_line += in_string; in_string = None; i += 3; continue
                else:
                    if line[i] == '\\' and i + 1 < len(line):
                        new_line += line[i] + line[i+1]; i += 2; continue
                    if line[i] == in_string:
                        new_line += in_string; in_string = None; i += 1; continue
            new_line += line[i]
            i += 1
        out.append(new_line.rstrip())
    return '\n'.join(out)

def strip_yaml_comments(src):
    lines = src.split('\n')
    out = []
    for line in lines:
        new_line = ''
        i = 0
        in_single = False
        in_double = False
        while i < len(line):
            if in_single:
                new_line += line[i]
                if line[i] == "'" and (i == 0 or line[i-1] != '\\'):
                    in_single = False
            elif in_double:
                new_line += line[i]
                if line[i] == '"' and (i == 0 or line[i-1] != '\\'):
                    in_double = False
            elif line[i] == '#':
                break
            elif line[i] == "'":
                in_single = True; new_line += line[i]
            elif line[i] == '"':
                in_double = True; new_line += line[i]
            else:
                new_line += line[i]
            i += 1
        out.append(new_line.rstrip())
    return '\n'.join(out)

def strip_md_comments(src):
    return re.sub(r'<!--.*?-->', '', src, flags=re.DOTALL)

# ---------- main ----------
def main():
    apply_mode = '--apply' in sys.argv
    print(f"Mode: {'APPLY' if apply_mode else 'DRY-RUN'}\n")

    r = subprocess.run(['git', 'ls-files'], cwd=REPO, capture_output=True, text=True)
    files = [f.strip() for f in r.stdout.splitlines() if f.strip()]
    print(f"Tracked files: {len(files)}\n")

    py   = [f for f in files if f.endswith('.py')]
    yaml = [f for f in files if f.endswith(('.yaml', '.yml'))]
    md   = [f for f in files if f.endswith('.md')]
    print(f"Python: {len(py)}  YAML: {len(yaml)}  MD: {len(md)}\n")

    changes = []
    persian_issues = []

    for f in files:
        p = REPO / f
        if not p.exists():
            continue
        try:
            orig = p.read_text(encoding='utf-8')
        except (UnicodeDecodeError, PermissionError):
            continue

        new = orig
        if f.endswith('.py'):
            new = strip_py_comments(orig)
        elif f.endswith(('.yaml', '.yml')):
            new = strip_yaml_comments(orig)
        elif f.endswith('.md'):
            new = strip_md_comments(orig)

        rem = PERSIAN_RE.findall(new)
        if rem:
            persian_issues.append((f, len(rem)))

        if new != orig:
            changes.append((f, len(orig), len(new)))
            if apply_mode:
                p.write_text(new, encoding='utf-8')

    print("=" * 78)
    print("COMMENT STRIPPING")
    print("=" * 78)
    if changes:
        for f, a, b in changes:
            print(f"  [changed] {f}: {a} -> {b} chars")
    else:
        print("  No changes needed.")

    print("\n" + "=" * 78)
    print("PERSIAN TEXT REMAINING")
    print("=" * 78)
    if persian_issues:
        for f, n in persian_issues:
            print(f"  [PERSIAN] {f}: {n} chars")
        print("\n  -> These are likely inside docstrings/strings. Translate or remove manually.")
    else:
        print("  No Persian text found.")

    print("\n" + "=" * 78)
    print("EAGLE CONFIG nc CHECK")
    print("=" * 78)
    for f in [x for x in yaml if 'configs/EAGLE/' in x]:
        p = REPO / f
        txt = p.read_text(encoding='utf-8')
        m = re.search(r'^nc:\s*(\d+)', txt, re.MULTILINE)
        if m and int(m.group(1)) != 2:
            print(f"  [FIX] {f}: nc: {m.group(1)} -> nc: 2")
            if apply_mode:
                txt = re.sub(r'^nc:\s*\d+', 'nc: 2', txt, flags=re.MULTILINE)
                p.write_text(txt, encoding='utf-8')
        elif m:
            print(f"  [OK]  {f}: nc: {m.group(1)}")
        else:
            print(f"  [WARN] {f}: no nc field found")

    if not apply_mode:
        print("\nDry-run finished. Re-run with --apply to write changes.")
        return

    print("\n" + "=" * 78)
    print("COMMIT & PUSH")
    print("=" * 78)
    subprocess.run(['git', 'add', '-A'], cwd=REPO)
    r = subprocess.run(['git', 'commit', '-m',
                        'Strip comments, remove Persian, fix EAGLE nc'],
                       cwd=REPO, capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip())
    r = subprocess.run(['git', 'push', 'origin', 'main'],
                       cwd=REPO, capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip() or 'pushed')

if __name__ == '__main__':
    main()