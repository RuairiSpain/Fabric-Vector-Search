"""Pin every GitHub Action in .github/workflows to a full commit SHA.

    python tools/pin_actions.py            # rewrite "uses: owner/repo@v4" as "uses: owner/repo@<sha> # v4"
    python tools/pin_actions.py --check    # exit 1 if any action is not pinned to a 40-character SHA

Refs are resolved with the GitHub CLI: look up the exact tag first, peel annotated tags, and
fall back to the exact branch only if tag lookup returned HTTP 404. Run resolution where `gh`
is signed in and review the diff before committing. Dependabot then proposes updates that
keep the SHA and the tag comment in step. Local actions (./path) and docker:// images are left
alone.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from typing import Callable, Dict, List, Tuple
from urllib.parse import quote

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
USES = re.compile(r"^(?P<pre>\s*(?:-\s+)?uses:\s*)(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?P<path>/[^@\s]*)?"
                  r"@(?P<ref>[^\s#]+)(?P<post>.*)$")
SHA = re.compile(r"^[0-9a-f]{40}$")


def _gh_get(path: str):
    result = subprocess.run(["gh", "api", "--hostname", "github.com", "--include", path],
                            check=False, capture_output=True, text=True)
    headers, sep, body = result.stdout.replace("\r\n", "\n").partition("\n\n")
    status_line = re.match(r"^HTTP/[0-9.]+ ([0-9]{3})(?:[ \n]|$)", headers)
    if not sep or not status_line:
        raise RuntimeError(f"{path}: GitHub CLI did not return an HTTP response")
    status = int(status_line[1])
    if not 200 <= status < 300:
        return status, None
    if result.returncode:
        raise RuntimeError(f"{path}: GitHub CLI failed despite HTTP {status}")
    return status, json.loads(body)


def gh_resolve(repo: str, ref: str, *, get=None) -> str:
    get = get or _gh_get
    base = f"repos/{repo}/git"
    if ref.startswith(("refs/tags/", "refs/heads/")):
        names = (ref.removeprefix("refs/"),)
    else:
        names = (f"tags/{ref}", f"heads/{ref}")
    for name in names:
        if any(part in ("", ".", "..") for part in name.split("/")):
            raise ValueError(f"{repo}@{ref}: invalid git ref")
        status, obj = get(f"{base}/ref/{quote(name, safe='/')}")
        if status != 404:
            break
    if status != 200 or not isinstance(obj, dict) or obj.get("ref") != "refs/" + name:
        raise RuntimeError(f"{repo}@{ref}: exact git ref lookup failed (HTTP {status})")
    target, seen = obj.get("object"), set()
    for _ in range(17):
        if not isinstance(target, dict):
            break
        sha, kind = target.get("sha"), target.get("type")
        if not isinstance(sha, str) or not SHA.fullmatch(sha) or sha in seen:
            break
        if kind == "commit":
            return sha
        if kind != "tag" or not name.startswith("tags/") or len(seen) >= 16:
            break
        seen.add(sha)
        status, obj = get(f"{base}/tags/{sha}")
        if status != 200 or not isinstance(obj, dict) or obj.get("sha") != sha:
            raise RuntimeError(f"{repo}@{ref}: annotated tag lookup failed (HTTP {status})")
        target = obj.get("object")
    raise RuntimeError(f"{repo}@{ref}: git ref did not resolve to a commit")


def pin_text(text: str, resolve: Callable[[str, str], str], cache: Dict[Tuple[str, str], str]) -> Tuple[str, List[str]]:
    """Returns (new text, list of 'repo@ref -> sha' changes)."""
    lines, changes = [], []
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        nl = line[len(body):]
        m = USES.match(body)
        if not m or SHA.match(m.group("ref")):
            lines.append(line)
            continue
        repo, ref = m.group("repo"), m.group("ref")
        key = (repo, ref)
        if key not in cache:
            cache[key] = resolve(repo, ref)
        sha = cache[key]
        post = m.group("post")
        comment = re.sub(r"^\s*#.*$", "", post)          # drop an old trailing comment
        lines.append(f"{m.group('pre')}{repo}{m.group('path') or ''}@{sha} # {ref}{comment}{nl}")
        changes.append(f"{repo}@{ref} -> {sha}")
    return "".join(lines), changes


def unpinned(text: str) -> List[str]:
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        m = USES.match(line)
        if m and not SHA.match(m.group("ref")):
            out.append(f"line {i}: {m.group('repo')}@{m.group('ref')}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only report unpinned actions")
    ap.add_argument("files", nargs="*", help="workflow files (default: .github/workflows/*.yml)")
    a = ap.parse_args(argv)
    files = a.files or sorted(glob.glob(os.path.join(ROOT, ".github", "workflows", "*.y*ml")))
    bad, cache = 0, {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            text = fh.read()
        if a.check:
            for u in unpinned(text):
                print(f"{os.path.relpath(f, ROOT)} {u}")
                bad += 1
            continue
        new, changes = pin_text(text, gh_resolve, cache)
        if changes:
            with open(f, "w", encoding="utf-8") as fh:
                fh.write(new)
            for c in changes:
                print(f"{os.path.relpath(f, ROOT)}: {c}")
    if a.check and bad:
        print(f"{bad} action(s) not pinned to a commit SHA; run python tools/pin_actions.py")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
