"""Mine candidate engineering tasks from Ham repository history: commits that change source and tests together."""
from __future__ import annotations

import json
import re
import sys

from .common import CORPUS, PROJECTS, REPOS, git

FIX = re.compile(r"\b(fix|fixes|fixed|repair|correct|correction|bug|regress|avoid|prevent|handle|stop|harden|refus)\w*", re.I)
MAX_SRC_LINES, MIN_SRC_LINES, MAX_FILES = 100, 2, 10


def is_test(path):
    return path.startswith("tests/") and path.endswith(".py") and path.rsplit("/", 1)[-1].startswith("test_")


def candidates(repo_name):
    repo = PROJECTS / repo_name
    out = []
    for line in git(repo, "log", "--no-merges", "--format=%H\t%P\t%s").splitlines():
        sha, parents, subject = (line.split("\t", 2) + ["", ""])[:3]
        if len(parents.split()) != 1:
            continue
        stat = git(repo, "diff", "--numstat", parents, sha).splitlines()
        files, src_lines, tests, srcs, ok = [], 0, [], [], True
        for s in stat:
            a, d, path = s.split("\t", 2)
            if a == "-":  # binary
                ok = False
                break
            files.append(path)
            if is_test(path):
                tests.append(path)
            elif path.endswith(".py") and not path.startswith("tests/"):
                srcs.append(path)
                src_lines += int(a) + int(d)
        if (not ok or not tests or not srcs or len(files) > MAX_FILES
                or not MIN_SRC_LINES <= src_lines <= MAX_SRC_LINES):
            continue
        out.append({"repo": repo_name, "fix": sha, "parent": parents, "subject": subject, "tests": tests,
                    "src": srcs, "src_lines": src_lines, "kind": "fix" if FIX.search(subject) else "feature"})
    return out


def main():
    CORPUS.mkdir(parents=True, exist_ok=True)
    found = [c for r in REPOS for c in candidates(r)]
    (CORPUS / "candidates.json").write_text(json.dumps(found, indent=1))
    print(len(found), "candidates", {k: sum(1 for c in found if c["kind"] == k) for k in ("fix", "feature")})


if __name__ == "__main__":
    sys.exit(main())
