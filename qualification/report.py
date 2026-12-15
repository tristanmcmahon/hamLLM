"""Summarise a qualification run: pass rate per model and task kind, with failure reasons and resource use."""
import collections
import json
import sys

from .common import RESULTS


def main(run="v1"):
    rs = [json.loads(l) for l in (RESULTS / ("%s.jsonl" % run)).read_text().splitlines()]
    by = collections.defaultdict(list)
    for r in rs:
        by[(r["model"], r["kind"])].append(r)
    print("%-22s %-9s %9s %8s %8s %6s  top failure reasons" % ("model", "kind", "pass/run", "skipped", "errors", "secs"))
    for (m, k), v in sorted(by.items()):
        ran = [r for r in v if "passed" in r]
        why = collections.Counter(r["reason"] for r in ran if not r["passed"]).most_common(2)
        secs = sum(r.get("secs", 0) for r in ran)
        print("%-22s %-9s %4d/%-4d %8d %8d %6.0f  %s" % (m, k, sum(r["passed"] for r in ran), len(ran),
              sum("skipped" in r for r in v), sum("error" in r for r in v), secs, why))
    trunc = sum(1 for r in rs if r.get("truncated"))
    print("truncated generations:", trunc)


if __name__ == "__main__":
    main(*sys.argv[1:])
