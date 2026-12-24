"""Ranked recommendations from a `deslop check`, `deslop scan` or `deslop structure` JSON report.

This is a formatting layer. It adds no detector, rule, word list or threshold: every
recommendation is a group of diagnoses that the document check or the quick scan already
produced, with the fix text those tools already wrote.

Grouping key: the rule id and root cause for check reports, the category and pattern for scan
reports. Ranking: total severity, then number of occurrences. The default minimum severity is 1
("minor"), so every diagnosis the check emitted is listed. This follows the project's stated
preference to over-flag rather than miss a real pattern; raise --min-severity to see less.

Per-pattern control: --rules and --exclude-rules keep or drop groups by rule id (for check
reports, for example D4,E4) or by category (for scan reports, for example "stacked hedging").
They only filter what is shown; they never change a diagnosis.

Usage:
  deslop recommend REPORT.json [--top 20] [--min-severity 1] [--rules IDS] [--exclude-rules IDS] [--json OUT]
"""
import argparse
import json
from collections import OrderedDict

SCAN_SEVERITY = {"HIGH": 3, "MEDIUM": 2, "REVIEW": 1}


def _check_groups(report, min_severity):
    groups = OrderedDict()
    for item in report.get("sentences", []):
        for d in item.get("diagnoses", []):
            sev = int(d.get("severity", 0) or 0)
            if sev < min_severity:
                continue
            key = (d.get("rule_id") or "?", d.get("root_cause", ""))
            g = groups.setdefault(key, {"source": "check", "rule_id": key[0], "root_cause": key[1],
                                        "fix": d.get("rewrite_strategy"), "why": d.get("why"),
                                        "evidence_class": d.get("provenance"), "count": 0,
                                        "total_severity": 0, "max_severity": 0, "examples": []})
            g["count"] += 1
            g["total_severity"] += sev
            g["max_severity"] = max(g["max_severity"], sev)
            if len(g["examples"]) < 3:
                g["examples"].append({"sentence_index": item.get("index"),
                                      "section": item.get("section_title"),
                                      "span": (d.get("span") or item.get("text") or "")[:240]})
    for d in (report.get("source_comparison") or {}).get("diagnoses", []) or []:
        sev = int(d.get("severity", 0) or 0)
        if sev < min_severity:
            continue
        key = (d.get("rule_id") or "?", d.get("label", ""))
        groups[key] = {"source": "source_comparison", "rule_id": key[0], "root_cause": key[1],
                       "fix": d.get("correction"), "why": d.get("evidence"), "evidence_class": d.get("status"),
                       "count": 1, "total_severity": sev, "max_severity": sev,
                       "examples": [{"difference": d.get("difference")}]}
    return list(groups.values())


def _scan_groups(report, min_severity):
    groups = OrderedDict()
    for f in report.get("findings", []):
        sev = SCAN_SEVERITY.get(f.get("severity"), 1)
        if sev < min_severity:
            continue
        key = (f.get("category", ""), f.get("pattern", ""))
        g = groups.setdefault(key, {"source": "scan", "rule_id": key[0], "root_cause": key[1],
                                    "fix": f.get("note"), "why": None, "evidence_class": f.get("severity"),
                                    "count": 0, "total_severity": 0, "max_severity": 0, "examples": []})
        g["count"] += 1
        g["total_severity"] += sev
        g["max_severity"] = max(g["max_severity"], sev)
        if len(g["examples"]) < 3:
            g["examples"].append({"span": str(f.get("span", ""))[:240]})
    rare = report.get("rare_word_review") or []
    if rare:
        groups[("rare word review", "")] = {
            "source": "scan", "rule_id": "rare word review", "root_cause": "words absent or rare in academic papers",
            "fix": "Review each word in context; do not replace automatically.", "why": None,
            "evidence_class": "REVIEW", "count": len(rare), "total_severity": len(rare), "max_severity": 1,
            "examples": [{"span": r["word"]} for r in rare[:10]]}
    return list(groups.values())


def recommend(report, min_severity=1, top=20, rules=None, exclude_rules=None):
    if str(report.get("analysis", "")).startswith("paragraph_analysis"):
        groups = _scan_groups(report, min_severity)
        kind = "structure"
    elif "sentences" in report or "source_comparison" in report:
        groups = _check_groups(report, min_severity)
        kind = "check"
    elif "findings" in report:
        groups = _scan_groups(report, min_severity)
        kind = "scan"
    else:
        raise ValueError("not a deslop check or scan report: expected 'sentences' or 'findings'")
    if rules:
        groups = [g for g in groups if g["rule_id"] in rules]
    if exclude_rules:
        groups = [g for g in groups if g["rule_id"] not in exclude_rules]
    groups.sort(key=lambda g: (-g["total_severity"], -g["count"], g["rule_id"]))
    return {"report_kind": kind, "min_severity": min_severity, "n_groups": len(groups),
            "recommendations": groups[:top] if top else groups,
            "note": "Recommendations restate existing diagnoses. They are not proof of machine authorship. "
                    "Any edit must keep every fact, number, name, qualification and relation; check it with "
                    "`deslop preserve`."}


def render_text(res):
    out = ["%d recommendation groups from a %s report (minimum severity %d)"
           % (res["n_groups"], res["report_kind"], res["min_severity"]), ""]
    for i, g in enumerate(res["recommendations"], 1):
        out.append("%d. [%s] %s  (occurrences %d, total severity %d)"
                   % (i, g["rule_id"], g["root_cause"], g["count"], g["total_severity"]))
        if g.get("fix"):
            out.append("   fix: %s" % g["fix"])
        if g.get("evidence_class"):
            label = "evidence class" if g["source"] in ("check", "source_comparison") else "severity"
            out.append("   %s: %s" % (label, g["evidence_class"]))
        for ex in g["examples"]:
            if ex.get("span"):
                out.append("   e.g. %s" % ex["span"])
        out.append("")
    out.append(res["note"])
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ranked recommendations from a deslop check or scan report")
    ap.add_argument("report")
    ap.add_argument("--top", type=int, default=20, help="0 lists every group")
    ap.add_argument("--min-severity", type=int, default=1)
    ap.add_argument("--rules", help="comma-separated rule ids or scan categories to keep")
    ap.add_argument("--exclude-rules", help="comma-separated rule ids or scan categories to drop")
    ap.add_argument("--json", metavar="OUT")
    a = ap.parse_args(argv)

    def ids(v):
        return {x.strip() for x in v.split(",") if x.strip()} if v else None

    with open(a.report, encoding="utf-8") as f:
        report = json.load(f)
    try:
        res = recommend(report, a.min_severity, a.top, ids(a.rules), ids(a.exclude_rules))
    except ValueError as e:
        print(str(e))
        return 2
    print(render_text(res))
    if a.json:
        with open(a.json, "x", encoding="utf-8") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
    return 0
