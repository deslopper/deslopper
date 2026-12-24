"""Explicit confirmed editorial corrections as a first-class artifact.

This is not a synonym ban list. Each entry records a confirmed editorial correction, scope,
source and required operation. It fires alongside corpus artifacts so a newer
human correction cannot be silently overruled by an older frequency table.
"""
import re

from .. import Artifact, register


@register
class UserCorrections(Artifact):
    name = "user_corrections"
    library = "verified maintainer editorial corrections and project style guidance"
    description = "explicit user-flagged words, phrases and framing patterns with source-backed operations"
    NEEDS = set()
    BUILD_FREE = True
    fire_z = 0.0

    def score(self, text, ctx):
        findings = []
        for entry in self.data.get("entries", []):
            for pattern in entry.get("patterns", []):
                matches = list(re.finditer(pattern, text, flags=re.I | re.M))
                if not matches:
                    continue
                findings.append({
                    "key": entry["id"],
                    "z": float(len(matches)),
                    "direction": "too_high",
                    "uses": len(matches),
                    "spans": [m.group(0) for m in matches],
                    "operation": entry["operation"],
                    "scope": entry.get("scope", "academic"),
                    "source": entry["source"],
                    "reason": entry["reason"],
                    "examples_required": bool(entry.get("examples_required", True)),
                })
                break
        return {"distance": float(sum(f["uses"] for f in findings)), "findings": findings}

    def target_for(self, finding, text, ctx):
        return {
            "artifact": self.name,
            "key": finding["key"],
            "direction": "too_high",
            "priority": 10.0,
            "text": ("user correction %s: %s. Required operation: %s. Source: %s. "
                     "Retrieve complete contextual pre-2023 examples before editing; preserve the scientific content."
                     % (finding["key"], finding["reason"], finding["operation"], finding["source"])),
            "before": finding.get("spans"),
            "after": [],
            "examples_required": finding.get("examples_required", True),
        }

    def met(self, target, old_text, new_text, ctx):
        old = {f["key"]: f["uses"] for f in self.score(old_text, ctx)["findings"]}
        new = {f["key"]: f["uses"] for f in self.score(new_text, ctx)["findings"]}
        return new.get(target["key"], 0) < old.get(target["key"], 0)
