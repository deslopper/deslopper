"""Durable, append-only project-wide call and cost ledger.

Every actor, critic, reviewer and repair model call appends one record at call
completion, before the next call is made. The file is JSON Lines and each append is
flushed and fsynced, so a process that dies between calls still keeps every record
already written: spend is never erased by a crash. The ledger is only ever appended
to, never rewritten, so a record cannot be lost by an in-place edit either.

A record must carry the fields that make spend auditable: model, purpose (actor,
factual, clarity, style, closure, repair, reviewer), paragraph_id, round and outcome.
Token and cost fields are optional because a failed call may have none, but a failed
call is still recorded so attempts and partial spend are visible.
"""
import json
import os
import threading
import time

REQUIRED = ("model", "purpose", "paragraph_id", "round", "outcome")
PURPOSES = {
    "actor", "factual", "clarity", "style", "closure", "reviewer", "repair", "other",
    "paragraph_plan", "paragraph_plan_repair",
    "factual_review_1", "factual_review_2",
    "closure_review_1", "closure_review_2",
    "comparative_review_1", "comparative_review_2",
    "applicability_review_1", "applicability_review_2",
    "editorial_plan",
    "coarse_to_fine_argument_structure", "coarse_to_fine_grounded_clarification",
    "coarse_to_fine_discourse_flow", "coarse_to_fine_sentence_construction",
    "coarse_to_fine_word_choice",
}


class CallLedger:
    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()

    def append(self, record):
        """Append one validated record durably. Returns the stored record."""
        if not isinstance(record, dict):
            raise ValueError("call ledger record must be a dict")
        missing = [k for k in REQUIRED if k not in record or record[k] in (None, "")]
        if missing:
            raise ValueError("call ledger record missing required fields: %s" % ", ".join(missing))
        if record["purpose"] not in PURPOSES:
            raise ValueError("unknown call purpose: %r" % record["purpose"])
        stored = dict(record)
        stored.setdefault("utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        line = json.dumps(stored, ensure_ascii=False)
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        # Append, flush and fsync so the record survives a crash before the next call.
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        return stored

    def read_all(self):
        if not os.path.exists(self.path):
            return []
        rows = []
        with open(self.path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def total_cost(self):
        rows = self.read_all()
        priced = [float(r["cost_usd"]) for r in rows if r.get("cost_usd") is not None]
        return round(sum(priced), 6) if len(priced) == len(rows) else None

    def summary(self):
        rows = self.read_all()
        by_purpose = {}
        tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
        for r in rows:
            by_purpose[r["purpose"]] = by_purpose.get(r["purpose"], 0) + 1
            tokens["input"] += int(r.get("input_tokens", 0) or 0)
            tokens["output"] += int(r.get("output_tokens", 0) or 0)
            tokens["cache_read"] += int(r.get("cache_read_tokens", 0) or 0)
            tokens["cache_write"] += int(r.get("cache_write_tokens", 0) or 0)
        priced = [float(r["cost_usd"]) for r in rows if r.get("cost_usd") is not None]
        return {"calls": len(rows), "by_purpose": by_purpose,
                "total_cost_usd": round(sum(priced), 6) if len(priced) == len(rows) else None,
                "priced_calls": len(priced), "unpriced_calls": len(rows) - len(priced),
                "tokens": tokens}


def record_call(call_ledger, *, model, purpose, paragraph_id, round, outcome, usage=None,
                cost_usd=None):
    """Append a call record if a ledger is configured; a no-op when ledger is None.

    ``usage`` may carry input_tokens, output_tokens, cache_read_tokens and
    cache_write_tokens from the provider; missing values default to zero.
    """
    if call_ledger is None:
        return None
    usage = usage or {}
    record = {"model": model, "purpose": purpose, "paragraph_id": paragraph_id,
              "round": round, "outcome": outcome,
              "input_tokens": usage.get("input_tokens", 0),
              "output_tokens": usage.get("output_tokens", 0),
              "cache_read_tokens": usage.get("cache_read_tokens", 0),
              "cache_write_tokens": usage.get("cache_write_tokens", 0)}
    for extra in ("input_tokens_reported", "input_tokens_estimated", "input_tokens_flag"):
        if extra in usage:
            record[extra] = usage[extra]
    if cost_usd is not None:
        record["cost_usd"] = cost_usd
    return call_ledger.append(record)
