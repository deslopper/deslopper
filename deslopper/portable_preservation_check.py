"""Portable command-line preservation check. Standard library only; uses the shared contract.

  python3 portable_preservation_check.py ORIGINAL.txt EDITED.txt [--operation replace_span]
  python3 portable_preservation_check.py ORIGINAL.txt EDITED.txt --operation delete_sentence --deleted DELETED.txt

Prints the contract result as JSON. Exit status: 0 accept, 1 reject (exact-check veto), 2 usage
error, 3 author review (entailment warning). Exit 3 can occur only with --meaning, which loads the
cached meaning models through meaning_backend.live_backends(); without cached models every meaning
value is null (unavailable) and never changes the exact-check decision. Codes 0, 1 and 2 are
unchanged from v5.
The word lists come only from rules/; this file adds none.
"""
import argparse
import json
import os
import sys

from . import preservation_contract as pc  # noqa: E402


def _read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_bytes(path):
    with open(path, "rb") as f:
        return f.read()



def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("original")
    ap.add_argument("edited")
    ap.add_argument("--operation", default="replace_span")
    ap.add_argument("--deleted")
    ap.add_argument("--meaning", action="store_true",
                    help="add entailment and embedding values from cached local models (optional)")
    a = ap.parse_args(argv)
    read = _read_text  # noqa: E731
    try:
        backends = None
        if a.meaning:
            from . import meaning_backend
            backends = meaning_backend.live_backends()
        r = pc.check(read(a.original), read(a.edited), a.operation,
                     deleted_text=read(a.deleted) if a.deleted else None, backends=backends)
    except ValueError as e:
        print(json.dumps({"error": str(e)}))
        return 2
    print(json.dumps(r, indent=1, ensure_ascii=False))
    if r["decision"] != "accept":
        return 1
    return 3 if r.get("status") == "author_review" else 0


if __name__ == "__main__":
    sys.exit(main())
