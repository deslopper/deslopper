"""Bounded full-mode pipeline (the shipped default).

For every prose paragraph of the complete paper it runs, in order and exactly once:

1. Whole-paper full-suite analysis (done by the caller). Every finding keeps its stable ID.
2. One editorial planning call. The planner sees the complete paper, the paragraph, its
   neighbours, every finding grouped by editorial layer and role-matched pre-2023 human
   candidates. It merges correlated findings into concrete editorial targets, records
   no-edit reasons, lists protected content and selects at least three references.
3. Three independent actor calls, run concurrently. Each receives the complete paper,
   the paragraph, the validated plan, the selected human examples and the complete
   evidence packet with every stable finding ID, plus the minimal-realization ordering.
4. A deterministic preservation check and two independent factual reviews per
   candidate. A candidate with a verified error gets targeted clause-level repair. Repair
   stops as soon as a repair attempt makes no progress, and the candidate is returned
   as failed with the exact reason.
5. One remeasurement per surviving candidate. Every finding ID receives a recorded
   disposition: resolved, reviewed_no_edit with its reason, or remaining.
6. Output of every safe rewrite (passed the deterministic check and both factual reviews),
   ordered by measured distance to the pre-2023 human reference, closest first; the first
   is the default in the assembled document. The source is kept only when none is safe.

No step repeats until findings reach zero. A user spend or time limit ends the run with
an explicitly incomplete result. Progress lines are printed for every step.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import sys
import threading
import time

from deslopper import example_retrieval as examples
from deslopper import paragraph_loop as pl
from deslopper import preservation_contract
from deslopper.call_ledger import CallLedger, record_call
from deslopper.candidate_selector import word_change_fraction  # noqa: F401

from . import analysis as an

N_CANDIDATES = 3
MIN_PROSE_WORDS = 30
AGGREGATE_SOURCES = {"engine_dims", "function_word_delta"}
ORDER = ["lexical", "rhythm", "subject", "discourse", "clarification", "argument"]
ORDER_NOTE = ("After protecting the scientific contract, act first on lexical and phrase "
              "realization and sentence construction, then subject flow, discourse, grounded "
              "clarification, and paragraph architecture.")
ORDERING_EVIDENCE = ("minimal-realization order; one actor call per candidate with every finding")
LAYER = {"sentence_roles": "L2_roles", "academic_discourse": "L2_discourse",
         "rst_discourse": "L4_rst", "discourse_relations": "L4_pdtb",
         "sentence_rules": "L5_sentence", "openers": "L5_openers",
         "sentence_mood": "L5_mood", "punctuation": "L5_punct", "structure": "L3_structure",
         "tfidf_keyness": "L6_tfidf", "human_ngram": "L6_ngram", "collocations": "L6_colloc",
         "era_lexicon": "L6_era", "vocabulary_contrast": "L6_vocab",
         "word_lists": "L6_wordlists", "pos_templates": "L6_pos",
         "user_corrections": "L6_usercorr", "engine_dims": "L7_engine",
         "function_word_delta": "L7_funcword", "quick_scan": "L7_quickscan",
         "self_sabotage": "L1_selfsabotage"}
MOVES = ["context", "gap", "problem", "definition", "method", "result", "evidence",
         "qualification", "implication", "limitation", "contribution"]
FACTUAL_PASS = {"pass", "accurate", "accept", "approve", "approved", "preserved",
                "meaning_preserved"}
NEG = re.compile(r"\b(no|not|never|cannot|can't|without|neither|nor|none|non)\b", re.I)


class LimitReached(RuntimeError):
    """Raised when the user-set spend or time limit is reached."""


def _sha(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


DASH_FORMS = ("\u2014", "\u2013", r"\s-\s")
VERIFY_VERSION = 4
SELECT_VERSION = 6


def _dash_counts(text):
    return [len(re.findall(form, text)) if form.startswith("\\") else text.count(form)
            for form in DASH_FORMS]


_NUM = re.compile(r"\d+(?:\.\d+)?%?")
_CITE = re.compile(r"\[[^\[\]]*\d[^\[\]]*\]|\([A-Z][^()]*\d{4}[a-z]?\)")


_RANGE = re.compile(r"(?<=[0-9%])\s*[\u2013\u2014]\s*(?=[A-Za-z]?[0-9])|(?<=[A-Za-z][0-9])\s*[\u2013\u2014]\s*(?=[A-Za-z]?[0-9])")
_TIGHT_WORD_DASH = re.compile(r"(?<=[A-Za-z])[\u2013\u2014](?=[A-Za-z])")
_OTHER_DASH = re.compile(r"\s*[\u2013\u2014]\s*|\s+-\s+")


def normalize_dashes(text):
    """Remove every em dash, en dash and spaced hyphen without touching numbers.

    Ranges such as 0.80\u20130.92 or T2\u2013T4 become "0.80 to 0.92" and "T2 to T4"; a dash
    joining two words becomes a hyphen; any other dash becomes a comma. Returns the new
    text and the list of conversions made."""
    conversions = []

    def record(kind, rep):
        def sub(m):
            conversions.append({"kind": kind, "from": m.group(0), "to": rep})
            return rep
        return sub
    def bracket(m):  # numeric citation lists keep an ASCII hyphen for ranges, e.g. [8,17-19,23]
        inner = re.sub(r"(?<=\d)\s*[\u2013\u2014]\s*(?=\d)", record("citation_range", "-"), m.group(0))
        return re.sub(r"(?<=\d) to (?=\d)", "-", inner)
    out = re.sub(r"\[[\d\s,;\u2013\u2014to]+\]", bracket, text)
    out = _RANGE.sub(record("range", " to "), out)
    out = _TIGHT_WORD_DASH.sub(record("compound", "-"), out)
    out = _OTHER_DASH.sub(record("clause", ", "), out)
    out = re.sub(r",\s*,", ",", out)
    return out, conversions


def hard_check(source, candidate):
    """Deterministic gate: no source number may be lost and no dash
    may be added; citations are also required verbatim. Semantic changes (negation,
    modality, causality, agency, function words) are judged by the two factual reviewers."""
    from collections import Counter
    problems = []
    lost = Counter(_NUM.findall(source)) - Counter(_NUM.findall(candidate))
    if lost:
        problems.append({"category": "numbers", "kind": "source number missing", "missing": dict(lost)})
    norm = lambda c: re.sub(r"\s+", "", c)
    source_cites = _CITE.findall(normalize_dashes(source)[0])
    lost_c = Counter(norm(c) for c in source_cites) - Counter(norm(c) for c in _CITE.findall(candidate))
    if lost_c:
        problems.append({"category": "citations", "kind": "source citation missing", "missing": dict(lost_c)})
    if not _dash_free(candidate):
        problems.append({"category": "dash_policy", "kind": "em dash, en dash or spaced hyphen present"})
    return {"decision": "accept" if not problems else "reject", "problems": problems}


def _dash_free(text):
    return not any(_dash_counts(text))


def _dash_ok(source, candidate):
    """A rewrite may not add an em dash, en dash or spaced dash beyond those in the source
    (sources often carry an en dash in a numeric range or citation that must be preserved)."""
    return all(c <= s for c, s in zip(_dash_counts(candidate), _dash_counts(source)))


def _save(path, value):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(value, fh, ensure_ascii=False, indent=1, default=sorted)
    os.replace(tmp, path)


def parse_json(raw):
    """Parse an actor/planner/reviewer reply; tolerant of surrounding prose and code fences."""
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(raw or "").strip(), flags=re.S)
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    q = re.search(r'"text"\s*:\s*"((?:\\.|[^"\\])*)"', s, re.S)
    if q:
        try:
            return {"text": json.loads('"' + q.group(1) + '"'), "changes": [],
                    "parse_recovered": True}
        except Exception:
            pass
    return {}


MIN_PLAUSIBLE_RATIO = 0.25  # reported input tokens below 25% of the character estimate are implausible


def _account_tokens(provider, prompt, response):
    """Guard against providers that under-report input tokens.

    When reported input tokens are below a quarter of a character-based estimate (about
    four characters per token), record both values, flag the call, and price it with the
    larger value so spend reports and --max-usd are not undercounted."""
    usage = dict(response.get("usage") or {})
    reported = int(usage.get("input_tokens") or 0)
    estimated = max(1, len(prompt) // 4)
    if reported < MIN_PLAUSIBLE_RATIO * estimated:
        usage["input_tokens_reported"] = reported
        usage["input_tokens_estimated"] = estimated
        usage["input_tokens_flag"] = "provider reported implausibly few input tokens; estimate used"
        usage["input_tokens"] = estimated
        response = dict(response, usage=usage)
        price = getattr(provider, "_cost", None)
        if callable(price) and getattr(provider, "rates", None):
            priced = price({k: v for k, v in usage.items() if k in ("input_tokens", "output_tokens",
                                                                    "cache_read_tokens", "cache_write_tokens")})
            if priced is not None:
                response["cost_usd"] = priced
    return response


class Run:
    """Shared run state: call ledger, spend/time limits and progress output."""

    def __init__(self, out_dir, max_usd=None, max_minutes=None, stream=None):
        self.out_dir = out_dir
        self.ledger = CallLedger(os.path.join(out_dir, "call_ledger.jsonl"))
        self.max_usd = max_usd
        self.deadline = time.time() + max_minutes * 60 if max_minutes else None
        self.stream = stream if stream is not None else sys.stderr
        self.started = time.time()
        self.lock = threading.Lock()
        self.calls = 0
        self.spend = 0.0
        self.unpriced = 0
        self.limit_reason = None
        for row in self.ledger.read_all():  # resumed runs count prior spend
            self.calls += 1
            if row.get("cost_usd") is None:
                if row.get("outcome") == "returned":
                    self.unpriced += 1
            else:
                self.spend += float(row["cost_usd"])

    def progress(self, paragraph, candidate, step, status):
        row = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "elapsed_s": round(time.time() - self.started), "paragraph": paragraph,
               "candidate": candidate, "step": step, "calls": self.calls,
               "spend_usd": round(self.spend, 4), "status": status}
        with self.lock:
            line = "[deslop %s +%ss] paragraph %s candidate %s | %s | %s | calls %d | spend USD %.4f%s" % (
                row["utc"], row["elapsed_s"], paragraph, candidate if candidate is not None else "-",
                step, status, self.calls, self.spend,
                " (+%d unpriced)" % self.unpriced if self.unpriced else "")
            print(line, file=self.stream, flush=True)
            with open(os.path.join(self.out_dir, "progress.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")

    def check_limits(self):
        if self.limit_reason:
            raise LimitReached(self.limit_reason)
        if self.max_usd is not None and self.spend >= self.max_usd:
            self.limit_reason = "spend limit USD %.2f reached (spent USD %.4f)" % (self.max_usd, self.spend)
        elif self.deadline is not None and time.time() >= self.deadline:
            self.limit_reason = "time limit reached after %d s" % round(time.time() - self.started)
        if self.limit_reason:
            raise LimitReached(self.limit_reason)

    def call(self, provider, prompt, purpose, paragraph_id, round_index, seed):
        """One provider call with bounded transient retries; raises LimitReached."""
        transient = ("throttl", "too many requests", "service unavailable", "timeout",
                     "timed out", "connection", "modelnotready", "internalserver",
                     "temporarily unavailable")
        for attempt in range(3):
            self.check_limits()
            try:
                response = provider.complete(prompt, variant_index=round_index, seed=seed + attempt)
            except Exception as exc:
                message = "%s: %s" % (type(exc).__name__, exc)
                retry = any(t in message.lower() for t in transient)
                record_call(self.ledger, model=provider.model_id(), purpose=purpose,
                            paragraph_id=paragraph_id, round=round_index,
                            outcome="provider_error_retryable" if retry else "provider_error")
                with self.lock:
                    self.calls += 1
                self.progress(paragraph_id, None, purpose,
                              "provider error (%s): %s" % ("retrying" if retry and attempt < 2 else "giving up",
                                                           message[:300]))
                if not retry or attempt == 2:
                    return None, message
                time.sleep(2 ** attempt)
                continue
            if isinstance(response, dict) and "text" in response:
                response = _account_tokens(provider, prompt, response)
            cost = response.get("cost_usd") if isinstance(response, dict) else None
            record_call(self.ledger, model=provider.model_id(), purpose=purpose,
                        paragraph_id=paragraph_id, round=round_index,
                        outcome="returned" if isinstance(response, dict) and "text" in response
                        else "invalid_provider_response",
                        usage=(response or {}).get("usage"), cost_usd=cost)
            with self.lock:
                self.calls += 1
                if cost is None and isinstance(response, dict) and "text" in response:
                    self.unpriced += 1
                elif cost is not None:
                    self.spend += float(cost)
            if not isinstance(response, dict) or "text" not in response:
                return None, "provider returned no text field"
            return response["text"], None
        return None, "retries exhausted"


def layer_findings(rows, aggregate_examples=12):
    """Group every finding by editorial layer. Every stable ID is listed."""
    by = defaultdict(list)
    for r in rows:
        by[LAYER.get(r.get("source", "?"), "L0_" + str(r.get("source", "?")))].append(r)
    out = {}
    for lay, items in sorted(by.items()):
        aggregate = all(r.get("source") in AGGREGATE_SOURCES for r in items)
        shown = (sorted(items, key=lambda r: -float(r.get("evidence_strength") or 0))[:aggregate_examples]
                 if aggregate else items)
        out[lay] = {
            "n": len(items), "aggregate_corroboration_only": aggregate,
            "ids": [r["id"] for r in items],
            "items": [{"id": r["id"], "text": str(r.get("text") or r.get("term") or r.get("key") or "")[:160]}
                      for r in shown],
        }
    return out


def _plan_prompt(document, paragraph, neighbours, layers, ref_cands):
    schema = ("Return ONLY a JSON object with keys: section_role (string), section_role_evidence (string), "
              "proposition_inventory (list of {proposition, support_span} where support_span is a VERBATIM quote from the paper), "
              "current_move_sequence (list of moves from [%s]), reference_move_sequences (list of {canonical, moves, transferable_construction}), "
              "selected_move_sequence (list of moves), selected_move_reason (string), "
              "cold_reader_audit (list of {item, kind in [abbreviation,symbol,nonstandard_term,relationship], reader_problem}), "
              "clarification_targets (list of {text, paper_quote, reader_problem} or the string 'none' only with cold_reader_audit showing why), "
              "lexical_targets (list of {family in [tfidf,ngram,collocation,opener,position,era,vocab], item, action, finding_ids}), "
              "discourse_sentence_targets (list of {kind, detail, finding_ids}), "
              "protected_content (list of EVERY number, math symbol, method/dataset name, citation, and negation in the source paragraph), "
              "selected_references (list of >=3 distinct canonical ids chosen from the candidates), "
              "no_edit (list of {family, reason, finding_ids}), cross_paragraph_consistency (list of strings)." % ", ".join(MOVES))
    fblock = "\n".join("%s (n=%d%s): ids=%s items=%s" % (
        lay, v["n"], ", aggregate corroboration only" if v["aggregate_corroboration_only"] else "",
        json.dumps(v["ids"]), json.dumps(v["items"], ensure_ascii=False)) for lay, v in layers.items())
    rblock = "\n".join("cand %s [%s %s]: %s" % (r["canonical"], r.get("field"), r.get("era"), r["text"][:600])
                       for r in ref_cands)
    return ("You are planning a faithful, human-like academic rewrite of ONE paragraph. Do not rewrite now; produce a plan.\n"
            + schema + "\nRules: support_span and paper_quote must be copied verbatim from the paper. current_move_sequence "
            "uses rhetorical move labels, never sentence words. cold_reader_audit must list every abbreviation, symbol and "
            "nonstandard term in THIS paragraph and say if it needs a gloss; 'none' clarification is allowed only when the audit "
            "shows each is standard or defined. protected_content must include EVERY number, symbol, dataset/method name, citation "
            "and negation in the source. Merge correlated findings into one target and list their finding_ids. Aggregate "
            "measurements corroborate a concrete target and never command a standalone edit. selected_references must be >=3 "
            "distinct canonical ids from the candidates, role-compatible.\n"
            "<COMPLETE_PAPER>\n" + document + "\n</COMPLETE_PAPER>\n"
            "TARGET PARAGRAPH:\n" + paragraph + "\nNEIGHBORS:\n" + neighbours + "\n"
            "SUITE FINDINGS BY HIERARCHY:\n" + fblock + "\nML REFERENCE CANDIDATES (choose >=3 distinct canonical):\n"
            + rblock + "\n")


def _deterministic_protected(paragraph):
    nums = set(re.findall(r"\b\d[\d.,]*%?\b", paragraph))
    negs = set(m.group(0) for m in NEG.finditer(paragraph))
    spans = [span for _k, span in preservation_contract.protected_spans(
        paragraph, preservation_contract.load_rules())]
    return sorted(nums | negs | set(spans))


def _actor_prompts(document, source, plan, refs, packet, index):
    variant = "minimal_realization" if index == 0 else "minimal_realization_rep%d" % (index + 1)
    note = ORDER_NOTE if index == 0 else "Independent realization %d. %s" % (index + 1, ORDER_NOTE)
    prefix = (
        "Academic ML paragraph rewrite. Preserve every scientific claim, number, name, citation, qualifier, negation, scope, attribution, equation, technical term, and result direction. "
        "Use the complete Deslopper evidence below. Every evidence family is available; the portfolio variant changes only the order of editorial attention. "
        "A finding may justify no edit when it is technical, context-appropriate, aggregate-only, or a false positive. Do not use detector concepts. Do not use em dashes, en dashes, or spaced dashes.\n\n"
        "WHOLE PAPER:\n" + document + "\n\n"
        "SOURCE PARAGRAPH:\n" + source + "\n\n"
        "VALIDATED PARAGRAPH PLAN:\n" + json.dumps(plan, ensure_ascii=False) + "\n\n"
        "ROLE-MATCHED PRE-2023 HUMAN EXAMPLES:\n" + json.dumps(refs, ensure_ascii=False) + "\n\n"
        "COMPLETE FULL-SUITE EVIDENCE PACKET:\n" + json.dumps(packet, ensure_ascii=False))
    variable = (
        "\n\nPORTFOLIO VARIANT: " + variant + "\n"
        "EDITORIAL ORDER: " + " -> ".join(ORDER) + "\n" + note + "\n"
        "Process every layer in the stated order, then perform a complete all-layer audit before returning the paragraph. Every stable finding ID and its evidence remain available throughout. Correlated findings may be merged into one editorial target, but none may be silently dropped. Aggregate measurements corroborate a concrete edit target and never command a standalone edit. Preserve a sound argument structure, but change it when the complete evidence and human examples show a reader-benefit defect. Add only whole-paper-supported clarification. "
        "Return JSON only: {\"text\":\"complete rewritten paragraph\",\"changes\":[\"concise descriptions\"],\"no_edit_layers\":[\"layer and evidence-backed reason\"]}.")
    return prefix + variable, variant


FACTUAL_SCOPE = (
    "\n\nREVIEW SCOPE: reject only changed facts, numbers, equations, scope, technical mechanism, "
    "attribution, conditions, quantifiers, negation, citations, causal claims or result direction, "
    "and additions not supported by the complete paper. Do not reject harmless function-word "
    "changes, paraphrase or paper-supported explanation. For each error give the exact candidate "
    "clause and the correction. Return JSON only: {\"decision\":\"accurate|inaccurate\",\"errors\":"
    "[{\"clause\":\"exact candidate clause\",\"problem\":\"what is wrong\",\"fix\":\"paper-supported correction\"}],"
    "\"grounded_additions\":[],\"evidence\":[]}")
SECOND_FOCUS = ("\n\nINDEPENDENT SECOND REVIEW: focus on sign, scope, quantifiers, conditions, "
                "attribution, causal direction, equations, numbers and result direction. Do not rely "
                "on another reviewer's judgment.")


def _factual_pass(value):
    if not isinstance(value, dict):
        return False
    return str(value.get("decision", "")).strip().lower() in FACTUAL_PASS


def _failure_signature(gate, reviews):
    sig = set()
    for p in gate.get("problems", []):
        sig.add("gate:" + json.dumps(p, sort_keys=True, default=str)[:300])
    for i, r in enumerate(reviews):
        if not _factual_pass(r):
            errs = r.get("errors") if isinstance(r, dict) else None
            if not errs:
                sig.add("review%d:%s" % (i + 1, str((r or {}).get("error") or (r or {}).get("decision"))))
            for e in errs or []:
                clause = e.get("clause") if isinstance(e, dict) else e
                sig.add("review%d:%s" % (i + 1, str(clause)[:200]))
    return sig


def _tokens(value):
    """Preservation problems report tokens as {token: count} or as a list."""
    if isinstance(value, dict):
        out = []
        for token, count in value.items():
            try:
                n = int(count)
            except (TypeError, ValueError):
                n = 1
            out.extend([str(token)] * max(1, n))
        return out
    if isinstance(value, (list, tuple, set)):
        return [str(x) for x in value]
    return [str(value)] if value else []


def _repair_prompt(document, source, candidate, gate, reviews):
    missing, added = [], []
    for problem in gate.get("problems", []):
        missing.extend(_tokens(problem.get("missing")))
        added.extend(_tokens(problem.get("added")))
    errors = []
    for i, r in enumerate(reviews):
        if not _factual_pass(r):
            errors.append({"reviewer": i + 1, "errors": (r or {}).get("errors") or [(r or {}).get("error") or "review failed"]})
    return ("Repair one academic paragraph with targeted clause-level edits only. Change only the clauses "
            "named in the verified errors and the tokens listed below; keep every other sentence exactly as it is, "
            "so the warranted style edits survive. The complete paper is the factual authority.\n"
            "REQUIRED EXACT SURFACE TOKENS THAT MUST APPEAR (with repeated counts): %s\n"
            "ADDED TOKENS TO REMOVE OR RESTORE TO SOURCE FORM: %s\n"
            "Do not use em dashes, en dashes or spaced dashes.\n"
            "Return JSON only: {\"text\":\"complete repaired paragraph\",\"repairs\":[\"clause changed and why\"]}\n\n"
            "COMPLETE PAPER:\n%s\n\nSOURCE PARAGRAPH:\n%s\n\nCANDIDATE:\n%s\n\nPRESERVATION PROBLEMS:\n%s\n\nVERIFIED REVIEW ERRORS:\n%s\n"
            % (", ".join(missing) or "none", ", ".join(added) or "none", document, source, candidate,
               json.dumps(gate.get("problems", []), ensure_ascii=False, default=str),
               json.dumps(errors, ensure_ascii=False, default=str)))


def _is_prose(paragraph):
    words = paragraph.split()
    if len(words) < MIN_PROSE_WORDS:
        return False
    if paragraph.lstrip().startswith(("#", "|", "\\begin", "$$", "```")):
        return False
    letters = sum(c.isalpha() for c in paragraph)
    return letters >= 0.6 * max(1, len(paragraph.replace(" ", "")))


class Pipeline:
    def __init__(self, document, analysis, actor, reviewers, planner, run, reference_corpus,
                 analyzer_kit, section=None, historical=None, repair_provider=None,
                 max_repairs=3):
        if len(reviewers) != 2:
            raise ValueError("two independent factual reviewers are required")
        self.document = document
        self.analysis = analysis
        self.actor = actor
        self.reviewers = reviewers
        self.planner = planner
        self.repair_provider = repair_provider or reviewers[0]
        self.run = run
        self.kit = analyzer_kit
        self.section = section
        self.historical = historical or {}
        self.max_repairs = max_repairs
        self.paper_id = analysis["paper_id"]
        self.paragraphs = analysis["paragraphs"]
        self.corpus = examples.ExampleCorpus.load(reference_corpus)
        self.analyzer_lock = threading.Lock()
        self.ckpt = os.path.join(run.out_dir, "checkpoints")
        os.makedirs(self.ckpt, exist_ok=True)

    # ----- references -----
    def _ref_candidates(self, paragraph):
        terms = set(re.findall(r"[a-z0-9]+", paragraph.lower()))
        n = len(paragraph.split())

        def probe(text):
            tt = set(re.findall(r"[a-z0-9]+", text.lower()))
            topic = len(terms & tt) / max(1, len(terms | tt))
            size = 0.1 if 0.5 * n <= len(text.split()) <= 2 * n else 0.0
            return topic + size
        rows = self.corpus.retrieve(field=None, probe=probe, k_papers=8, per_paper=1)
        if not examples.is_sufficient(rows, k_papers=3):
            rows = self.corpus.retrieve(field=None, k_papers=8, per_paper=1)
        return [{"canonical": str(r["doc_id"]), "doc_id": r["doc_id"], "field": r.get("field"),
                 "era": r.get("era"), "text": r["text"]} for r in rows]

    # ----- one paragraph -----
    def paragraph(self, pi):
        source = self.paragraphs[pi]
        final_path = os.path.join(self.ckpt, "p%04d.final.json" % pi)
        if os.path.exists(final_path):
            with open(final_path, encoding="utf-8") as fh:
                saved = json.load(fh)
            if (saved.get("original_sha256") == _sha(source) and saved.get("verify_version") == VERIFY_VERSION
                    and saved.get("select_version") == SELECT_VERSION
                    and not str(saved.get("status")).startswith("incomplete")):
                saved["resumed"] = True
                self.run.progress(pi, None, "resume", "reused completed paragraph")
                return saved
        rows = [dict(f) for f in self.analysis["findings"] if f.get("paragraph") == pi]
        base = {"paragraph": pi, "original_sha256": _sha(source), "verify_version": VERIFY_VERSION,
                "select_version": SELECT_VERSION,
                "n_findings": len(rows),
                "finding_ids": [r["id"] for r in rows], "resumed": False}
        actionable = {r["id"] for r in rows if r.get("source") not in AGGREGATE_SOURCES}
        if not _is_prose(source) or not actionable:
            report = dict(base, status="kept_not_prose" if not _is_prose(source) else "kept_no_actionable_findings",
                          final_text=source, final_sha256=_sha(source), final_source="source",
                          dispositions={r["id"]: {"status": "reviewed_no_edit",
                                                  "reason": "paragraph is not rewritable prose" if not _is_prose(source)
                                                  else "aggregate corroboration only"} for r in rows},
                          candidates=[])
            self.run.progress(pi, None, "skip", report["status"])
            _save(final_path, report)
            return report
        pid = "%s:p%d" % (self.paper_id, pi)
        try:
            plan, refs = self._plan(pi, source, rows, pid)
        except _Incomplete as exc:
            report = dict(base, status="incomplete_plan", error=str(exc), final_text=source,
                          final_sha256=_sha(source), final_source="source_incomplete", candidates=[])
            _save(final_path, report)
            return report
        layers = layer_findings(rows)
        packet = {"role": plan.get("section_role"), "proposition_inventory": plan.get("proposition_inventory"),
                  "selected_move_sequence": plan.get("selected_move_sequence"),
                  "clarification_targets": plan.get("clarification_targets"),
                  "suite_findings_by_family": _family_counts(rows),
                  "findings_by_layer": layers, "merged_raw_ids": [r["id"] for r in rows],
                  "protected_content": plan.get("protected_content"),
                  "no_edit_policy": "aggregate/function-word/technical-term families reviewed; edit only convergent, reader-affecting targets"}
        with ThreadPoolExecutor(max_workers=N_CANDIDATES, thread_name_prefix="deslop-cand") as pool:
            futures = [pool.submit(self._candidate, pi, source, plan, refs, packet, rows, ci)
                       for ci in range(N_CANDIDATES)]
            cands = [f.result() for f in futures]
        for h_index, text in enumerate(self.historical.get(pi, [])):
            cands.append(self._historical(pi, source, rows, text, h_index))
        incomplete = [c for c in cands if c["status"] == "incomplete"]
        chosen, selection = self._select(pi, source, rows, cands, refs, pid)
        status = ("rewritten" if chosen != "source" else
                  ("incomplete_candidates" if incomplete and not any(c["status"] == "safe" for c in cands)
                   else "source_fallback_no_better_safe_candidate"))
        winner = next((c for c in cands if c["origin"] == chosen), None)
        final_text = winner["text"] if winner else source
        dispositions = winner["dispositions"] if winner else {
            r["id"]: {"status": "remaining", "reason": "source kept"} for r in rows}
        report = dict(base, status=status, final_text=final_text, final_sha256=_sha(final_text),
                      final_source=chosen, selection=selection, plan=plan,
                      selected_reference_ids=[r["canonical"] for r in refs], dispositions=dispositions,
                      safe_rewrites=[{"origin": x["origin"], "human_reference_distance": x["human_reference_distance"],
                                      "text": next(c["text"] for c in cands if c["origin"] == x["origin"])}
                                     for x in selection["safe_rewrites_ordered"]],
                      disposition_counts=dict(_count(dispositions)), candidates=cands,
                      ordering=ORDER, ordering_evidence=ORDERING_EVIDENCE)
        self.run.progress(pi, None, "select", "%s (%s)" % (status, chosen))
        _save(final_path, report)
        return report

    def _plan(self, pi, source, rows, pid):
        path = os.path.join(self.ckpt, "p%04d.plan.json" % pi)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                saved = json.load(fh)
            if saved.get("source_sha256") == _sha(source):
                return saved["plan"], saved["refs"]
        self.run.progress(pi, None, "plan", "editorial planning call")
        cands = self._ref_candidates(source)
        neighbours = "\n".join("[p%d] %s" % (j, self.paragraphs[j][:500]) for j in (pi - 1, pi + 1)
                               if 0 <= j < len(self.paragraphs))
        prompt = _plan_prompt(self.document, source, neighbours, layer_findings(rows), cands)
        last = None
        for attempt in range(2):
            raw, err = self.run.call(self.planner, prompt, "editorial_plan", pid, -1, 7000 + attempt)
            if err:
                raise _Incomplete("planning call failed: %s" % err)
            plan = parse_json(raw)
            if plan.get("section_role") or plan.get("lexical_targets") or plan.get("proposition_inventory"):
                break
            last = "invalid plan JSON"
            plan = None
        if plan is None:
            raise _Incomplete(last or "invalid plan JSON")
        # Deterministic preflight: protected content must include every number, negation and
        # contract span; references must come from three distinct candidate papers.
        prot = list(plan.get("protected_content") or [])
        joined = " ".join(str(x) for x in prot)
        for item in _deterministic_protected(source):
            if item not in joined:
                prot.append(item)
        plan["protected_content"] = prot
        by_canon = {c["canonical"]: c for c in cands}
        chosen = [by_canon[x] for x in (plan.get("selected_references") or []) if x in by_canon]
        seen = {c["canonical"] for c in chosen}
        for c in cands:
            if len(seen) >= 3:
                break
            if c["canonical"] not in seen:
                chosen.append(c)
                seen.add(c["canonical"])
        if len(seen) < 3:
            raise _Incomplete("reference corpus did not yield three distinct pre-2023 papers")
        plan["selected_references"] = [c["canonical"] for c in chosen]
        refs = [{"canonical": c["canonical"], "field": c.get("field"), "era": c.get("era"), "text": c["text"]}
                for c in chosen]
        _save(path, {"source_sha256": _sha(source), "plan": plan, "refs": refs})
        return plan, refs

    def _review(self, pi, ci, source, text, pid, round_index, warnings=None):
        prompt = pl.critic_prompts(self.document, source, source, text, [])["factual"]
        if warnings:
            prompt += ("\n\nAUTOMATED LEXICAL PRESERVATION WARNINGS (word-class counts that changed; many are "
                       "harmless paraphrase; check each and reject only if the meaning changed):\n"
                       + json.dumps(warnings, ensure_ascii=False, default=str)[:6000])
        prompts = [prompt + FACTUAL_SCOPE, prompt + SECOND_FOCUS + FACTUAL_SCOPE]
        out = [None, None]

        def one(k):
            raw, err = self.run.call(self.reviewers[k], prompts[k], "factual_review_%d" % (k + 1),
                                     pid, round_index, 10000 + ci * 100 + round_index * 10 + k)
            value = parse_json(raw) if not err else {}
            if not value or "decision" not in value:
                value = {"decision": "error", "error": err or "invalid reviewer JSON",
                         "raw_response": str(raw or "")[:4000]}
            out[k] = value
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(one, range(2)))
        return out

    def _verify_and_repair(self, pi, ci, source, text, pid, origin):
        """Preservation gate plus two factual reviews; bounded targeted repair."""
        attempts = []
        previous_sig = None
        conversions = []
        for round_index in range(self.max_repairs + 1):
            text, conv = normalize_dashes(text)
            conversions.extend(conv)
            gate = hard_check(source, text)
            contract = preservation_contract.check(source, text)
            warnings = contract.get("problems", [])
            self.run.progress(pi, origin, "review", "round %d: deterministic check %s, %d lexical warnings for reviewers, factual reviews running" % (
                round_index, gate.get("decision"), len(warnings)))
            reviews = self._review(pi, ci, source, text, pid, round_index, warnings)
            ok = gate.get("decision") == "accept" and all(_factual_pass(r) for r in reviews)
            sig = _failure_signature(gate, reviews)
            attempts.append({"round": round_index, "text_sha256": _sha(text), "preservation": gate.get("decision"),
                             "preservation_problems": gate.get("problems", []),
                             "lexical_contract_warnings": warnings, "dash_conversions": conv,
                             "reviews": reviews,
                             "passed": ok})
            if ok:
                return text, "safe", None, attempts
            # A failed review call (no parseable verdict) is a provider failure, not a verified error.
            if any(str((r or {}).get("decision")) == "error" for r in reviews) and not gate.get("problems"):
                return text, "incomplete", "factual reviewer returned no verdict: %s" % "; ".join(
                    str(r.get("error")) for r in reviews if str(r.get("decision")) == "error"), attempts
            if previous_sig is not None and sig >= previous_sig:
                return text, "failed", "repair made no progress; remaining errors: %s" % sorted(sig)[:6], attempts
            if round_index == self.max_repairs:
                return text, "failed", "repair limit reached; remaining errors: %s" % sorted(sig)[:6], attempts
            previous_sig = sig
            self.run.progress(pi, origin, "repair", "targeted clause repair %d" % (round_index + 1))
            raw, err = self.run.call(self.repair_provider, _repair_prompt(self.document, source, text, gate, reviews),
                                     "repair", pid, round_index, 30000 + ci * 100 + round_index)
            if err:
                return text, "incomplete", "repair call failed: %s" % err, attempts
            repaired = str(parse_json(raw).get("text") or "").strip()
            if not repaired or repaired == text:
                return text, "failed", "repair returned no change; remaining errors: %s" % sorted(sig)[:6], attempts
            text = repaired
        return text, "failed", "repair limit reached", attempts

    def _remeasure(self, pi, source, text, rows):
        with self.analyzer_lock:
            _a, fresh = an.analyze_paragraph(text, self.document, self.paper_id, pi, *self.kit,
                                             section=self.section)
        fresh_ids = {r["id"] for r in fresh}
        plan_noedit = {}
        dispositions = {}
        for r in rows:
            fid = r["id"]
            if fid not in fresh_ids:
                dispositions[fid] = {"status": "resolved", "reason": "absent on exact remeasurement"}
            elif r.get("source") in AGGREGATE_SOURCES:
                dispositions[fid] = {"status": "reviewed_no_edit",
                                     "reason": "aggregate measurement; corroborating evidence only"}
            elif fid in plan_noedit:
                dispositions[fid] = {"status": "reviewed_no_edit", "reason": plan_noedit[fid]}
            else:
                dispositions[fid] = {"status": "remaining", "reason": "still present on remeasurement"}
        original = {r["id"] for r in rows}
        new = sorted(r["id"] for r in fresh if r["id"] not in original and r.get("source") not in AGGREGATE_SOURCES)
        return dispositions, new, an.human_reference_distance(fresh)

    def _apply_plan_noedit(self, dispositions, plan):
        for item in plan.get("no_edit") or []:
            if not isinstance(item, dict):
                continue
            for fid in item.get("finding_ids") or []:
                if dispositions.get(fid, {}).get("status") == "remaining":
                    dispositions[fid] = {"status": "reviewed_no_edit",
                                         "reason": "planner no-edit: %s" % item.get("reason")}

    def _candidate(self, pi, source, plan, refs, packet, rows, ci):
        origin = "candidate_%d" % (ci + 1)
        path = os.path.join(self.ckpt, "p%04d.c%d.json" % (pi, ci))
        resumed_actor = None
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                saved = json.load(fh)
            if (saved.get("source_sha256") == _sha(source) and saved.get("status") in ("safe", "failed")
                    and saved.get("verify_version") == VERIFY_VERSION):
                self.run.progress(pi, origin, "resume", "reused %s candidate" % saved["status"])
                return saved
            if saved.get("source_sha256") == _sha(source) and saved.get("actor_text"):
                resumed_actor = saved  # verification code changed: re-verify, no new actor call
        pid = "%s:p%d:c%d" % (self.paper_id, pi, ci)
        result = {"origin": origin, "source_sha256": _sha(source), "status": "incomplete",
                  "text": source, "reason": None, "verify_version": VERIFY_VERSION}
        try:
            prompt, variant = _actor_prompts(self.document, source, plan, refs, packet, ci)
            result["variant"] = variant
            result["prompt_sha256"] = _sha(prompt)
            result["shown_finding_ids"] = [r["id"] for r in rows]
            if resumed_actor is not None:
                text = resumed_actor["actor_text"]
                result.update(actor_text=text, changes=resumed_actor.get("changes", []),
                              no_edit_layers=resumed_actor.get("no_edit_layers", []),
                              reverified_from_checkpoint=True)
                self.run.progress(pi, origin, "actor", "reusing checkpointed rewrite; re-verifying")
            else:
                self.run.progress(pi, origin, "actor", "full-arsenal rewrite call")
                raw, err = self.run.call(self.actor, prompt, "actor", pid, 0, 1000 + ci)
                if err:
                    result["reason"] = "actor call failed: %s" % err
                    return self._store(path, result)
                parsed = parse_json(raw)
                text = str(parsed.get("text") or "").strip()
                if not text:
                    result["reason"] = "actor returned no paragraph text"
                    result["raw_sha256"] = _sha(raw)
                    return self._store(path, result)
                result.update(actor_text=text, changes=parsed.get("changes", []),
                              no_edit_layers=parsed.get("no_edit_layers", []))
            text, status, reason, attempts = self._verify_and_repair(pi, ci, source, text, pid, origin)
            result.update(text=text, status=status, reason=reason, verification=attempts)
            if status == "safe":
                self.run.progress(pi, origin, "remeasure", "full-suite remeasurement")
                disp, new, dist = self._remeasure(pi, source, text, rows)
                self._apply_plan_noedit(disp, plan)
                result.update(dispositions=disp, disposition_counts=dict(_count(disp)),
                              new_findings=new, human_reference_distance=dist)
            self.run.progress(pi, origin, "done", "%s%s" % (status, (": " + reason) if reason else ""))
        except LimitReached as exc:
            result["reason"] = str(exc)
        return self._store(path, result)

    def _historical(self, pi, source, rows, text, h_index):
        origin = "historical_%d" % (h_index + 1)
        pid = "%s:p%d:h%d" % (self.paper_id, pi, h_index)
        result = {"origin": origin, "source_sha256": _sha(source), "status": "incomplete", "text": text}
        try:
            text2, status, reason, attempts = self._verify_and_repair(pi, 10 + h_index, source, text, pid, origin)
            result.update(text=text2, status=status, reason=reason, verification=attempts)
            if status == "safe":
                disp, new, dist = self._remeasure(pi, source, text2, rows)
                result.update(dispositions=disp, disposition_counts=dict(_count(disp)),
                              new_findings=new, human_reference_distance=dist)
        except LimitReached as exc:
            result["reason"] = str(exc)
        return result

    def _store(self, path, result):
        if result["status"] in ("safe", "failed"):
            _save(path, result)
        return result

    def _select(self, pi, source, rows, cands, refs, pid):
        """Return every safe rewrite, closest to the pre-2023 human reference first.

        Safe means: passed the deterministic check (numbers, citations, zero dashes) and both
        independent factual reviews, and changed the text. No comparative review is run. The
        first safe rewrite is the default in the assembled document; the source is returned
        only when no candidate is safe.
        """
        src_dist = an.human_reference_distance(rows)
        safe, rejected = [], []
        for c in cands:
            if c["status"] != "safe":
                rejected.append({"origin": c["origin"], "reasons": [
                    "did not pass the deterministic check and both factual reviews: %s" % (c.get("reason") or c["status"])]})
            elif c["text"].strip() == source.strip():
                rejected.append({"origin": c["origin"], "reasons": ["unchanged"]})
            else:
                dist = c.get("human_reference_distance")
                safe.append((float("inf") if dist is None else dist, c["origin"]))
        safe.sort()
        selection = {"pool": ["source"] + [c["origin"] for c in cands], "rejected": rejected,
                     "source_human_reference_distance": src_dist,
                     "rule": "all safe rewrites, ordered by measured distance to the pre-2023 human reference, closest first",
                     "safe_rewrites_ordered": [{"origin": o, "human_reference_distance": d} for d, o in safe]}
        if not safe:
            selection.update(decision="keep_source", reason="no candidate passed the deterministic check and both factual reviews")
            return "source", selection
        selection.update(decision="default_is_closest_safe_rewrite", origin=safe[0][1])
        return safe[0][1], selection


class _Incomplete(RuntimeError):
    pass


def _family_counts(rows):
    counts = defaultdict(int)
    for r in rows:
        counts[str(r.get("source"))] += 1
    return dict(sorted(counts.items()))


def _count(dispositions):
    counts = defaultdict(int)
    for d in dispositions.values():
        counts[d["status"]] += 1
    return counts


def _word_count(text, token):
    return len(re.findall(r"(?<!\w)%s(?!\w)" % re.escape(token), text, re.I))


def _targeted_whole_document_revert(document, paragraphs, reports, gate, whole):
    """Revert only the changed paragraphs implicated by the whole-document gate.

    A paragraph is implicated when it holds more copies of a token the gate reports as
    added, or fewer copies of a token reported as missing, than its source. If reverting
    those does not satisfy the gate, every changed paragraph reverts to source.
    """
    changed = [r for r in reports if r.get("final_text") != paragraphs[r["paragraph"]]]
    added = [t for p in gate.get("problems", []) for t in _tokens(p.get("added"))]
    missing = [t for p in gate.get("problems", []) for t in _tokens(p.get("missing"))]
    implicated = set()
    for r in changed:
        src, new = paragraphs[r["paragraph"]], r["final_text"]
        if any(_word_count(new, t) > _word_count(src, t) for t in added) or \
           any(_word_count(new, t) < _word_count(src, t) for t in missing):
            implicated.add(r["paragraph"])
    def assemble(reverted):
        return "\n\n".join(normalize_dashes(paragraphs[r["paragraph"]])[0] if r["paragraph"] in reverted
                           else r["final_text"] for r in reports)
    attempt = assemble(implicated)
    recheck = hard_check(document, attempt)
    if implicated and recheck.get("decision") == "accept":
        reverted = implicated
        whole["fallback"] = "reverted only the implicated paragraphs %s" % sorted(implicated)
    else:
        reverted = {r["paragraph"] for r in changed}
        attempt = assemble(reverted)
        recheck = hard_check(document, attempt)
        whole["fallback"] = "reverted every changed paragraph"
    whole["fallback_gate"] = recheck.get("decision")
    for r in reports:
        if r["paragraph"] in reverted:
            r["status"] = "reverted_whole_document_gate"
            r["reverted_candidate_text"] = r["final_text"]
            r["final_text"] = normalize_dashes(paragraphs[r["paragraph"]])[0]
            r["final_sha256"] = _sha(r["final_text"])
            r["final_source"] = "source"
    return attempt, whole


def rewrite_document(document, analysis, actor, reviewers, run, reference_corpus, analyzer_kit,
                     planner=None, section=None, historical=None, paragraph_workers=4,
                     max_repairs=3):
    """Run the bounded sequence on every paragraph of the complete paper."""
    failures = analysis.get("execution_failures") or []
    if failures:
        raise RuntimeError("analysis has execution failures: %s" % json.dumps(failures, ensure_ascii=False))
    pipe = Pipeline(document, analysis, actor, reviewers, planner or reviewers[0], run,
                    reference_corpus, analyzer_kit, section=section, historical=historical,
                    max_repairs=max_repairs)
    n = len(pipe.paragraphs)
    run.progress("-", None, "start", "%d paragraphs, %d findings" % (n, len(analysis["findings"])))
    reports = [None] * n

    def one(pi):
        try:
            reports[pi] = pipe.paragraph(pi)
        except LimitReached as exc:
            reports[pi] = {"paragraph": pi, "status": "incomplete_limit", "error": str(exc),
                           "final_text": pipe.paragraphs[pi], "final_sha256": _sha(pipe.paragraphs[pi]),
                           "final_source": "source_incomplete", "original_sha256": _sha(pipe.paragraphs[pi])}
        except Exception as exc:  # one paragraph failure never aborts the others
            reports[pi] = {"paragraph": pi, "status": "incomplete_error",
                           "error": "%s: %s" % (type(exc).__name__, exc),
                           "final_text": pipe.paragraphs[pi], "final_sha256": _sha(pipe.paragraphs[pi]),
                           "final_source": "source_incomplete", "original_sha256": _sha(pipe.paragraphs[pi])}
    with ThreadPoolExecutor(max_workers=max(1, paragraph_workers), thread_name_prefix="deslop-para") as pool:
        list(pool.map(one, range(n)))
    for r in reports:
        normalized, conv = normalize_dashes(r["final_text"])
        if conv:
            r["final_text"] = normalized
            r["final_sha256"] = _sha(normalized)
            r["final_dash_conversions"] = conv
    assembled = "\n\n".join(r["final_text"] for r in reports)
    gate = hard_check(document, assembled)
    contract = preservation_contract.check(document, assembled)
    whole = {"decision": gate.get("decision"), "problems": gate.get("problems", []),
             "lexical_contract_decision": contract.get("decision"),
             "lexical_contract_warnings": contract.get("problems", []),
             "dash_free": _dash_free(assembled)}
    if gate.get("decision") != "accept":
        assembled, whole = _targeted_whole_document_revert(document, pipe.paragraphs, reports, gate, whole)
    run.progress("-", None, "finish", "whole-document gate %s" % gate.get("decision"))
    return assembled, reports, whole
