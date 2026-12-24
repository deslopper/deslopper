"""Model providers. ``complete`` returns {"text": str, "usage": {...}}.

Bedrock (boto3 Converse), Anthropic (anthropic SDK) and OpenAI (openai SDK) make live
calls; their client libraries are optional dependencies imported only on first call.
FakeProvider is deterministic and offline, for tests.
"""
import json
import os
import re


class ProviderError(RuntimeError):
    pass


class Provider:
    name = "base"
    model = ""

    def model_id(self):
        return "%s:%s" % (self.name, self.model or "unset")

    def complete(self, prompt, *, variant_index, seed):
        raise NotImplementedError

    def describe(self):
        return {"provider": self.name, "model": self.model}

    def caller_identity(self):
        """Who the provider will act as. Never returns secrets."""
        return {"provider": self.name, "identity": "offline fixture" if self.name == "fake" else "unknown"}


class FakeProvider(Provider):
    """Deterministic offline provider used only for tests and installation smoke checks.

    It implements every response schema used by strict full mode. ``safe`` performs a
    small content-preserving edit. ``corrupt`` drops the first number. ``empty`` and
    ``error`` exercise fail-closed behavior.
    """
    name, model = "fake", "fake-2"

    def __init__(self, mode="safe", model=None):
        self.mode = mode
        self.calls = []

    def complete(self, prompt, *, variant_index, seed):
        kind = self._kind(prompt)
        self.calls.append({"variant_index": variant_index, "seed": seed, "kind": kind})
        if self.mode == "error":
            raise ProviderError("fake provider error")
        usage = {"input_tokens": len(prompt.split()), "output_tokens": 20}
        cost = 0.001
        if kind == "coarse_to_fine":
            m = re.search(r"\nCURRENT SECTION:\n(.*?)\n\nCOMPLETE DOCUMENT:", prompt, re.S)
            text = m.group(1) if m else ""
            if self.mode == "empty":
                out = ""
            elif self.mode == "corrupt":
                out = re.sub(r"\d+(\.\d+)?", "", text, count=1)
            else:
                out = text
                for pat, rep in ((r"\bIt is worth noting that ", ""),
                                 (r"\bmerely ", ""), (r"\bvery ", "")):
                    out = re.sub(pat, rep, out, count=1)
                out = out[:1].upper() + out[1:] if out else out
                from .bounded import normalize_dashes
                out = normalize_dashes(out)[0]
            return {"text": json.dumps({"text": out, "changes": ["fixture coarse-to-fine edit"],
                                          "findings_addressed": [], "findings_retained": [],
                                          "factual_check_one": "pass", "factual_check_two": "pass"}),
                    "usage": usage, "cost_usd": cost}
        if kind == "editorial_plan":
            m = re.search(r"\nTARGET PARAGRAPH:\n(.*?)\nNEIGHBORS:", prompt, re.S)
            paragraph = m.group(1).strip() if m else ""
            cands = re.findall(r"^cand (\S+) ", prompt, re.M)
            plan = {"section_role": "introduction", "proposition_inventory": [{"proposition": paragraph, "support_span": paragraph[:60]}],
                    "lexical_targets": [{"family": "vocab", "item": "very", "action": "remove intensifier", "finding_ids": []}],
                    "discourse_sentence_targets": [], "protected_content": [],
                    "selected_references": cands[:3], "no_edit": [], "cross_paragraph_consistency": ["keep terms"]}
            return {"text": json.dumps(plan), "usage": usage, "cost_usd": cost}
        if kind == "bounded_actor":
            m = re.search(r"\nSOURCE PARAGRAPH:\n(.*?)\n\nVALIDATED PARAGRAPH PLAN:", prompt, re.S)
            text = m.group(1) if m else ""
            if self.mode == "empty":
                out = ""
            elif self.mode == "corrupt":
                out = re.sub(r"\d+(\.\d+)?", "", text, count=1)
            else:
                out = text
                for pat, rep in ((r"\bIt is worth noting that ", ""), (r"\bmerely ", ""), (r"\bvery ", "")):
                    out = re.sub(pat, rep, out, count=1)
                out = out[:1].upper() + out[1:] if out else out
            return {"text": json.dumps({"text": out, "changes": ["fixture edit"], "no_edit_layers": []}),
                    "usage": usage, "cost_usd": cost}
        if kind == "bounded_repair":
            m = re.search(r"\n\nCANDIDATE:\n(.*?)\n\nPRESERVATION PROBLEMS:", prompt, re.S)
            cand = m.group(1) if m else ""
            ms = re.search(r"\n\nSOURCE PARAGRAPH:\n(.*?)\n\nCANDIDATE:", prompt, re.S)
            src = ms.group(1) if ms else cand
            out = cand.replace(" the ", " the  ", 1) if self.mode == "stall" else src
            return {"text": json.dumps({"text": out, "repairs": ["fixture repair"]}), "usage": usage, "cost_usd": cost}
        if kind == "factual" and self.mode == "stall":
            return {"text": json.dumps({"decision": "inaccurate", "errors": [{"clause": "fixture clause", "problem": "fixture error", "fix": "none"}]}),
                    "usage": usage, "cost_usd": cost}
        if kind == "plan":
            m = re.search(r"\nPARAGRAPH:\n(.*?)\n\nReturn JSON only:", prompt, re.S)
            paragraph = m.group(1).strip() if m else ""
            plan = {"propositions": [{"id": "p1", "text": paragraph,
                                      "role": "claim", "relation_to_prev": "none",
                                      "support_spans": [paragraph]}],
                    "target_order": ["p1"], "framing_notes": ""}
            return {"text": json.dumps(plan), "usage": usage}
        if kind == "actor":
            m = re.search(r"CURRENT BEST PARAGRAPH:\n(.*?)\n\nPRECEDING PARAGRAPH:", prompt, re.S)
            text = m.group(1) if m else ""
            if self.mode == "empty":
                out = ""
            elif self.mode == "corrupt":
                out = re.sub(r"\d+(\.\d+)?", "", text, count=1)
            else:
                out = text
                for pat, rep in ((r"\bIt is worth noting that ", ""),
                                 (r"\bmerely ", ""), (r"\bvery ", "")):
                    out = re.sub(pat, rep, out, count=1)
                out = out[:1].upper() + out[1:] if out else out
            ids = sorted(set(re.findall(r'"(?:id|member_ids)"\s*:\s*(?:\[)?"([^"]+)"', prompt)))
            return {"text": json.dumps({"paragraph": out, "addressed_ids": ids}), "usage": usage}
        if kind == "factual":
            return {"text": json.dumps({"decision": "accurate", "errors": [],
                                         "grounded_additions": [], "evidence": []}),
                    "usage": usage, "cost_usd": cost}
        if kind == "closure":
            ids = sorted(set(re.findall(r'"member_ids"\s*:\s*\[([^\]]+)\]', prompt)))
            flat = []
            for group in ids:
                flat.extend(re.findall(r'"([^"]+)"', group))
            findings = [{"id": fid, "status": "resolved",
                         "reason": "offline fixture closes the shown finding"}
                        for fid in sorted(set(flat))]
            return {"text": json.dumps({"decision": "pass", "findings": findings}),
                    "usage": usage}
        if kind == "applicability":
            ids = sorted(set(re.findall(r'"id"\s*:\s*"([^"]+)"', prompt)))
            findings = [{"id": fid, "status": "inapplicable",
                         "reason": "offline fixture agrees this aggregate is corroborating only"}
                        for fid in ids]
            return {"text": json.dumps({"findings": findings}), "usage": usage}
        if kind == "comparison":
            ma = re.search(r"VERSION A:\n(.*?)\n\nVERSION B:\n", prompt, re.S)
            mb = re.search(r"VERSION B:\n(.*?)\n\nReturn JSON only:", prompt, re.S)
            a = ma.group(1) if ma else ""
            b = mb.group(1) if mb else ""
            stock = lambda t: sum(x in t.lower() for x in ("it is worth noting that", " merely ", " very "))
            winner = "A" if stock(a) < stock(b) else ("B" if stock(b) < stock(a) else "tie")
            return {"text": json.dumps({"human_likeness": winner, "readability": winner,
                                         "unnecessary_edit": "neither",
                                         "reasons": ["offline fixture prefers fewer stock wrappers"]}),
                    "usage": usage, "cost_usd": cost}
        return {"text": json.dumps({"decision": "pass", "findings": []}), "usage": usage}

    @staticmethod
    def _kind(prompt):
        if prompt.startswith("Deslopper coarse-to-fine section revision."):
            return "coarse_to_fine"
        if prompt.startswith("You are planning a faithful, human-like academic rewrite"):
            return "editorial_plan"
        if prompt.startswith("Academic ML paragraph rewrite."):
            return "bounded_actor"
        if prompt.startswith("Repair one academic paragraph with targeted clause-level"):
            return "bounded_repair"
        if "Build a grounded plan for one paragraph" in prompt or prompt.startswith("Repair the following plan"):
            return "plan"
        if "Return JSON with keys\nparagraph and addressed_ids" in prompt or "Return JSON with keys paragraph and addressed_ids" in prompt:
            return "actor"
        if prompt.startswith("Check factual correctness"):
            return "factual"
        if prompt.startswith("Check every active finding"):
            return "closure"
        if prompt.startswith("Review whether each finding is genuinely inapplicable"):
            return "applicability"
        if prompt.startswith("Compare two versions of one research paragraph"):
            return "comparison"
        return "critic"


class _Live(Provider):
    module = None
    env_model = None
    env_keys = ()

    def __init__(self, model=None, max_tokens=4096, temperature=0.7,
                 input_usd_per_million=None, output_usd_per_million=None,
                 cache_read_usd_per_million=None, cache_write_usd_per_million=None,
                 **settings):
        self.model = model or os.environ.get(self.env_model, "")
        self.max_tokens, self.temperature, self.settings = max_tokens, temperature, settings
        def rate(value, env_name):
            raw = value if value is not None else os.environ.get(env_name)
            return None if raw in (None, "") else float(raw)
        self.rates = {
            "input_tokens": rate(input_usd_per_million, "DESLOP_INPUT_USD_PER_MILLION"),
            "output_tokens": rate(output_usd_per_million, "DESLOP_OUTPUT_USD_PER_MILLION"),
            "cache_read_tokens": rate(cache_read_usd_per_million, "DESLOP_CACHE_READ_USD_PER_MILLION"),
            "cache_write_tokens": rate(cache_write_usd_per_million, "DESLOP_CACHE_WRITE_USD_PER_MILLION"),
        }
        self._client = None

    def _cost(self, usage):
        if self.rates["input_tokens"] is None or self.rates["output_tokens"] is None:
            return None
        total = 0.0
        for key, count in usage.items():
            price = self.rates.get(key)
            if price is not None:
                total += float(count or 0) * price / 1000000.0
        return round(total, 8)

    def check(self):
        problems = []
        if not self.model:
            problems.append("no model id: pass --model or set %s" % self.env_model)
        try:
            __import__(self.module)
        except ImportError:
            problems.append("client library %s is not installed (pip install deslopper-academic-ml[%s])" % (self.module, self.name))
        for k in self.env_keys:
            if not os.environ.get(k):
                problems.append("environment variable %s is not set" % k)
        return problems

    def _ready(self):
        p = self.check()
        if p:
            raise ProviderError("%s provider not ready: %s" % (self.name, "; ".join(p)))


class BedrockProvider(_Live):
    name, module, env_model = "bedrock", "boto3", "DESLOP_BEDROCK_MODEL"

    def complete(self, prompt, *, variant_index, seed):
        self._ready()
        if self._client is None:
            import boto3
            kw = {}
            if self.settings.get("region"):
                kw["region_name"] = self.settings["region"]
            from botocore.config import Config
            session = boto3.Session(profile_name=self.settings.get("profile")) if self.settings.get("profile") else boto3
            # Whole-paper prompts can take minutes to answer; the botocore default 60 s read
            # timeout aborts them. These are the package defaults.
            kw["config"] = Config(read_timeout=600, connect_timeout=20,
                                  retries={"max_attempts": 8, "mode": "standard"})
            self._client = session.client("bedrock-runtime", **kw)
        inference = {"maxTokens": self.max_tokens}
        if self.temperature is not None:
            inference["temperature"] = self.temperature
        try:
            r = self._client.converse(
                modelId=self.model, messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig=inference)
        except Exception as exc:
            if "temperature" not in str(exc).lower():
                raise
            r = self._client.converse(
                modelId=self.model, messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"maxTokens": self.max_tokens})
        text = "".join(c.get("text", "") for c in r["output"]["message"]["content"])
        u = r.get("usage", {})
        usage = {"input_tokens": u.get("inputTokens", 0),
                 "output_tokens": u.get("outputTokens", 0),
                 "cache_read_tokens": u.get("cacheReadInputTokens", 0),
                 "cache_write_tokens": u.get("cacheWriteInputTokens", 0)}
        return {"text": text, "usage": usage, "cost_usd": self._cost(usage)}


def _bedrock_identity(self):
    try:
        import boto3
        session = boto3.Session(profile_name=self.settings.get("profile")) if self.settings.get("profile") else boto3.Session()
        ident = session.client("sts", region_name=self.settings.get("region")).get_caller_identity()
        arn = ident.get("Arn", "")
        role = arn.split(":assumed-role/")[1].split("/")[0] if ":assumed-role/" in arn else arn.rsplit("/", 1)[-1]
        source = "profile %s" % self.settings.get("profile") if self.settings.get("profile") else "default credential chain"
        if os.environ.get("AWS_SHARED_CREDENTIALS_FILE") and not os.path.exists(os.environ["AWS_SHARED_CREDENTIALS_FILE"]):
            source += " (credentials file missing; ambient credentials may be in use)"
        return {"provider": "bedrock", "account": ident.get("Account"), "role": role, "source": source}
    except Exception as exc:
        return {"provider": "bedrock", "error": "%s: %s" % (type(exc).__name__, str(exc)[:200])}


BedrockProvider.caller_identity = _bedrock_identity


class AnthropicProvider(_Live):
    name, module, env_model, env_keys = "anthropic", "anthropic", "DESLOP_ANTHROPIC_MODEL", ("ANTHROPIC_API_KEY",)

    def caller_identity(self):
        return {"provider": "anthropic", "identity": "API key from ANTHROPIC_API_KEY" if os.environ.get("ANTHROPIC_API_KEY") else "no API key"}

    def complete(self, prompt, *, variant_index, seed):
        self._ready()
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        extra = {} if self.temperature is None else {"temperature": self.temperature}
        r = self._client.messages.create(model=self.model, max_tokens=self.max_tokens,
                                         messages=[{"role": "user", "content": prompt}], **extra)
        text = "".join(getattr(b, "text", "") for b in r.content)
        u = r.usage
        usage = {"input_tokens": getattr(u, "input_tokens", 0),
                 "output_tokens": getattr(u, "output_tokens", 0),
                 "cache_read_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_write_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0}
        return {"text": text, "usage": usage, "cost_usd": self._cost(usage)}


class OpenAIProvider(_Live):
    name, module, env_model, env_keys = "openai", "openai", "DESLOP_OPENAI_MODEL", ("OPENAI_API_KEY",)

    def caller_identity(self):
        return {"provider": "openai", "identity": "API key from OPENAI_API_KEY" if os.environ.get("OPENAI_API_KEY") else "no API key"}

    def complete(self, prompt, *, variant_index, seed):
        self._ready()
        if self._client is None:
            import openai
            self._client = openai.OpenAI()
        extra = {} if self.temperature is None else {"temperature": self.temperature}
        r = self._client.chat.completions.create(model=self.model, seed=seed,
                                                 max_tokens=self.max_tokens, **extra,
                                                 messages=[{"role": "user", "content": prompt}])
        u = r.usage
        usage = {"input_tokens": getattr(u, "prompt_tokens", 0),
                 "output_tokens": getattr(u, "completion_tokens", 0)}
        return {"text": r.choices[0].message.content or "", "usage": usage,
                "cost_usd": self._cost(usage)}


PROVIDERS = {"fake": FakeProvider, "bedrock": BedrockProvider,
             "anthropic": AnthropicProvider, "openai": OpenAIProvider}


def get_provider(name, **kwargs):
    if name not in PROVIDERS:
        raise ProviderError("unknown provider %r; choose from %s" % (name, sorted(PROVIDERS)))
    return PROVIDERS[name](**kwargs)
