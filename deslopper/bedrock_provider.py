"""Amazon Bedrock adapter for optional rewrite proposals.

Kept separate so rewrite logic has no host or credential code. The request body is
the one the original program sent: Anthropic messages format through `invoke_model`, no
temperature field (newer models reject it), output cap 8,192 tokens by default.

Requires `boto3` and AWS credentials with Bedrock access in the caller's environment. Region comes
from DESLOP_BEDROCK_REGION, else AWS_REGION, else us-east-1. Any other provider can be used by
passing a callable provider(prompt, model_id, max_tokens=..., timeout=...) to the caller.
"""
import json
import os


def call(prompt, model_id, max_tokens=8192, timeout=240):
    try:
        import boto3
        from botocore.config import Config
    except ImportError as exc:
        return {"error": "boto3 not installed (install the [rewrite] tier): %r" % (exc,)}
    region = os.environ.get("DESLOP_BEDROCK_REGION") or os.environ.get("AWS_REGION") or "us-east-1"
    client = boto3.client("bedrock-runtime", region_name=region,
                          config=Config(read_timeout=timeout, connect_timeout=10))
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    try:
        resp = client.invoke_model(modelId=model_id, body=json.dumps(body))
    except Exception as exc:  # noqa: BLE001 - the caller decides whether to try the next model id
        return {"error": "%s: %s" % (type(exc).__name__, exc)}
    out = json.loads(resp["body"].read())
    text = "".join(b.get("text", "") for b in out.get("content", []))
    return {"text": text, "stop_reason": out.get("stop_reason")}


def converse_cached(model_id, region=None, max_tokens=4000, price=(5.0, 25.0), timeout=900, profile=None):
    """A provider(prefix, suffix) for artifact_rewrite that sends prefix + a Converse cache point + suffix, so
    the whole document and fixed instructions are billed at the cached rate after the first request. Retries
    throttling and transient errors with backoff. price = (input, output) USD per million tokens; cache writes are
    charged at 1.25x and cache reads at 0.1x the input price."""
    import random
    import threading
    import time
    import boto3
    from botocore.config import Config
    lock, st = threading.Lock(), {"c": None, "usd": 0.0, "calls": 0}
    reg = region or os.environ.get("DESLOP_BEDROCK_REGION") or os.environ.get("AWS_REGION") or "us-east-1"

    def client(rebuild=False):
        with lock:
            if st["c"] is None or rebuild:
                s = boto3.Session(profile_name=profile) if profile else boto3.Session()
                st["c"] = s.client("bedrock-runtime", region_name=reg,
                                   config=Config(read_timeout=timeout, connect_timeout=10, retries={"max_attempts": 1}))
            return st["c"]

    def call(prefix, suffix):
        wait = 5.0
        for attempt in range(10):
            try:
                r = client().converse(modelId=model_id, messages=[{"role": "user", "content": [
                    {"text": prefix}, {"cachePoint": {"type": "default"}}, {"text": suffix}]}],
                    inferenceConfig={"maxTokens": max_tokens})
                text = "".join(b["text"] for b in r["output"]["message"]["content"] if "text" in b)
                u = r.get("usage", {}); it, ot = u.get("inputTokens") or 0, u.get("outputTokens") or 0
                cr, cw = u.get("cacheReadInputTokens") or 0, u.get("cacheWriteInputTokens") or 0
                usd = (it * price[0] + ot * price[1] + cr * price[0] * 0.1 + cw * price[0] * 1.25) / 1e6
                with lock: st["usd"] += usd; st["calls"] += 1
                return {"text": text, "stop_reason": r.get("stopReason"), "input_tokens": it, "output_tokens": ot,
                        "cache_read": cr, "cache_write": cw, "cost_usd": usd}
            except Exception as e:  # noqa: BLE001
                msg = "%s: %s" % (type(e).__name__, e)
                if any(s in msg for s in ("ExpiredToken", "expired", "UnrecognizedClient", "InvalidSignature")):
                    # re-read the credentials once; if they are still expired, fail now instead of backing off for
                    # minutes (a running process does not pick up renewed credentials by itself)
                    if st.get("expired_once"): return {"error": "credentials expired: " + msg[:300], "cost_usd": 0.0}
                    st["expired_once"] = True; client(rebuild=True); continue
                if attempt < 9 and any(s in msg for s in ("Throttl", "TooMany", "Unavailable", "InternalServer", "imeout",
                                                           "Connection", "ServiceQuota", "ModelError")):
                    time.sleep(wait + random.random() * wait); wait = min(wait * 2, 120); continue
                return {"error": msg[:400], "cost_usd": 0.0}
    call.stats = st
    return call
