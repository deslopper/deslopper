"""Minimal MCP server over stdio (newline-delimited JSON-RPC 2.0).

Standard library only. It never opens a socket: it reads requests from stdin
and writes responses to stdout. Logs go to stderr.

The wrapped library is chosen with the DESLOPPER_BACKEND environment variable
(an importable module name, default "deslopper_mcp.fullmode_adapter"). The module must expose:

    analyze_document(text: str, **options) -> JSON-serializable object
    deslop_document(text: str, **options) -> JSON-serializable object

Optional: a module attribute __version__.
"""
import importlib
import json
import platform
import sys
import traceback

SERVER_NAME = "deslopper"
SERVER_VERSION = "0.4.0rc0"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_BACKEND = "deslopper_mcp.fullmode_adapter"
BACKEND_ENV = "DESLOPPER_BACKEND"
MAX_TEXT_CHARS = 2_000_000

_TEXT_SCHEMA = {"type": "string", "description": "Complete document text."}
_OPTIONS_SCHEMA = {
    "type": "object",
    "description": "Backend-specific keyword options, passed through unchanged.",
    "additionalProperties": True,
}

TOOLS = [
    {
        "name": "analyze_document",
        "description": (
            "Measure the whole document with the Deslopper backend and return "
            "its findings. Does not change the text."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"text": _TEXT_SCHEMA, "options": _OPTIONS_SCHEMA},
            "required": ["text"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "deslop_document",
        "description": (
            "Revise the complete document section by section through five ordered "
            "coarse-to-fine passes while preserving its scientific content. Returns "
            "the revised document, section records, scores and summary."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"text": _TEXT_SCHEMA, "options": _OPTIONS_SCHEMA},
            "required": ["text"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "doctor",
        "description": (
            "Report whether the backend library imports and exposes the "
            "required functions, plus Python and server versions."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
]


class ToolInputError(ValueError):
    pass


def _log(msg):
    sys.stderr.write("[deslopper-mcp] %s\n" % msg)
    sys.stderr.flush()


def backend_name(env=None):
    import os
    env = os.environ if env is None else env
    return env.get(BACKEND_ENV) or DEFAULT_BACKEND


def load_backend(name):
    return importlib.import_module(name)


def doctor_report(name=None):
    name = name or backend_name()
    report = {
        "server": {"name": SERVER_NAME, "version": SERVER_VERSION},
        "python": platform.python_version(),
        "backend_module": name,
        "backend_import_ok": False,
        "functions": {"analyze_document": False, "deslop_document": False},
        "backend_version": None,
        "error": None,
    }
    try:
        mod = load_backend(name)
    except Exception as exc:  # report, do not raise
        report["error"] = "%s: %s" % (type(exc).__name__, exc)
        report["ok"] = False
        return report
    report["backend_import_ok"] = True
    report["backend_version"] = getattr(mod, "__version__", None)
    for fn in report["functions"]:
        report["functions"][fn] = callable(getattr(mod, fn, None))
    report["ok"] = all(report["functions"].values())
    return report


def _validate_doc_args(args):
    if not isinstance(args, dict):
        raise ToolInputError("arguments must be an object")
    extra = set(args) - {"text", "options"}
    if extra:
        raise ToolInputError("unknown argument(s): %s" % ", ".join(sorted(extra)))
    text = args.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ToolInputError("'text' must be a non-empty string")
    if len(text) > MAX_TEXT_CHARS:
        raise ToolInputError("'text' exceeds %d characters" % MAX_TEXT_CHARS)
    options = args.get("options", {})
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ToolInputError("'options' must be an object")
    if not all(isinstance(k, str) and k.isidentifier() for k in options):
        raise ToolInputError("'options' keys must be valid identifiers")
    return text, options


def _text_result(obj, is_error=False):
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, default=str)
    result = {"content": [{"type": "text", "text": text}], "isError": is_error}
    if not is_error and isinstance(obj, dict):
        result["structuredContent"] = obj
    return result


def call_tool(name, args):
    """Return an MCP CallToolResult dict. Tool failures use isError=True."""
    if name == "doctor":
        if args:
            return _text_result("doctor takes no arguments", is_error=True)
        return _text_result(doctor_report())
    if name not in ("analyze_document", "deslop_document"):
        raise KeyError(name)
    try:
        text, options = _validate_doc_args(args or {})
    except ToolInputError as exc:
        return _text_result("Invalid input: %s" % exc, is_error=True)
    try:
        mod = load_backend(backend_name())
    except Exception as exc:
        return _text_result(
            "Backend module %r could not be imported (%s: %s). Run the doctor tool."
            % (backend_name(), type(exc).__name__, exc),
            is_error=True,
        )
    fn = getattr(mod, name, None)
    if not callable(fn):
        return _text_result("Backend %r has no callable %s" % (backend_name(), name), is_error=True)
    try:
        out = fn(text, **options)
    except Exception as exc:
        _log(traceback.format_exc())
        return _text_result("Backend %s failed: %s: %s" % (name, type(exc).__name__, exc), is_error=True)
    try:
        json.dumps(out, default=str)
    except Exception as exc:
        return _text_result("Backend returned non-serializable output: %s" % exc, is_error=True)
    if not isinstance(out, (dict, str)):
        out = {"result": out}
    return _text_result(out)


def _error(req_id, code, message):
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def handle_message(msg, state):
    """Handle one decoded JSON-RPC message. Return a response dict or None."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        return _error(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request")
    method = msg.get("method")
    req_id = msg.get("id")
    is_notification = "id" not in msg
    params = msg.get("params") or {}
    if not isinstance(method, str):
        return None if is_notification else _error(req_id, -32600, "Invalid Request")
    if is_notification:
        if method == "notifications/initialized":
            state["initialized"] = True
        return None
    if method == "initialize":
        requested = params.get("protocolVersion") if isinstance(params, dict) else None
        version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[0]
        return {"jsonrpc": "2.0", "id": req_id, "result": {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": "Pass complete documents, not isolated sentences. Run doctor first if a tool fails.",
        }}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        if not isinstance(params, dict) or not isinstance(params.get("name"), str):
            return _error(req_id, -32602, "Invalid params: 'name' is required")
        try:
            result = call_tool(params["name"], params.get("arguments") or {})
        except KeyError:
            return _error(req_id, -32602, "Unknown tool: %s" % params["name"])
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    return _error(req_id, -32601, "Method not found: %s" % method)


def serve(stdin=None, stdout=None):
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    state = {"initialized": False}
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            resp = _error(None, -32700, "Parse error")
        else:
            if isinstance(msg, list):
                resp = _error(None, -32600, "Batch requests are not supported")
            else:
                try:
                    resp = handle_message(msg, state)
                except Exception as exc:  # never crash the loop
                    _log(traceback.format_exc())
                    resp = _error(msg.get("id") if isinstance(msg, dict) else None, -32603, "Internal error: %s" % exc)
        if resp is not None:
            stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            stdout.flush()
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--doctor"]:
        print(json.dumps(doctor_report(), indent=2))
        return 0
    if argv:
        sys.stderr.write("usage: python -m deslopper_mcp [--doctor]\n")
        return 2
    return serve()
