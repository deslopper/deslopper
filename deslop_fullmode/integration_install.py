"""Install Deslopper client configuration and skill resources.

Nothing is written unless ``--write`` is present. Existing configuration is backed up
before an additive merge. An existing server entry or skill directory is never replaced.
"""
import argparse
import datetime
from importlib import resources
import json
import os
from pathlib import Path
import shutil
import sys

SERVER = "deslopper"
PLACEHOLDER = "<ABSOLUTE_PATH_TO_THIS_DIRECTORY>"
TARGETS = {
    "claude-code": "claude_code.mcp.json",
    "antigravity": "antigravity.mcp_config.json",
    "codex": "codex.config.toml",
}
DEFAULT_BACKEND = "deslopper_mcp.fullmode_adapter"


def _resource_text(relative):
    return resources.files("deslop_fullmode.resources").joinpath(relative).read_text(encoding="utf-8")


def render(target, python_executable, backend, reference_corpus=None):
    text = _resource_text("config_templates/%s" % TARGETS[target])
    text = text.replace('"python3"', json.dumps(python_executable), 1)
    text = text.replace(PLACEHOLDER + "/src", "")
    text = text.replace('"PYTHONPATH": "",\n        ', "")
    text = text.replace('PYTHONPATH = ""\n', "")
    text = text.replace(DEFAULT_BACKEND, backend)
    if reference_corpus:
        if target == "codex":
            text += 'DESLOP_REFERENCE_CORPUS = %s\n' % json.dumps(reference_corpus)
        else:
            data = json.loads(text)
            data["mcpServers"][SERVER]["env"]["DESLOP_REFERENCE_CORPUS"] = reference_corpus
            text = json.dumps(data, indent=2) + "\n"
    return text


def merge_json(existing, new):
    data = json.loads(existing) if existing.strip() else {}
    addition = json.loads(new)
    if not isinstance(data, dict):
        raise SystemExit("existing config is not a JSON object")
    servers = data.setdefault("mcpServers", {})
    if SERVER in servers:
        raise SystemExit("server %r already exists; refusing to replace it" % SERVER)
    servers[SERVER] = addition["mcpServers"][SERVER]
    return json.dumps(data, indent=2) + "\n"


def _toml_has_server(text):
    try:
        import tomllib
        return SERVER in tomllib.loads(text).get("mcp_servers", {})
    except ImportError:
        return "[mcp_servers.%s]" % SERVER in text


def merge_toml(existing, new):
    if _toml_has_server(existing):
        raise SystemExit("server %r already exists; refusing to replace it" % SERVER)
    separator = "" if not existing else ("\n" if existing.endswith("\n") else "\n\n")
    return existing + separator + new


def install_config(args):
    destination = Path(args.dest).expanduser().resolve()
    existing = destination.read_text(encoding="utf-8") if destination.exists() else ""
    rendered = render(args.target, args.python, args.backend, args.reference_corpus)
    merged = merge_toml(existing, rendered) if args.target == "codex" else merge_json(existing, rendered)
    print("Target: %s\nDestination: %s\nMode: %s\n" %
          (args.target, destination, "WRITE" if args.write else "dry run"))
    print(merged)
    if not args.write:
        print("Dry run only. Re-run with --write to modify the destination.")
        return 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = destination.with_name(destination.name + "." + stamp + ".bak")
        shutil.copy2(destination, backup)
        print("Backup: %s" % backup)
    temporary = destination.with_name(destination.name + ".tmp-deslopper")
    temporary.write_text(merged, encoding="utf-8")
    os.replace(temporary, destination)
    print("Wrote %s" % destination)
    return 0


def install_skill(args):
    parent = Path(args.dest).expanduser().resolve()
    destination = parent / "deslopper"
    text = _resource_text("skills/deslopper/SKILL.md")
    print("Destination: %s\nMode: %s" %
          (destination, "WRITE" if args.write else "dry run"))
    if destination.exists():
        raise SystemExit("%s already exists; refusing to replace it" % destination)
    if not args.write:
        print("Would write SKILL.md. Re-run with --write to copy the skill.")
        return 0
    destination.mkdir(parents=True)
    (destination / "SKILL.md").write_text(text, encoding="utf-8")
    print("Wrote %s" % destination)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="Install Deslopper client integration")
    parser.add_argument("target", choices=sorted(TARGETS) + ["skill"])
    parser.add_argument("--dest", required=True)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--python", default=sys.executable,
                        help="Python executable used to start deslop-mcp")
    parser.add_argument("--backend", default=DEFAULT_BACKEND)
    parser.add_argument("--reference-corpus")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return install_skill(args) if args.target == "skill" else install_config(args)


if __name__ == "__main__":
    sys.exit(main())
