"""Single public command for every Deslopper client."""
from __future__ import annotations

import sys

FULLMODE_COMMANDS = {"rewrite", "doctor", "setup-models"}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    command = next((value for value in args if not value.startswith("-")), None)
    if command in FULLMODE_COMMANDS:
        if command == "setup-models":
            args[args.index(command)] = "setup"
        if command == "rewrite":
            from ih_editor import config
            config_path = None
            if "--config" in args and args.index("--config") + 1 < len(args):
                position = args.index("--config")
                config_path = args[position + 1]
                del args[position:position + 2]
            saved = config.load(config_path, required=False)
            mode = saved.get("reference_mode", "academic_ml")
            if "--reference-mode" not in args:
                args.extend(["--reference-mode", mode])
            if "--calibration" not in args and saved.get("user_calibration"):
                args.extend(["--calibration", saved["user_calibration"]])
            if "--reference-corpus" not in args:
                refs = []
                assets = config.resolve_assets(saved)
                if mode in {"academic_ml", "combined"}:
                    refs.append(str(assets / "corpus" / "reference.sqlite"))
                if mode in {"user", "combined"} and saved.get("user_reference"):
                    refs.append(saved["user_reference"])
                if refs:
                    args.extend(["--reference-corpus", __import__("os").pathsep.join(refs)])
        from deslop_fullmode.cli import main as fullmode_main
        return fullmode_main(args)
    from ih_editor.cli import main as editor_main
    return editor_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
