"""Cross-platform Deslopper project configuration."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

SCHEMA_VERSION = 1
REFERENCE_MODES = ("academic_ml", "user", "combined")
ARCHIEWOOD_URL = "https://github.com/archiewood/claudeisms"


def default_config_path() -> Path:
    override = os.getenv("DESLOPPER_CONFIG")
    if override:
        return Path(override).expanduser()
    try:
        from platformdirs import user_config_path
        return user_config_path("deslopper", "Deslopper") / "config.json"
    except ImportError:
        return Path.home() / ".config" / "deslopper" / "config.json"


def default_data_path() -> Path:
    try:
        from platformdirs import user_data_path
        return user_data_path("deslopper", "Deslopper")
    except ImportError:
        return Path.home() / ".local" / "share" / "deslopper"


def load(path: Path | str | None = None, required: bool = False) -> dict:
    target = Path(path) if path else default_config_path()
    if not target.is_file():
        if required:
            raise FileNotFoundError("Run 'deslopper setup' before using project defaults: " + str(target))
        return {}
    data = json.loads(target.read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported Deslopper configuration version")
    return data


def save(data: dict, path: Path | str | None = None) -> Path:
    target = Path(path) if path else default_config_path()
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(data)
    payload["schema_version"] = SCHEMA_VERSION
    payload.setdefault("archiewood_claudeisms", ARCHIEWOOD_URL)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent,
                                     prefix=target.name + ".", suffix=".tmp", delete=False) as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        temporary = Path(stream.name)
    os.replace(temporary, target)
    return target


def resolve_assets(config: dict, cli_assets: Path | None = None) -> Path:
    value = cli_assets or config.get("assets") or os.getenv("IH_ASSETS") or default_data_path() / "assets"
    return Path(value).expanduser().resolve()


def reference_paths(saved: dict) -> list[str]:
    paths = []
    mode = saved.get("reference_mode", "academic_ml")
    if mode in {"academic_ml", "combined"}:
        paths.append(str(resolve_assets(saved) / "corpus" / "reference.sqlite"))
    if mode in {"user", "combined"} and saved.get("user_reference"):
        paths.append(saved["user_reference"])
    return paths
