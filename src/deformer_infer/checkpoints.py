"""Release-pinned checkpoint registry: the one owner of repo, revision and digests.

Reads the package-local `config/checkpoints.toml` (never a remote catalog),
validates it strictly, and exposes typed records. Every other module asks this
one for URLs, filenames and expected SHA-256 values.
Reads: config/checkpoints.toml, tomllib (tomli on Python 3.10).
"""
from __future__ import annotations

import dataclasses
import re
import sys
import typing as tp
from importlib import resources
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on 3.10 CI only
    import tomli as tomllib

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")


class CheckpointConfigError(ValueError):
    """The checkpoint registry file is malformed."""


@dataclasses.dataclass(frozen=True)
class Checkpoint:
    key: str
    display_name: str
    repo_id: str
    revision: str
    filename: str
    sha256: str
    size_bytes: int
    parameters: str
    license: str
    access: str
    provenance: str
    updated_at: str

    @property
    def url(self) -> str:
        """Direct file URL at the pinned revision."""
        return f"https://huggingface.co/{self.repo_id}/resolve/{self.revision}/{self.filename}"


def config_path() -> Path:
    return Path(str(resources.files("deformer_infer") / "config" / "checkpoints.toml"))


def load_checkpoints(path: tp.Optional[tp.Union[str, Path]] = None) -> tp.Dict[str, Checkpoint]:
    """Parse and validate the registry -> {model key: Checkpoint}."""
    p = Path(path) if path is not None else config_path()
    try:
        data = tomllib.loads(p.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise CheckpointConfigError(f"cannot read checkpoint config {p}: {e}") from e
    if data.get("schema", {}).get("version") != 1:
        raise CheckpointConfigError("checkpoint config: [schema] version must be 1")
    src = data.get("source", {})
    for field in ("repo_id", "revision", "license", "access", "provenance", "updated_at"):
        if not isinstance(src.get(field), str) or not src[field]:
            raise CheckpointConfigError(f"checkpoint config: [source] {field} is required")
    if not _HEX40.match(src["revision"]):
        raise CheckpointConfigError("checkpoint config: [source] revision must be a full 40-hex commit")
    models = data.get("models")
    if not isinstance(models, dict) or not models:
        raise CheckpointConfigError("checkpoint config: no [models.*] entries")
    out = {}
    for key, m in models.items():
        for field in ("display_name", "filename", "sha256", "parameters"):
            if not isinstance(m.get(field), str) or not m[field]:
                raise CheckpointConfigError(f"checkpoint config: models.{key}.{field} is required")
        if not _HEX64.match(m["sha256"]):
            raise CheckpointConfigError(f"checkpoint config: models.{key}.sha256 must be 64 lowercase hex")
        if not isinstance(m.get("size_bytes"), int) or m["size_bytes"] <= 0:
            raise CheckpointConfigError(f"checkpoint config: models.{key}.size_bytes must be a positive int")
        out[key] = Checkpoint(key=key, display_name=m["display_name"], repo_id=src["repo_id"],
                              revision=src["revision"], filename=m["filename"], sha256=m["sha256"],
                              size_bytes=m["size_bytes"], parameters=m["parameters"], license=src["license"],
                              access=src["access"], provenance=src["provenance"], updated_at=src["updated_at"])
    return out


def get_checkpoint(model: str) -> Checkpoint:
    registry = load_checkpoints()
    if model not in registry:
        raise ValueError(f"unknown model {model!r}; choose one of {sorted(registry)}")
    return registry[model]


def available_models() -> tp.List[str]:
    return sorted(load_checkpoints())
