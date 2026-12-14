"""Translate container paths using the actual host mount mappings."""

from __future__ import annotations

import os
from pathlib import Path


def _load_volume_map() -> list[tuple[str, str]]:
    volumes = []
    for entry in os.environ.get("HOST_PATH_MAP", "").splitlines():
        container, separator, host = entry.partition("=")
        if not separator or not container.startswith("/") or not host.startswith("/"):
            raise ValueError(f"Invalid HOST_PATH_MAP entry: {entry!r}")
        volumes.append((container.rstrip("/"), host.rstrip("/")))
    return sorted(volumes, key=lambda item: len(item[0]), reverse=True)


_VOLUME_MAP: list[tuple[str, str]] | None = None


def container_to_host(container_path: str) -> str:
    """Return the host path for a mounted path, or the input if not mapped."""
    global _VOLUME_MAP
    if _VOLUME_MAP is None:
        _VOLUME_MAP = _load_volume_map()

    path = Path(container_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    resolved = str(path.resolve()).rstrip("/")

    for container_prefix, host_prefix in _VOLUME_MAP:
        if resolved == container_prefix or resolved.startswith(container_prefix + "/"):
            return host_prefix + resolved[len(container_prefix):]
    return container_path
