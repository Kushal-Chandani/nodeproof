"""Looks for secrets and personal data once more, just before anything leaves the machine."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

from nodeproof.capture.redact import Redactor
from nodeproof.config import read_env_file
from nodeproof.errors import NodeproofError


def stop_if_secrets(
    texts: dict[str, str],
    root: Path,
    new_redactor: Callable[..., Redactor],
    own_ids: list[str],
) -> None:
    """Raise if any text holds something the redactor would remove. Never repeats the value."""
    secrets = {**read_env_file(root), **os.environ}
    found = []
    for name, text in texts.items():
        for own in own_ids:  # a run id or commit can look like a card number
            text = text.replace(own, "ID")
        redactor = new_redactor(secrets)
        redactor.text(text)
        if name.endswith(".json"):
            redactor(json.loads(text))
        if redactor.counts:
            kinds = ", ".join(sorted(k.lower() for k in redactor.counts))
            found.append(f"{name} ({kinds})")
    if found:
        raise NodeproofError(
            f"Stopped: possible secrets or personal data in {'; '.join(found)}. Nothing was sent"
        )
