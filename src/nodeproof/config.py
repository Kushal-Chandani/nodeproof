"""Reads ``nodeproof.toml`` and loads the user's graph factory."""

from __future__ import annotations

import importlib
import os
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from nodeproof.capture.redact import Redactor
from nodeproof.errors import NodeproofError
from nodeproof.session import GraphFactory

FILE_NAME = "nodeproof.toml"


class RedactConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fields: list[str] = Field(default_factory=list)
    patterns: list[str] = Field(default_factory=list)

    @field_validator("patterns")
    @classmethod
    def _compiles(cls, patterns: list[str]) -> list[str]:
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as error:
                raise ValueError(f"{pattern!r} is not a valid pattern: {error}") from error
        return patterns


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    graph: str | None = None
    description: str | None = None
    """What the agent is supposed to do. Given to the judge."""
    model: str = "gemini-3.5-flash-lite"
    paths: list[str] = Field(default_factory=lambda: ["."])
    """Folders to import the graph from, relative to the project."""
    redact: RedactConfig = Field(default_factory=RedactConfig)

    def new_redactor(self, env: Mapping[str, str] | None = None) -> Redactor:
        return Redactor(self.redact.fields, self.redact.patterns, env)


def load_config(root: Path) -> Config:
    path = root / FILE_NAME
    if not path.is_file():
        return Config()
    try:
        return Config.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except (tomllib.TOMLDecodeError, ValidationError) as error:
        raise NodeproofError(f"{FILE_NAME} is not valid: {error}") from error


def gemini_api_key(root: Path) -> str:
    """The key from the environment, or from ``.env`` in the project folder."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    key = key or read_env_file(root).get("GEMINI_API_KEY", "")
    if not key:
        raise NodeproofError("Set GEMINI_API_KEY in the environment or in .env. See .env.example")
    return key


def read_env_file(root: Path) -> dict[str, str]:
    path = root / ".env"
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, found, value = line.strip().removeprefix("export ").partition("=")
            if found and not name.startswith("#"):
                values[name.strip()] = value.strip().strip("\"'")
    return values


def load_factory(entrypoint: str, root: Path, paths: Sequence[str] = (".",)) -> GraphFactory:
    """Import ``module:function`` from the project folder, or another folder in ``paths``."""
    module_name, _, name = entrypoint.partition(":")
    if not module_name or not name:
        raise NodeproofError(f"{entrypoint!r} should look like package.module:build_graph")
    for path in reversed(paths):
        folder = str((root / path).resolve())
        if folder not in sys.path:
            sys.path.insert(0, folder)
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        raise NodeproofError(f"Cannot import {module_name}: {error}") from error
    factory = getattr(module, name, None)
    if not callable(factory):
        raise NodeproofError(f"{module_name} has no function named {name}")
    return cast(GraphFactory, factory)
