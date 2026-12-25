"""The small interface between nodeproof and a language model."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from nodeproof.errors import NodeproofError

T = TypeVar("T", bound=BaseModel)


class ModelError(NodeproofError):
    """The model could not be reached, or its reply could not be used."""


class BadReplyError(ModelError):
    """The model answered, but not in the requested form."""


class BudgetExceededError(NodeproofError):
    """The limit on model calls was reached."""


@dataclass(frozen=True)
class ModelReply:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class ModelClient(Protocol):
    @property
    def model(self) -> str: ...

    def generate(self, system: str, prompt: str, schema: dict[str, Any]) -> ModelReply:
        """Return one reply that should be JSON matching ``schema``."""
        ...


class CallBudget:
    """A hard limit on requests, counted before each one is sent."""

    def __init__(self, limit: int) -> None:
        self.limit, self.used = limit, 0
        self._lock = threading.Lock()

    def spend(self) -> None:
        with self._lock:
            if self.used >= self.limit:
                raise BudgetExceededError(f"Stopped at the limit of {self.limit} model calls")
            self.used += 1


def ask(client: ModelClient, system: str, prompt: str, reply_type: type[T]) -> tuple[T, ModelReply]:
    reply = client.generate(system, prompt, reply_type.model_json_schema())
    try:
        return reply_type.model_validate_json(reply.text), reply
    except ValidationError as error:
        raise BadReplyError(f"{client.model} did not return the requested JSON") from error
