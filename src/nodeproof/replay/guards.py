"""Stops replayed code from reaching the network or starting programs.

This is a safety net for mistakes, not a sandbox. Native extensions that open their own
sockets are not seen, and neither are file or database writes.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from nodeproof.errors import BlockedSideEffectError

_BLOCKED = {
    "socket.connect": "open a network connection",
    "socket.sendto": "send network data",
    "socket.sendmsg": "send network data",
    "socket.getaddrinfo": "look up a network address",
    "socket.gethostbyname": "look up a network address",
    "socket.gethostbyaddr": "look up a network address",
    "subprocess.Popen": "start a program",
    "os.system": "start a program",
    "os.exec": "start a program",
    "os.posix_spawn": "start a program",
    "os.spawn": "start a program",
    "os.startfile": "start a program",
}

_guard: Guard | None = None
_hook_installed = False
_allowed: ContextVar[bool] = ContextVar("nodeproof_side_effects_allowed", default=False)


class Guard:
    """Remembers the first blocked attempt, in case the agent swallows the exception."""

    violation: BlockedSideEffectError | None = None


def _hook(event: str, args: tuple[Any, ...]) -> None:
    if _guard is None or event not in _BLOCKED or _allowed.get():
        return
    if event == "socket.connect" and _is_socketpair():
        return
    error = BlockedSideEffectError(
        f"Replay stopped: the agent tried to {_BLOCKED[event]}. Wrap the function that does this "
        "with @nodeproof.record_tool or @nodeproof.record_model, then capture again"
    )
    _guard.violation = _guard.violation or error
    raise error


def _is_socketpair() -> bool:
    """On Windows, asyncio starts by connecting a socket to itself."""
    frame = sys._getframe(2)
    for _ in range(3):
        if frame.f_code.co_name in ("socketpair", "_fallback_socketpair"):
            return frame.f_globals.get("__name__") == "socket"
        if frame.f_back is None:
            return False
        frame = frame.f_back
    return False


@contextmanager
def block_side_effects() -> Iterator[Guard]:
    global _guard, _hook_installed
    if not _hook_installed:
        sys.addaudithook(_hook)  # cannot be removed, so it checks _guard each time
        _hook_installed = True
    previous, _guard = _guard, Guard()
    try:
        yield _guard
    finally:
        _guard = previous


@contextmanager
def allow_side_effects() -> Iterator[None]:
    token = _allowed.set(True)
    try:
        yield
    finally:
        _allowed.reset(token)
