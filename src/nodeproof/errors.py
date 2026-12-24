"""Errors that nodeproof raises on purpose."""

from __future__ import annotations


class NodeproofError(Exception):
    """Base class. The message is meant to be shown to the user."""


class UnsupportedGraphError(NodeproofError):
    """The graph uses something this version cannot record or replay faithfully."""


class UnrecordedCallError(NodeproofError):
    """Replay reached a model or tool call that was never recorded."""


class BlockedSideEffectError(NodeproofError):
    """Replay reached the network or started a program outside an allowed tool."""


class UnreplayableValueError(NodeproofError):
    """A recorded value could not be saved in a form that can be rebuilt."""
