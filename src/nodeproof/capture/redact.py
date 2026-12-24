"""Best-effort removal of secrets and personal data from encoded values.

The same original always gets the same placeholder within a run, so comparisons still work.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any

from nodeproof.serialize import TAG

EMAIL_DOMAIN = "redacted.example"

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("SECRET", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*-----", re.S)),
    ("SECRET", re.compile(r"\beyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]{8,}")),
    ("SECRET", re.compile(r"(?<=[Bb]earer )[\w.~+/-]{12,}=*")),
    (
        "SECRET",
        re.compile(
            r"\b(?:AIza[\w-]{30,}|sk-[\w-]{16,}|gh[pousr]_\w{20,}|github_pat_\w{20,}"
            r"|xox[abeprs]-[\w-]{10,}|AKIA[A-Z0-9]{16}|(?:sk|rk|pk)_(?:live|test)_\w{10,}"
            r"|lsv2_\w{10,}|glpat-[\w-]{16,})"
        ),
    ),
    ("SECRET", re.compile(r"(?<=://)[^\s/:@]+:[^\s/@]+(?=@)")),
    ("EMAIL", _EMAIL),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CARD", re.compile(r"\b\d(?:[ -]?\d){12,18}\b")),
    (
        "PHONE",
        re.compile(
            r"(?<!\w)(?:\+\d{1,3}[ .-]?(?:\(\d{1,4}\)[ .-]?)?\d{2,4}(?:[ .-]?\d{2,4}){1,4}"
            r"|\(\d{3}\) ?\d{3}[ .-]\d{4}|\d{3}[.-]\d{3}[.-]\d{4})(?!\w)"
        ),
    ),
]

_FIELDS = {
    "password", "passwd", "passphrase", "secret", "token", "apikey", "authorization", "cookie",
    "credentials", "privatekey", "ssn", "email", "phone", "phonenumber", "mobile", "address",
    "street", "postcode", "zipcode", "fullname", "firstname", "lastname", "surname",
    "customername", "username", "dateofbirth", "dob", "cardnumber", "cvv", "iban",
}  # fmt: skip
_FIELD_ENDINGS = ("password", "secret", "token", "apikey", "email", "phone", "address")
_SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL", re.IGNORECASE)
_PLACEHOLDER = re.compile(rf"\[([A-Z]+)_\d+\]|user\d+@{re.escape(EMAIL_DOMAIN)}")
_TOO_COMMON = {"none", "null", "true", "false", "unknown", "test"}


def _luhn(text: str) -> bool:
    digits = [int(c) for c in text if c.isdigit()]
    doubled = [d if i % 2 == 0 else sum(divmod(d * 2, 10)) for i, d in enumerate(digits[::-1])]
    return sum(doubled) % 10 == 0


class Redactor:
    def __init__(
        self,
        fields: list[str] | None = None,
        patterns: list[str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._fields = _FIELDS | {_normal(f) for f in fields or []}
        self._patterns = [("CUSTOM", re.compile(p)) for p in patterns or []] + _PATTERNS
        self._placeholders: dict[str, str] = {}
        self._literals: dict[str, str] = {}
        self._numbers: Counter[str] = Counter()
        self.counts: Counter[str] = Counter()
        for name, value in (os.environ if env is None else env).items():
            if _SECRET_ENV.search(name) and len(value) >= 8 and not os.path.exists(value):
                self._literals[value] = "SECRET"

    def learn(self, data: Any) -> None:
        """Note values held in sensitive fields, so they are also removed from free text."""
        self._walk(data, None, self._learn_text)

    def apply(self, data: Any) -> Any:
        return self._walk(data, None, self._clean_text)

    def __call__(self, data: Any) -> Any:
        self.learn(data)
        return self.apply(data)

    def text(self, text: str) -> str:
        return self._clean_text(text, sensitive=False)

    def _is_sensitive(self, key: Any) -> bool:
        name = _normal(key) if isinstance(key, str) else ""
        return name in self._fields or name.endswith(_FIELD_ENDINGS)

    def _walk(self, data: Any, key: Any, visit: Callable[..., Any], inside: bool = False) -> Any:
        inside = inside or self._is_sensitive(key)
        if isinstance(data, str):
            return visit(data, sensitive=inside)
        if isinstance(data, list):
            return [self._walk(v, None, visit, inside) for v in data]
        if not isinstance(data, dict):
            return data
        if TAG not in data:
            return {
                visit(k, sensitive=False): self._walk(v, k, visit, inside) for k, v in data.items()
            }
        value: Any = data.get("value")
        if data[TAG] == "pairs":
            pairs = [
                [self._walk(k, None, visit), self._walk(v, k, visit, inside)] for k, v in value
            ]
            return {**data, "value": pairs}
        if data[TAG] in ("enum", "datetime", "date", "decimal", "uuid", "bytes"):
            return data
        if data[TAG] == "message":
            # "type" picks the message class, so it must survive.
            return {**data, "value": {**value, "data": self._walk(value["data"], None, visit)}}
        return {**data, "value": self._walk(value, None, visit, inside)}

    def _learn_text(self, text: str, *, sensitive: bool) -> str:
        if sensitive and len(text) >= 4 and text.lower() not in _TOO_COMMON:
            self._literals.setdefault(text, "REDACTED")
        return text

    def _clean_text(self, text: str, *, sensitive: bool) -> str:
        if sensitive and text and not _PLACEHOLDER.fullmatch(text):
            return self._placeholder("EMAIL" if _EMAIL.fullmatch(text) else "REDACTED", text)
        for literal in sorted(self._literals, key=len, reverse=True):
            if literal in text and not _PLACEHOLDER.fullmatch(literal):
                kind = "EMAIL" if _EMAIL.fullmatch(literal) else self._literals[literal]
                pattern = re.compile(rf"(?<!\w){re.escape(literal)}(?!\w)")
                text = self._substitute(pattern, kind, text)
        for kind, pattern in self._patterns:
            text = self._substitute(pattern, kind, text)
        return text

    def _substitute(self, pattern: re.Pattern[str], kind: str, text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            found = match[0]
            if _PLACEHOLDER.fullmatch(found) or (kind == "CARD" and not _luhn(found)):
                return found
            return self._placeholder(kind, found)

        return pattern.sub(replace, text)

    def _placeholder(self, kind: str, original: str) -> str:
        self.counts[kind] += 1
        if original not in self._placeholders:
            self._numbers[kind] += 1
            number = self._numbers[kind]
            self._placeholders[original] = (
                f"user{number}@{EMAIL_DOMAIN}" if kind == "EMAIL" else f"[{kind}_{number}]"
            )
        return self._placeholders[original]


def _normal(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def without_numbers(text: str) -> str:
    """Drop the numbering from placeholders, for comparing text redacted separately."""
    return _PLACEHOLDER.sub(lambda m: f"[{m[1]}]" if m[1] else "[EMAIL]", text)
