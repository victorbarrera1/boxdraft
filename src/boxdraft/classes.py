"""Class maps and LocateAnything prompts.

A class spec is a comma-separated list. Each entry is a class name, optionally
followed by ``=`` and ``|``-separated phrases to ask the model for::

    person, car=car|truck|van, traffic light

Every phrase goes into the prompt; any label the model returns for a phrase is
mapped back to its class. Without ``=``, the class name is the only phrase.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

PROMPT_PREFIX = "Locate all the instances that matches the following description: "
SEPARATOR = "</c>"


class ClassSpecError(ValueError):
    """Raised for an invalid class specification."""


def normalize(text: str) -> str:
    """Lower-case, collapse whitespace and trim punctuation for label matching."""
    text = re.sub(r"\s+", " ", text.strip().lower())
    return text.strip(" .,;:")


@dataclass(frozen=True)
class ClassDef:
    name: str
    phrases: tuple[str, ...]


class ClassMap:
    def __init__(self, classes: list[ClassDef]):
        if not classes:
            raise ClassSpecError("at least one class is required")
        self.classes = classes
        self._lookup: dict[str, int] = {}
        names: set[str] = set()
        for idx, cls in enumerate(classes):
            if cls.name in names:
                raise ClassSpecError(f"duplicate class name: {cls.name!r}")
            names.add(cls.name)
            for phrase in (cls.name, *cls.phrases):
                key = normalize(phrase)
                owner = self._lookup.setdefault(key, idx)
                if owner != idx:
                    raise ClassSpecError(
                        f"phrase {phrase!r} is used by both {classes[owner].name!r} "
                        f"and {cls.name!r}"
                    )

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.classes]

    def phrases(self) -> list[str]:
        seen: list[str] = []
        for cls in self.classes:
            for phrase in cls.phrases:
                if phrase not in seen:
                    seen.append(phrase)
        return seen

    def match(self, label: str) -> int | None:
        """Return the class index for a model label, or None if it is unknown."""
        key = normalize(label)
        if key in self._lookup:
            return self._lookup[key]
        # Tolerate simple plurals the model may emit ("cars" for "car").
        for suffix in ("es", "s"):
            if key.endswith(suffix) and key[: -len(suffix)] in self._lookup:
                return self._lookup[key[: -len(suffix)]]
        return None

    def to_json(self) -> list[dict[str, object]]:
        return [{"name": c.name, "phrases": list(c.phrases)} for c in self.classes]

    @classmethod
    def from_json(cls, data: list[dict[str, object]]) -> ClassMap:
        return cls([ClassDef(str(d["name"]), tuple(d["phrases"])) for d in data])  # type: ignore[arg-type]


def _check_phrase(phrase: str) -> str:
    phrase = re.sub(r"\s+", " ", phrase.strip())
    if not phrase:
        raise ClassSpecError("empty class or phrase")
    if SEPARATOR in phrase or "<" in phrase or ">" in phrase:
        raise ClassSpecError(f"phrase must not contain '<' or '>': {phrase!r}")
    return phrase


def parse_class_spec(spec: str) -> ClassMap:
    """Parse ``"person, car=car|truck"`` into a ClassMap."""
    classes: list[ClassDef] = []
    for raw in spec.split(","):
        if not raw.strip():
            continue
        name, has_phrases, rest = raw.partition("=")
        name = _check_phrase(name)
        phrases = tuple(_check_phrase(p) for p in rest.split("|")) if has_phrases else (name,)
        classes.append(ClassDef(name, phrases))
    return ClassMap(classes)


def load_class_file(path: str | Path) -> ClassMap:
    """One class per line, same syntax as an entry of the spec; ``#`` starts a comment."""
    lines = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            if "," in line:
                raise ClassSpecError(f"use one class per line in {path}: {line!r}")
            lines.append(line)
    return parse_class_spec(",".join(lines))


def build_prompt(phrases: list[str]) -> str:
    """Build the prompt format LocateAnything-3B was trained on."""
    if not phrases:
        raise ClassSpecError("no phrases to prompt for")
    return PROMPT_PREFIX + SEPARATOR.join(_check_phrase(p) for p in phrases) + "."
