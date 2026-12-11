"""Minimal shared dataclasses for the standalone dungeon generator & solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    solution_length: int | None = None
    tags_required: list[str] | None = None


@dataclass
class Solution:
    actions: list[ToolCall]
    tags_required: list[str]
