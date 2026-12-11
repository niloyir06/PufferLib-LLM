"""Repository paths. The package is used as an editable install from the repo."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
THEMES = ROOT / "themes"
LEVELS = ROOT / "levels"
PROMPTS = ROOT / "prompts"
