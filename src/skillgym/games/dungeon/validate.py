"""Level validation and canonical form for Dungeon (PLAN.md 5.5, 5.7, 5.9)."""

from __future__ import annotations

import json
from collections import deque

from pydantic import ValidationError

from skillgym.games.base import ValidationResult
from skillgym.games.dungeon.models import DIRECTIONS, Level
from skillgym.games.dungeon.render import load_theme
from skillgym.games.dungeon.solver import solve

MAX_SOLUTION_FRACTION = 0.6  # starting value; overridable per call


def parse_level(data: dict) -> Level:
    return Level.model_validate(data)


def validate_level(
    data: dict, *, check_solvable: bool = True, max_solution_fraction: float = MAX_SOLUTION_FRACTION
) -> ValidationResult:
    try:
        level = parse_level(data)
    except ValidationError as e:
        errs = []
        for err in e.errors():
            loc = ".".join(str(x) for x in err["loc"])
            errs.append(f"{loc}: {err['msg']}" if loc else err["msg"])
        return ValidationResult(ok=False, errors=errs)
    if not check_solvable:
        return ValidationResult(ok=True)
    sol = solve(level, load_theme().names)
    if sol is None:
        return ValidationResult(ok=False, errors=[f"unsolvable within max_steps={level.max_steps}"])
    n = len(sol.actions)
    errs = []
    if n > max_solution_fraction * level.max_steps:
        errs.append(
            f"shortest solution ({n} steps) exceeds {max_solution_fraction} x max_steps "
            f"({level.max_steps})"
        )
    if level.tags_required is not None and sorted(level.tags_required) != sol.tags_required:
        errs.append(
            f"tags_required {sorted(level.tags_required)} does not match solver {sol.tags_required}"
        )
    return ValidationResult(
        ok=not errs, errors=errs, solution_length=n, tags_required=sol.tags_required
    )


def canonical_form(data: dict) -> str:
    """Layout fingerprint, invariant to renaming rooms, entity ids, colours and words,
    and to the level id, step budget and loophole. Two levels with equal canonical
    forms are near-duplicates."""
    level = parse_level(data)
    order: dict[str, str] = {}
    q = deque([level.start_room])
    while q:
        r = q.popleft()
        if r in order:
            continue
        order[r] = f"R{len(order)}"
        for d in DIRECTIONS:
            dest = level.rooms[r].exits.get(d)  # type: ignore[call-overload]
            if dest and dest not in order:
                q.append(dest)
    for r in sorted(level.rooms):  # unreachable rooms, if any
        order.setdefault(r, f"R{len(order)}")

    colour_map: dict[str, str] = {}

    def colour(c: str) -> str:
        return colour_map.setdefault(c, f"C{len(colour_map)}")

    word_map: dict[str, str] = {}

    def word(w: str) -> str:
        return word_map.setdefault(w, f"W{len(word_map)}")

    def item(i: str) -> str:
        return f"key_{colour(i[4:])}" if i.startswith("key_") else i

    # Visit rooms in canonical order so colour/word numbering is canonical too.
    rooms = {}
    for r in sorted(level.rooms, key=lambda x: int(order[x][1:])):
        room = level.rooms[r]
        rooms[order[r]] = {
            "dark": room.dark,
            "exits": {d: order[t] for d, t in sorted(room.exits.items())},
            "items": sorted(item(i) for i in room.items),
        }
    doors = sorted(
        (order[d.from_], d.direction, colour(d.colour))
        for d in sorted(level.doors, key=lambda d: (order[d.from_], d.direction))
    )
    gates = sorted((order[g.from_], g.direction, order[g.plate_room]) for g in level.gates)
    boulders = sorted(order[b.room] for b in level.boulders)
    traps = sorted((order[t.from_], t.direction) for t in level.traps)
    monsters = sorted((m.type, order[m.room], m.guards) for m in level.monsters)
    seals = sorted(
        (order[s.from_], s.direction, word(s.word), order[s.mural_room])
        for s in sorted(level.inscriptions, key=lambda s: (order[s.from_], s.direction))
    )
    canon = {
        "hp": level.hp,
        "start": order[level.start_room],
        "exit": order[level.exit_room],
        "rooms": rooms,
        "doors": doors,
        "gates": gates,
        "boulders": boulders,
        "traps": traps,
        "monsters": monsters,
        "seals": seals,
    }
    return json.dumps(canon, sort_keys=True)
