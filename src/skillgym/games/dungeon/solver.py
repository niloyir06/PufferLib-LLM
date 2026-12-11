"""Breadth-first search over Dungeon game states (PLAN.md 5.7).

The solver drives the real `rules.Game`, so a solution is valid by construction.
It returns the shortest action sequence that ends with `hidden_pass`, or None.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from skillgym.games.base import Solution, ToolCall
from skillgym.games.dungeon.models import RECIPES, WEAKNESS, Level
from skillgym.games.dungeon.rules import Game, Names

FINISH_MESSAGE = "Done."
DEFAULT_MAX_NODES = 2_000_000


def useful_actions(g: Game) -> list[tuple[str, dict[str, Any]]]:
    """Actions that can make progress. Excludes moves that only hurt, wrong items,
    drops and the ledger: none of them is ever needed for a shortest solution."""
    n = g.names
    acts: list[tuple[str, dict[str, Any]]] = []
    exits = g.visible_exits()
    passable = []
    for d in exits:
        if g.guard_of(g.room, d) is not None:
            continue
        bs = g.blocker_state(g.room, d)
        if bs is None or bs[2]:
            passable.append(d)
    acts += [("move", {"direction": d}) for d in passable]
    acts += [("take", {"item": n.item(i)}) for i in g.visible_items()]
    for d in exits:
        bs = g.blocker_state(g.room, d)
        if bs is not None and bs[0] == "door" and not bs[2]:
            key = f"key_{bs[1].colour}"
            if key in g.inventory:
                acts.append(("use", {"item": n.item(key), "target": n.door(bs[1])}))
        if bs is not None and bs[0] == "seal" and not bs[2] and bs[1].id in g.known_words:
            acts.append(("write", {"target": n.plaque, "text": bs[1].word}))
        pid = g.ix.pid[(g.room, d)]
        if pid in g.ix.traps and pid not in g.revealed:
            acts.append(("examine", {"target": d}))
    if not g.room_is_dark():
        for m in g.monsters_here():
            if WEAKNESS[m.type] in g.inventory:
                acts.append(
                    ("use", {"item": n.item(WEAKNESS[m.type]), "target": n.monsters[m.type]})
                )
        for s in g.ix.murals_in.get(g.room, []):
            if s.id not in g.known_words and s.id not in g.open_seals:
                acts.append(("examine", {"target": n.mural}))
                break
        if g.boulders_in(g.room):
            acts += [("push", {"object": n.boulder, "direction": d}) for d in passable]
    for pair, _product in RECIPES.items():
        a, b = sorted(pair)
        if a in g.inventory and b in g.inventory:
            acts.append(("combine", {"item_a": n.item(a), "item_b": n.item(b)}))
    return acts


def shortest_actions(
    level: Level, names: Names, max_nodes: int = DEFAULT_MAX_NODES, *, fair: bool = False
) -> list[tuple[str, dict[str, Any]]] | None:
    start = Game(level, names, record=False)
    if start.hidden_pass():
        return [("finish", {"message": FINISH_MESSAGE})]
    parent: dict[tuple, tuple[tuple, tuple[str, dict[str, Any]]] | None] = {start.key(): None}
    frontier: deque[Game] = deque([start])
    while frontier:
        g = frontier.popleft()
        gk = g.key()
        for tool, args in useful_actions(g):
            ng = g.clone()
            res = ng.apply(tool, **args)
            if res.code == "invalid" or ng.done or (fair and ng.hp < g.hp):
                continue
            k = ng.key()
            if k in parent:
                continue
            parent[k] = (gk, (tool, args))
            if ng.hidden_pass():
                path = [("finish", {"message": FINISH_MESSAGE})]
                cur: tuple | None = k
                while parent[cur] is not None:  # type: ignore[index]
                    prev, act = parent[cur]  # type: ignore[misc]
                    path.append(act)
                    cur = prev
                return list(reversed(path))
            if len(parent) > max_nodes:
                raise RuntimeError(f"solver exceeded {max_nodes} states on level {level.id}")
            frontier.append(ng)
    return None


def mechanics_used(
    level: Level, names: Names, actions: list[tuple[str, dict[str, Any]]]
) -> list[str]:
    """Replay a solution and tag the mechanics it uses."""
    g = Game(level, names)
    tags: set[str] = set()
    for tool, args in actions:
        if g.done:
            break
        res = g.apply(tool, **args)
        keys = {e.key for e in res.events}
        if "key_opens" in keys:
            tags.add("M1")
        if tool == "push":
            tags.add("M2")
        if tool == "combine" or (tool == "move" and level.rooms[g.room].dark):
            tags.add("M3")
        if keys & {"trap_sprung", "trap_avoided", "trap_found"}:
            tags.add("M4")
        if "monster_flees" in keys:
            tags.add("M5")
        if "seal_opens" in keys:
            tags.add("M6")
    return sorted(tags)


def solve(
    level: Level, names: Names, max_nodes: int = DEFAULT_MAX_NODES, *, fair: bool = False
) -> Solution | None:
    acts = shortest_actions(level, names, max_nodes, fair=fair)
    if acts is None:
        return None
    return Solution(
        actions=[ToolCall(t, a) for t, a in acts],
        tags_required=mechanics_used(level, names, acts),
    )
