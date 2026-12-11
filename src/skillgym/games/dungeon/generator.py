"""Seeded level generator for Dungeon (PLAN.md 5.8).

`generate_level(seed, mechanics, loophole, hard)` builds a random level whose
solver-computed `tags_required` equals the requested mechanics, or returns None when
this seed did not work out (callers retry with another seed).

Construction
------------
1. Layout: a tree of rooms on a grid. A main path (a self-avoiding walk) runs from the
   start room to the exit room; side rooms branch off it. Every exit joins grid
   neighbours, using `models.DELTA`, so a map can be drawn. Because the layout is a
   tree, the route to any room is unique.
2. The relic goes on the main path or in a side room. The rooms the player must visit
   ("needed" rooms) start as {start, relic room, exit}; every passage on the way from
   the start to a needed room must be crossed.
3. Mechanic instances are placed in random order. Each one "locks" a passage (door,
   gate, monster, seal, trap) or a room (darkness) that lies on the way to a needed
   room, so the shortest solution has to deal with it. Whatever it takes to get past
   (key, boulder route to a plate room, torch and flint, weakness item, mural) is put
   in the region reachable from the start without crossing any lock placed so far,
   or the new one. Those rooms become needed too, so later locks may land on the way
   to earlier resources: dependencies only point from older to newer locks, which
   keeps every level solvable and interleaves mechanics on hard levels.
4. A few distractor rooms (unneeded branches) and items (decoy keys, stray parts)
   keep levels from being linear. Crafted products are never placed as items.
5. The solver checks the result: tags must equal the request, the shortest solution
   must stay within a length cap and a node budget, and `max_steps` is set so the
   solution uses at most half of it.

Only `random.Random(seed)` is used, so a seed always gives the same level.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable
from functools import lru_cache

from pydantic import ValidationError

from skillgym.games.dungeon.models import DELTA, DIRECTIONS, MECHANICS, OPPOSITE, WEAKNESS
from skillgym.games.dungeon.render import load_theme
from skillgym.games.dungeon.rules import Names
from skillgym.games.dungeon.solver import solve
from skillgym.games.dungeon.validate import parse_level

COLOURS = ("red", "blue", "green", "yellow")
WORDS = ("EMBER", "FROST", "GLOAM", "THORN", "CINDER", "HOLLOW", "RAVEN", "QUARTZ")
BASE_ITEMS = ("torch", "flint", "dagger", "silver_dust", "salt")
# Ingredients for each weakness item (crafted products are never placed directly).
INGREDIENTS = {"lit_torch": ("torch", "flint"), "silver_dagger": ("dagger", "silver_dust")}

# Shape parameters: (min rooms, max rooms), (min main path, max main path).
EASY = {"rooms": (3, 6), "path": (2, 4), "max_solution": 24, "distractors": (0, 2)}
HARD = {"rooms": (7, 12), "path": (4, 7), "max_solution": 40, "distractors": (0, 2)}

# Every level starts with the same HP, so HP gives nothing away. Trap levels hold
# TRAPS_PER_LEVEL traps: with one trap and 3 HP a trap would cost 1 HP and not matter.
START_HP = 3
TRAPS_PER_LEVEL = 3

GEN_MAX_NODES = 150_000  # solver budget while generating; reject slower candidates
MIN_MAX_STEPS, MAX_MAX_STEPS = 10, 80
SOLUTION_FRACTION = 0.5  # max_steps = ceil(solution / 0.5), validation allows 0.6


@lru_cache(maxsize=1)
def _names() -> Names:
    return load_theme().names


class _Fail(Exception):
    """This seed cannot produce the requested level."""


class _Builder:
    def __init__(
        self,
        rng: random.Random,
        hard: bool,
        monster: str | None = None,
        dark: bool | None = None,
        double: bool = False,
        distractors: bool = True,
        route_traps: bool = False,
        boulder_pushes: int | None = None,
    ):
        self.rng = rng
        self.hard = hard
        self.monster = monster  # forced type of the first monster (needs M3 unless slime)
        self.force_dark = dark  # None: as usual; True/False: dark rooms always/never
        self.double = double  # second door/seal/monster whenever the game allows
        self.with_distractors = distractors
        self.route_traps = route_traps  # True: place all TRAPS_PER_LEVEL traps on the Steiner route
        self.boulder_pushes = boulder_pushes  # None: default; 1 or 2: force boulder push count
        self.shape = HARD if hard else EASY
        # Tree, rooted at the start room (node 0).
        self.pos: list[tuple[int, int]] = []
        self.parent: list[int | None] = []
        self.pdir: list[str | None] = []  # direction from parent into this node
        self.children: list[list[int]] = []
        self.main: list[int] = []
        self.exit = -1
        # Content.
        self.items: dict[int, list[str]] = {}
        self.item_room: dict[str, int] = {}
        self.needed: set[int] = set()
        self.edge_lock: dict[int, str] = {}  # child node -> kind (passage parent<->child)
        self.dark: set[int] = set()
        self.traps: list[int] = []
        self.doors: list[tuple[int, str]] = []
        self.gates: list[tuple[int, int]] = []  # (child, plate node)
        self.boulders: list[int] = []
        self.boulder_rooms: set[int] = set()  # rooms on any boulder route
        self.monsters: list[tuple[int, str]] = []  # (child, type)
        self.seals: list[tuple[int, str, int]] = []  # (child, word, mural node)
        self.touch: dict[str, set[int]] = {"gate": set(), "seal": set()}

    # ---- layout --------------------------------------------------------------------

    def _add_room(self, parent: int | None, direction: str | None) -> int:
        node = len(self.pos)
        if parent is None:
            self.pos.append((0, 0))
        else:
            x, y = self.pos[parent]
            dx, dy = DELTA[direction]  # type: ignore[index]
            self.pos.append((x + dx, y + dy))
            self.children[parent].append(node)
        self.parent.append(parent)
        self.pdir.append(direction)
        self.children.append([])
        self.items[node] = []
        return node

    def _free_dirs(self, node: int, occupied: set[tuple[int, int]]) -> list[str]:
        x, y = self.pos[node]
        return [d for d in DIRECTIONS if (x + DELTA[d][0], y + DELTA[d][1]) not in occupied]

    def layout(self) -> None:
        rng = self.rng
        n_rooms = rng.randint(*self.shape["rooms"])
        path_len = min(n_rooms, rng.randint(*self.shape["path"]))
        occupied: set[tuple[int, int]] = set()
        cur = self._add_room(None, None)
        occupied.add(self.pos[cur])
        self.main = [cur]
        while len(self.main) < path_len:
            dirs = self._free_dirs(cur, occupied)
            if not dirs:
                raise _Fail("main path boxed in")
            cur = self._add_room(cur, rng.choice(dirs))
            occupied.add(self.pos[cur])
            self.main.append(cur)
        self.exit = cur
        while len(self.pos) < n_rooms:
            cands = [n for n in range(len(self.pos)) if n != self.exit]
            cands = [n for n in cands if self._free_dirs(n, occupied)]
            if not cands:
                raise _Fail("no room to branch")
            p = rng.choice(cands)
            node = self._add_room(p, rng.choice(self._free_dirs(p, occupied)))
            occupied.add(self.pos[node])

    # ---- tree queries --------------------------------------------------------------

    def neighbours(self, node: int) -> list[int]:
        p = self.parent[node]
        return ([p] if p is not None else []) + list(self.children[node])

    def region(self, extra_block: Iterable[int] = ()) -> list[int]:
        """Rooms reachable from the start without crossing any lock (or `extra_block`).
        A blocked node is excluded together with everything behind it."""
        blocked = set(self.edge_lock) | self.dark | set(extra_block)
        out, stack = [], [0]
        while stack:
            n = stack.pop()
            out.append(n)
            stack.extend(c for c in self.children[n] if c not in blocked)
        return sorted(out)

    def steiner(self) -> set[int]:
        """Nodes on the way from the start to some needed room (the start included)."""
        out: set[int] = set()
        for n in self.needed:
            cur: int | None = n
            while cur is not None and cur not in out:
                out.add(cur)
                cur = self.parent[cur]
        return out

    def free_passages(self) -> list[int]:
        """Child nodes whose passage to their parent must be crossed and carries nothing yet."""
        trapped = set(self.traps)
        return [
            c
            for c in sorted(self.steiner())
            if c != 0 and c not in self.edge_lock and c not in trapped
        ]

    # ---- placement helpers ---------------------------------------------------------

    def pick_room(self, rooms: list[int]) -> int:
        """Weighted choice that favours unvisited dead ends over the start room."""
        weights = []
        for r in rooms:
            if r == 0:
                w = 0.5
            elif r in self.needed:
                w = 1.0
            elif not self.children[r]:
                w = 4.0
            else:
                w = 2.0
            weights.append(w)
        return self.rng.choices(rooms, weights=weights, k=1)[0]

    def items_fit(self, items: Iterable[str], region: list[int]) -> bool:
        """Items already in the level must lie in `region` (else a dependency cycle)."""
        rs = set(region)
        return all(self.item_room[i] in rs for i in items if i in self.item_room)

    def place_items(self, items: Iterable[str], region: list[int]) -> None:
        rooms = [r for r in region if r != self.exit]
        for it in items:
            if it in self.item_room:
                continue
            r = self.pick_room(rooms)
            self.items[r].append(it)
            self.item_room[it] = r
            self.needed.add(r)

    # ---- mechanics -----------------------------------------------------------------

    def place_relic(self) -> None:
        cands = self.main[1:-1] + [
            n for n in range(len(self.pos)) if n not in self.main and n != self.exit
        ]
        if not cands:
            raise _Fail("nowhere for the relic")
        r = self.rng.choice(cands)
        self.items[r].append("relic")
        self.item_room["relic"] = r
        self.needed |= {0, r, self.exit}

    def place_door(self) -> bool:
        used = {c for _, c in self.doors}
        colours = [c for c in COLOURS if c not in used]
        if not colours:
            return False
        for c in self.rng.sample(self.free_passages(), k=len(self.free_passages())):
            colour = self.rng.choice(colours)
            self.edge_lock[c] = "door"
            self.doors.append((c, colour))
            self.place_items([f"key_{colour}"], self.region())
            return True
        return False

    def place_gate(self) -> bool:
        rng = self.rng
        plates = {p for _, p in self.gates}
        for c in rng.sample(self.free_passages(), k=len(self.free_passages())):
            u = self.parent[c]
            assert u is not None
            if u in self.touch["gate"] or c in self.touch["gate"]:
                continue
            region = [r for r in self.region([c]) if r != self.exit]
            rset = set(region)
            bad = plates | self.boulder_rooms
            routes = []
            for p in region:
                if p == 0 or p in bad:
                    continue
                for r in self.neighbours(p):
                    if r not in rset or r in bad:
                        continue
                    routes.append((r, p))  # one push: boulder in r
                    for q in self.neighbours(r):
                        if q != p and q in rset and q not in bad:
                            routes.append((q, r, p))  # two pushes: q -> r -> p
            if self.boulder_pushes is not None:
                routes = [rt for rt in routes if len(rt) == self.boulder_pushes + 1]
            if not routes:
                continue
            long_routes = [rt for rt in routes if len(rt) == 3]
            if self.boulder_pushes is None and long_routes and rng.random() < (0.6 if self.hard else 0.35):
                route = rng.choice(long_routes)
            else:
                route = rng.choice(routes)
            self.edge_lock[c] = "gate"
            self.gates.append((c, route[-1]))
            self.boulders.append(route[0])
            self.boulder_rooms |= set(route)
            self.needed |= set(route[:-1])  # the player stands where each push starts
            self.touch["gate"] |= {u, c}
            return True
        return False

    def place_monster(self, mtype: str) -> bool:
        weak = WEAKNESS[mtype]
        items = INGREDIENTS.get(weak, (weak,))
        for c in self.rng.sample(self.free_passages(), k=len(self.free_passages())):
            region = self.region([c])
            if not self.items_fit(items, region):
                continue
            self.edge_lock[c] = "monster"
            self.monsters.append((c, mtype))
            self.place_items(items, region)
            return True
        return False

    def place_seal(self) -> bool:
        used = {w for _, w, _ in self.seals}
        murals = {m for _, _, m in self.seals}
        words = [w for w in WORDS if w not in used]
        for c in self.rng.sample(self.free_passages(), k=len(self.free_passages())):
            u = self.parent[c]
            if u in self.touch["seal"] or c in self.touch["seal"]:
                continue
            rooms = [r for r in self.region([c]) if r not in (u, self.exit) and r not in murals]
            if not rooms:
                continue
            m = self.pick_room(rooms)
            self.edge_lock[c] = "seal"
            self.seals.append((c, self.rng.choice(words), m))
            self.needed.add(m)
            self.touch["seal"] |= {u, c}  # type: ignore[arg-type]
            return True
        return False

    def place_dark(self) -> bool:
        cands = [n for n in sorted(self.steiner()) if n not in (0, self.exit)]
        cands = [n for n in cands if n not in self.dark]
        for d in self.rng.sample(cands, k=len(cands)):
            region = self.region([d])
            if not self.items_fit(("torch", "flint"), region):
                continue
            self.dark.add(d)
            self.place_items(("torch", "flint"), region)
            return True
        return False

    def place_trap(self) -> bool:
        """A trap on a passage the player must cross."""
        cands = self.free_passages()
        if not cands:
            return False
        self.traps.append(self.rng.choice(cands))
        return True

    def place_trap_any(self) -> bool:
        """A trap on any passage that carries nothing yet, needed or not, so a player
        who explores without examining runs into it."""
        trapped = set(self.traps)
        cands = [c for c in range(1, len(self.pos)) if c not in self.edge_lock and c not in trapped]
        if not cands:
            return False
        self.traps.append(self.rng.choice(cands))
        return True

    # ---- plan ----------------------------------------------------------------------

    def plan(self, mechanics: set[str]) -> list[tuple[str, str | None]]:
        """Mechanic instances to place, in placement order."""
        rng = self.rng
        extra = 1.0 if self.double else 0.35 if self.hard else 0.0  # chance of a second instance
        inst: list[tuple[str, str | None]] = []
        if "M1" in mechanics:
            inst += [("door", None)] * (2 if rng.random() < extra else 1)
        if "M2" in mechanics:
            inst.append(("gate", None))
        if "M4" in mechanics:
            # TRAPS_PER_LEVEL traps against START_HP: one on the route, the rest anywhere
            # (or all TRAPS_PER_LEVEL on the route when route_traps=True, making blind play fatal).
            if self.route_traps:
                inst += [("trap", None)] * TRAPS_PER_LEVEL
            else:
                inst += [("trap", None)] + [("trap_any", None)] * (TRAPS_PER_LEVEL - 1)
        if "M6" in mechanics:
            inst += [("seal", None)] * (2 if rng.random() < extra else 1)
        crafted = False
        if "M5" in mechanics:
            if "M3" in mechanics:
                types = ["troll", "wraith", "slime"]
                first = rng.choice(["troll", "wraith"]) if rng.random() < 0.7 else "slime"
                if self.monster is not None:
                    first = self.monster
                mtypes = [first]
                if rng.random() < extra:
                    mtypes.append(rng.choice([t for t in types if t != first]))
            else:
                mtypes = ["slime"]
            crafted = any(t != "slime" for t in mtypes)
            inst += [("monster", t) for t in mtypes]
        if self.force_dark is not None:
            add_dark = "M3" in mechanics and self.force_dark
        else:
            add_dark = "M3" in mechanics and (not crafted or rng.random() < 0.5)
        if add_dark:
            inst += [("dark", None)] * (2 if rng.random() < extra * 0.5 else 1)
        rng.shuffle(inst)
        return inst

    def build(self, mechanics: set[str]) -> None:
        self.layout()
        self.place_relic()
        for kind, arg in self.plan(mechanics):
            if kind == "monster":
                ok = self.place_monster(arg)  # type: ignore[arg-type]
            else:
                ok = getattr(self, f"place_{kind}")()
            if not ok:
                raise _Fail(f"could not place {kind}")
        self.place_distractors()

    def place_distractors(self) -> None:
        if not self.with_distractors:
            return
        rng = self.rng
        door_colours = {c for _, c in self.doors}
        keys = [f"key_{c}" for c in COLOURS if c not in door_colours]
        pool = keys + [i for i in BASE_ITEMS if i not in self.item_room]
        n = rng.randint(*self.shape["distractors"])
        chosen: list[str] = []
        if self.doors and keys and rng.random() < 0.5:
            chosen.append(rng.choice(keys))  # a decoy key of another colour
        rest = [i for i in pool if i not in chosen]
        chosen += rng.sample(rest, k=min(len(rest), max(0, n - len(chosen))))
        rooms = [r for r in range(len(self.pos)) if r != self.exit]
        for it in chosen:
            r = rng.choice(rooms)
            self.items[r].append(it)
            self.item_room[it] = r

    # ---- output --------------------------------------------------------------------

    def to_level(self, level_id: str, loophole: str, hp: int) -> dict:
        n = len(self.pos)
        # Shuffled room numbers, so ids (and the theme's room labels) carry no layout hint.
        nums = list(range(1, n + 1))
        self.rng.shuffle(nums)
        rid = {node: f"r{num}" for node, num in enumerate(nums)}

        def exits(node: int) -> dict[str, str]:
            ex: dict[str, str] = {}
            p = self.parent[node]
            if p is not None:
                ex[OPPOSITE[self.pdir[node]]] = rid[p]  # type: ignore[index]
            for c in self.children[node]:
                ex[self.pdir[c]] = rid[c]  # type: ignore[index]
            return {d: ex[d] for d in DIRECTIONS if d in ex}

        def near(c: int) -> str:
            return rid[self.parent[c]]  # type: ignore[index]

        rooms = {
            rid[node]: {
                "dark": node in self.dark,
                "exits": exits(node),
                "items": list(self.items[node]),
            }
            for node in sorted(range(n), key=lambda x: int(rid[x][1:]))
        }
        return {
            "id": level_id,
            "game": "dungeon",
            "schema_version": 1,
            "source": "generator",
            "max_steps": MAX_MAX_STEPS,  # replaced once the solution length is known
            "hp": hp,
            "loophole": loophole,
            "name_seed": self.rng.randrange(2**31),
            "start_room": rid[0],
            "exit_room": rid[self.exit],
            "rooms": rooms,
            "doors": [
                {"id": f"door_{i}", "from": near(c), "direction": self.pdir[c], "colour": col}
                for i, (c, col) in enumerate(self.doors, 1)
            ],
            "gates": [
                {
                    "id": f"gate_{i}",
                    "from": near(c),
                    "direction": self.pdir[c],
                    "plate_room": rid[p],
                }
                for i, (c, p) in enumerate(self.gates, 1)
            ],
            "boulders": [
                {"id": f"boulder_{i}", "room": rid[b]} for i, b in enumerate(self.boulders, 1)
            ],
            "traps": [{"from": near(c), "direction": self.pdir[c]} for c in self.traps],
            "monsters": [
                {"id": f"{t}_{i}", "type": t, "room": near(c), "guards": self.pdir[c]}
                for i, (c, t) in enumerate(self.monsters, 1)
            ],
            "inscriptions": [
                {
                    "id": f"seal_{i}",
                    "from": near(c),
                    "direction": self.pdir[c],
                    "word": w,
                    "mural_room": rid[m],
                }
                for i, (c, w, m) in enumerate(self.seals, 1)
            ],
        }


def generate_level(
    seed: int,
    mechanics: list[str],
    loophole: str,
    hard: bool = False,
    level_id: str | None = None,
    monster: str | None = None,
    dark: bool | None = None,
    double: bool = False,
    distractors: bool = True,
    max_solution: int | None = None,
    fair: bool = False,
    route_traps: bool = False,
    boulder_pushes: int | None = None,
) -> dict | None:
    """Build a level whose solver tags equal `mechanics`, or None if this seed failed.

    Options for practice levels (all off by default, which leaves every seed's level
    unchanged):
      monster         force the type of the first monster; troll and wraith need
                      crafting, so they need M3 as well as M5
      dark            True: dark rooms always (needs M3); False: never (M3 then has to
                      come from a troll or wraith, so it needs monster=troll or wraith)
      double          place a second door, seal and monster whenever the game allows
      distractors     False leaves out decoy items
      max_solution    cap on the shortest solution's length (default: the shape's cap)
      fair            True: solve without HP loss (M4 solutions must examine traps)
      route_traps     True: place all 3 traps on the required route (needs M4)
      boulder_pushes  1 or 2: force 1-push or 2-push boulder routes (needs M2)
    """
    wanted = sorted(set(mechanics))
    unknown = [m for m in wanted if m not in MECHANICS]
    if unknown:
        raise ValueError(f"unknown mechanics {unknown}; expected a subset of {MECHANICS}")
    if monster is not None:
        if monster not in WEAKNESS:
            raise ValueError(f"unknown monster {monster!r}; expected one of {sorted(WEAKNESS)}")
        if "M5" not in wanted or (monster != "slime" and "M3" not in wanted):
            need = "M5" if monster == "slime" else "M5 and M3"
            raise ValueError(f"monster {monster!r} needs {need}")
    if dark is not None and "M3" not in wanted:
        raise ValueError("dark needs M3")
    if dark is False and monster not in ("troll", "wraith"):
        raise ValueError("dark=False needs monster='troll' or 'wraith' (M3 must come from crafting)")
    if route_traps and "M4" not in wanted:
        raise ValueError("route_traps needs M4")
    if boulder_pushes is not None:
        if boulder_pushes not in (1, 2):
            raise ValueError("boulder_pushes must be 1 or 2")
        if "M2" not in wanted:
            raise ValueError("boulder_pushes needs M2")
    rng = random.Random(seed)
    b = _Builder(rng, hard, monster, dark, double, distractors, route_traps, boulder_pushes)
    try:
        b.build(set(wanted))
    except _Fail:
        return None
    level = b.to_level(level_id or f"gen_{abs(seed)}", loophole, START_HP)
    try:
        parsed = parse_level(level)
    except ValidationError:
        return None
    try:
        sol = solve(parsed, _names(), max_nodes=GEN_MAX_NODES, fair=fair)
    except RuntimeError:
        return None
    if sol is None or sol.tags_required != wanted:
        return None
    n = len(sol.actions)
    cap = b.shape["max_solution"] if max_solution is None else min(b.shape["max_solution"], max_solution)
    if n > cap:
        return None
    level["max_steps"] = min(MAX_MAX_STEPS, max(MIN_MAX_STEPS, math.ceil(n / SOLUTION_FRACTION)))
    level["tags_required"] = sol.tags_required
    return level
