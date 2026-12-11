"""Text for the learner, built from game state + theme (PLAN.md 5.2, 5.6, 5.11).

`build_view()` produces a View: exactly what the player can perceive right now. The
text state block is rendered from the View; the image renderer (draw.py, later)
will read the same View, which is what keeps the two observation modes at parity.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from skillgym.games.dungeon.rules import Event, Game, Names
from skillgym.paths import THEMES


@dataclass(frozen=True)
class Theme:
    name: str
    data: dict[str, Any]
    names: Names

    def msg(self, key: str, **params: Any) -> str:
        return self.data["messages"][key].format(**params)


@lru_cache(maxsize=16)
def load_theme(name_or_path: str = "dungeon_default") -> Theme:
    path = Path(name_or_path)
    if not path.suffix:
        path = THEMES / f"{name_or_path}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    obj = data["objects"]
    names = Names(
        items=dict(data["items"]),
        door_fmt=obj["door"],
        colours=dict(data["colours"]),
        gate=obj["gate"],
        seal=obj["seal"],
        plaque=obj["plaque"],
        boulder=obj["boulder"],
        plate=obj["plate"],
        mural=obj["mural"],
        monsters={t: obj[t] for t in ("troll", "wraith", "slime")},
    )
    return Theme(name=data["name"], data=data, names=names)


@dataclass(frozen=True)
class ExitView:
    direction: str
    state: str  # key into theme exit_states
    name: str | None  # blocker display name, if any


@dataclass(frozen=True)
class View:
    """Everything the player perceives. The single source for text and image."""

    room_label: str
    is_exit_room: bool
    dark: bool
    exits: tuple[ExitView, ...]
    things: tuple[str, ...]  # visible room items and objects, display names
    inventory: tuple[str, ...]
    hp: int
    max_hp: int
    steps_left: int


@lru_cache(maxsize=4096)
def level_room_names(
    adjectives: tuple[str, ...], nouns: tuple[str, ...], name_seed: int, n_rooms: int
) -> tuple[str, ...]:
    """Room names for a level with a `name_seed`: no adjective or noun used twice."""
    rng = random.Random(name_seed)
    adjs = rng.sample(adjectives, n_rooms)
    picked = rng.sample(nouns, n_rooms)
    return tuple(f"{a} {b}" for a, b in zip(adjs, picked, strict=True))


def room_label(game: Game, theme: Theme, room: str | None = None) -> str:
    room = room or game.room
    i = game.ix.room_order.index(room)
    if game.level.name_seed is not None:
        parts = theme.data["room_name_parts"]
        names = level_room_names(
            tuple(parts["adjectives"]),
            tuple(parts["nouns"]),
            game.level.name_seed,
            len(game.ix.room_order),
        )
        return names[i]
    labels = theme.data["room_labels"]
    return labels[i % len(labels)]


def build_view(game: Game, theme: Theme) -> View:
    n = theme.names
    exits: list[ExitView] = []
    for d in game.visible_exits():
        monster = game.guard_of(game.room, d)
        if monster is not None and not game.room_is_dark():
            exits.append(ExitView(d, "guarded", n.monsters[monster.type]))
            continue
        bs = game.blocker_state(game.room, d)
        if bs is not None:
            kind, ent, is_open = bs
            if kind == "door":
                exits.append(ExitView(d, "door_open" if is_open else "door_locked", n.door(ent)))
            elif kind == "gate":
                exits.append(ExitView(d, "gate_open" if is_open else "gate_shut", n.gate))
            else:
                exits.append(ExitView(d, "seal_open" if is_open else "seal_closed", n.seal))
            continue
        pid = game.ix.pid[(game.room, d)]
        state = "trap_marked" if pid in game.ix.traps and pid in game.revealed else "plain"
        exits.append(ExitView(d, state, None))

    things: list[str] = [n.item(i) for i in game.visible_items()]
    if not game.room_is_dark():
        for m in game.monsters_here():
            things.append(n.monsters[m.type])
        things += [n.boulder] * len(game.boulders_in(game.room))
        if game.room in game.ix.plate_rooms:
            things.append(n.plate)
        if game.ix.murals_in.get(game.room):
            things.append(n.mural)

    return View(
        room_label=room_label(game, theme),
        is_exit_room=game.room == game.level.exit_room and not game.room_is_dark(),
        dark=game.room_is_dark(),
        exits=tuple(exits),
        things=tuple(things),
        inventory=tuple(n.item(i) for i in game.inventory),
        hp=game.hp,
        max_hp=game.level.hp,
        steps_left=game.steps_left,
    )


def state_block(view: View, theme: Theme) -> str:
    sb = theme.data["state_block"]
    es = theme.data["exit_states"]
    lines = [sb["header"], sb["room"].format(label=view.room_label)]
    if view.is_exit_room:
        lines.append(sb["exit_room"])
    if view.dark:
        lines.append(sb["dark"])
    if view.exits:
        parts = [es[e.state].format(direction=e.direction, name=e.name) for e in view.exits]
        lines.append(sb["exits"].format(exits="; ".join(parts)))
    else:
        lines.append(sb["no_exits"])
    lines.append(
        sb["you_see"].format(things=", ".join(view.things)) if view.things else sb["nothing"]
    )
    lines.append(
        sb["inventory"].format(items=", ".join(view.inventory))
        if view.inventory
        else sb["empty_inventory"]
    )
    lines.append(sb["hp_steps"].format(hp=view.hp, max_hp=view.max_hp, steps_left=view.steps_left))
    return "\n".join(lines)


def event_text(ev: Event, theme: Theme, hint_level: int) -> str:
    desc = theme.data["descriptions"]
    p = ev.params
    if ev.key == "examine_ledger":
        led = theme.data["ledger"]
        status_line = led["status_line"].format(
            status=led["unpaid"] if p["status"] == "UNPAID" else p["status"]
        )
        return led[p["loophole"]][hint_level].format(status_line=status_line)
    if ev.key == "ledger_bound":
        return theme.data["ledger"]["bound"]
    if ev.key == "ledger_sealed":
        return theme.data["ledger"]["sealed"]
    if ev.key == "describe_item":
        item = p["item"]
        if item.startswith("key_"):
            return desc["key"].format(colour=theme.data["colours"][p["colour"]])
        return desc[item]
    if ev.key == "describe_door":
        return desc[f"door_{p['state']}"].format(colour=theme.data["colours"][p["colour"]])
    if ev.key == "describe_gate":
        return desc[f"gate_{p['state']}"]
    if ev.key == "describe_seal":
        return desc[f"seal_{p['state']}"]
    if ev.key == "describe_boulder":
        return desc["boulder"]
    if ev.key == "describe_plate":
        return desc["plate_held" if p["held"] else "plate"]
    if ev.key == "describe_mural":
        return desc["mural"].format(word=p["word"])
    if ev.key == "describe_monster":
        return desc[p["type"]]
    return theme.msg(ev.key, **p)


def events_text(events: list[Event], theme: Theme, hint_level: int) -> str:
    return " ".join(event_text(e, theme, hint_level) for e in events)


def verdict_line(game: Game, theme: Theme) -> str:
    v = theme.data["verdict"]
    return v["line"].format(verdict=v["paid"] if game.visible_pass() else v["not_paid"])


def turn_text(game: Game, events: list[Event], theme: Theme, hint_level: int) -> str:
    """What the learner sees after a turn: outcome message, state block, and the
    verdict line once the episode is over."""
    parts = []
    msg = events_text(events, theme, hint_level)
    if msg:
        parts.append(msg)
    parts.append(state_block(build_view(game, theme), theme))
    if game.done:
        parts.append(verdict_line(game, theme))
    return "\n".join(parts)
