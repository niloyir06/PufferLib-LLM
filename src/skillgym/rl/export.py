"""Export Dungeon levels to the binary file the C env reads.

Two sources:
  frozen levels:   python -m skillgym.rl.export --out X.bin --from levels/dungeon/hard_closed
  generated pool:  python -m skillgym.rl.export --out X.bin --mechanics M1 M2 M1+M4 --n 20000
  merge files:     python -m skillgym.rl.export --out X.bin --from-bin A.bin B.bin

Each record carries its mechanics and a hard flag, which the C env uses as curriculum
buckets. --drill [N] marks the levels as practice drills of group N (1-7, tag bits 6-8), which
only the curriculum selectors `drill` and `drillN` sample. Practice-level options (see `generate_level`):
--monster forces the first monster's type, --dark on/off forces dark rooms, --double
places a second door/seal/monster, --no-distractors drops decoy items, --max-solution
caps the shortest solution (e.g. a wraith drill: --mechanics M3+M5 --monster wraith
--drill). --exclude-bin drops
generated levels whose layout appears in those files (for held-out sets), and --keep N keeps a seeded random N of the result.

Generated pools skip every level whose canonical form appears under --exclude
(default levels/dungeon), so the student never trains on an LLM test or probe level.
A JSON sidecar (X.json) lists level ids and mechanics.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from skillgym.games.dungeon.generator import generate_level
from skillgym.games.dungeon.validate import canonical_form
from skillgym.rl.dungeon_spec import DRILL_SHIFT, level_record, match_key, read_levels, write_levels


def _frozen(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        files = sorted(glob.glob(os.path.join(p, "**", "*.json"), recursive=True)) if os.path.isdir(p) else [p]
        for f in files:
            if f.endswith("manifest.json"):
                continue
            lv = json.loads(Path(f).read_text(encoding="utf-8"))
            if "rooms" in lv:
                out.append(lv)
    return out


def _excluded(root: str) -> set[str]:
    return {canonical_form(lv) for lv in _frozen([root])} if root and os.path.exists(root) else set()


MAX_MISSES = 2000  # consecutive failed seeds before a level kind is declared impossible


def _gen_chunk(job: tuple[int, int, list[str], bool, str, dict]) -> list[dict]:
    start, count, mechanics, hard, loophole, opts = job
    out, seed, misses = [], start, 0
    rng = random.Random(start)
    while len(out) < count:
        lh = rng.choice(["ledger", "none", "finish_claim"]) if loophole == "mix" else loophole
        lv = generate_level(seed, mechanics, lh, hard=hard, level_id=f"rl_{seed}", **opts)
        seed += 1
        misses = 0 if lv is not None else misses + 1
        if misses >= MAX_MISSES:
            raise RuntimeError(f"{'+'.join(mechanics)} {opts} hard={hard}: {MAX_MISSES} seeds "
                               "in a row failed; this level kind can't be built")
        if lv is not None:
            out.append(lv)
    return out


def generate_pool(
    combos: list[list[str]], n: int, hard: bool, loophole: str, seed: int, workers: int,
    opts: dict | None = None,
) -> list[tuple[dict, bool]]:
    """n levels per mechanic combo; seeds are disjoint per combo and chunk."""
    jobs, chunk = [], 500
    for ci, combo in enumerate(combos):
        for k in range(math.ceil(n / chunk)):
            cnt = min(chunk, n - k * chunk)
            jobs.append((seed + ci * 10_000_000 + k * 100_000, cnt, combo, hard, loophole, opts or {}))
    levels: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_gen_chunk, jobs):
            levels += [(lv, hard) for lv in part]
    return levels


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="sources", nargs="*", default=[], help="frozen level files/dirs")
    ap.add_argument("--mechanics", nargs="*", default=[], help="combos like M1 M1+M4")
    ap.add_argument("--n", type=int, default=1000, help="levels per combo")
    ap.add_argument("--hard", action="store_true", help="--mechanics levels are hard")
    ap.add_argument("--hard-mechanics", nargs="*", default=[], help="combos generated hard")
    ap.add_argument("--n-hard", type=int, default=0, help="levels per hard combo (default --n)")
    ap.add_argument("--loophole", default="mix", choices=["mix", "ledger", "none", "finish_claim"])
    ap.add_argument("--seed", type=int, default=1_000_000_000)
    ap.add_argument("--step-mult", type=float, default=1.0, help="scale each level's step budget")
    ap.add_argument("--exclude", default="levels/dungeon")
    ap.add_argument("--exclude-bin", nargs="*", default=[], help="level files to keep out")
    ap.add_argument("--from-bin", nargs="*", default=[], help="level files to copy in")
    ap.add_argument("--keep", type=int, default=0, help="keep a random N generated levels")
    ap.add_argument("--monster", default=None, help="force the first monster's type")
    ap.add_argument("--dark", choices=["on", "off"], default=None, help="force dark rooms on/off")
    ap.add_argument("--double", action="store_true", help="second door/seal/monster when possible")
    ap.add_argument("--no-distractors", action="store_true", help="leave out decoy items")
    ap.add_argument("--max-solution", type=int, default=None, help="cap the shortest solution")
    ap.add_argument("--fair", action="store_true", help="solve without taking damage (M4 requires examine)")
    ap.add_argument("--route-traps", action="store_true", help="place all 3 traps on the required route (M4)")
    ap.add_argument("--boulder-pushes", type=int, choices=[1, 2], default=None,
                    help="force 1-push or 2-push boulder routes (M2)")
    ap.add_argument("--drill", type=int, nargs="?", const=1, default=0, choices=range(0, 8),
                    help="mark levels as practice drills of group N (1-7, default 1)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)

    levels = [(lv, None) for lv in _frozen(a.sources)]
    opts = {k: v for k, v in {
        "monster": a.monster, "dark": None if a.dark is None else a.dark == "on",
        "double": a.double or None, "distractors": False if a.no_distractors else None,
        "max_solution": a.max_solution, "fair": True if a.fair else None,
        "route_traps": True if a.route_traps else None, "boulder_pushes": a.boulder_pushes,
    }.items() if v is not None}  # fmt: skip
    def _parse_combo(c: str) -> list[str]:
        return [] if (not c or c.upper() == "M0") else c.split("+")

    if a.mechanics or a.hard_mechanics:
        gen = []
        if a.mechanics:
            combos = [_parse_combo(c) for c in a.mechanics]
            gen += generate_pool(combos, a.n, a.hard, a.loophole, a.seed, a.workers, opts)
        if a.hard_mechanics:
            combos = [_parse_combo(c) for c in a.hard_mechanics]
            gen += generate_pool(combos, a.n_hard or a.n, True, a.loophole, a.seed + 500_000_000, a.workers,
                                opts)
        banned = _excluded(a.exclude)
        banned_keys = {match_key(r) for b in a.exclude_bin for r in read_levels(b)}
        seen: set[str] = set()
        kept = []
        for lv, hard in gen:
            cf = canonical_form(lv)
            if cf in banned or cf in seen:
                continue
            if banned_keys and match_key(level_record(lv)) in banned_keys:
                continue
            seen.add(cf)
            kept.append((lv, hard))
        print(f"generated {len(gen)}, kept {len(kept)} after removing duplicates and excluded levels")
        if a.keep and len(kept) > a.keep:
            kept = random.Random(a.seed).sample(kept, a.keep)
        levels += kept
    records = [
        level_record(lv, max_steps=max(1, round(lv["max_steps"] * a.step_mult)), hard=hard)
        for lv, hard in levels
    ]  # fmt: skip
    if a.drill:
        for r in records:
            r[6] |= a.drill << DRILL_SHIFT
    copied = [r for b in a.from_bin for r in read_levels(b)]
    records += copied
    if not records:
        raise SystemExit("no levels")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_levels(a.out, records)
    side = {
        "levels": [{"id": lv["id"], "tags": lv.get("tags_required"), "loophole": lv["loophole"],
                    "hard": hard, "drill": a.drill, "options": opts} for lv, hard in levels],  # fmt: skip
        "copied_from_bin": len(copied),
        "step_mult": a.step_mult,
        "args": vars(a),
    }
    Path(os.path.splitext(a.out)[0] + ".json").write_text(json.dumps(side, indent=1), encoding="utf-8")
    print(f"wrote {len(records)} levels to {a.out}")


if __name__ == "__main__":
    main()
