"""Stroke-policy training: behaviour-cloning data, behaviour cloning, and (`bptt`) the Dyna loop through the world
model.

- `bc-data --data DIR --shards a,b,... --out FILE`: replays every episode of the listed shards in the brush stepper
  from its program start and saves the observations with the program's actions (`BehaviourCloningData`).
- `bc --train FILE --test FILE --out DIR`: fits a `StrokeActor`; saves `actor.pt` and `bc_log.jsonl`.
- `bptt [--actor FILE] [--residual] --world-model FILE --data DIR --train-shards a,b,... --val-shard N --out DIR
  [--glyphs]`:
  improves the actor through the frozen world model (`BpttTrainer`); tasks are the hindsight strokes of the shards
  with the default start and, with `--glyphs`, glyphs (`TaskPool`: Make Me a Hanzi characters, other scripts of
  LXGW WenKai, invented glyphs; the evaluation characters excluded); validation: 16 hindsight strokes of the
  validation shard and, with `--glyphs`, 8 held-back glyphs of each glyph source; saves `actor.pt` (last),
  `best_actor.pt` (best validation IoU), `critic.pt` and `bptt_log.jsonl`.

Usage: .venv/bin/python scripts/brush_learning_train_policy.py bc-data --data runs/brush_learning/data/v1 \
    --shards 0,1,2,3 --out runs/brush_learning/bc/train.npz
"""

import argparse
import json
import time
import unicodedata
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from glyph_sources.font_catalog import FontCatalog
from glyph_sources.hanzi_graphics import MakeMeAHanziSource
from ur3_draw.brush_learning.brush_stepper import BrushStepper
from ur3_draw.brush_learning.glyph_strokes import GlyphTask, GlyphTaskBuilder
from ur3_draw.brush_learning.policy_bc import BehaviourCloningData, BehaviourCloningSettings, BehaviourCloningTrainer
from ur3_draw.brush_learning.policy_bptt import BpttSettings, BpttTrainer
from ur3_draw.brush_learning.policy_rollout import ProgramController, StrokeRollout
from ur3_draw.brush_learning.pseudo_glyphs import PseudoGlyphs, PseudoGlyphSettings
from ur3_draw.brush_learning.stroke_policy import StrokeActor, StrokeCritic
from ur3_draw.brush_learning.stroke_task import StrokeTask
from ur3_draw.brush_learning.task_pool import TaskPool, TaskPoolSettings
from ur3_draw.brush_learning.transition_shard import TransitionShard
from ur3_draw.brush_learning.world_model import BrushWorldModel
from ur3_draw.config.brush_config import BrushConfig

REPO = Path(__file__).resolve().parents[1]
CANVAS_MM = 100.0


def replay_shard(job: tuple[Path, Path]) -> BehaviourCloningData:
    brush, shard = job
    stepper = BrushStepper(BrushConfig.load(brush), CANVAS_MM)
    rollout = StrokeRollout(stepper)
    parts = []
    for e in TransitionShard.load(shard):
        rec = rollout.run(StrokeTask.from_episode(e, program_start=True), ProgramController(e.actions),
                          max_steps=len(e.actions), record=True, stop_when_done=False)
        parts.append(BehaviourCloningData(vectors=rec.vectors, patches=rec.patches,
                                          actions=rec.actions.astype(np.float32)))
    return BehaviourCloningData.concat(parts)


def bc_data(args: argparse.Namespace) -> None:
    shards = [args.data / f"shard_{int(s):04d}.npz" for s in args.shards.split(",")]
    start = time.time()
    with get_context("spawn").Pool(min(args.jobs, len(shards))) as pool:
        parts = pool.map(replay_shard, [(args.brush, s) for s in shards])
    data = BehaviourCloningData.concat(parts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.save(args.out)
    print(f"{len(data.actions)} steps from {len(shards)} shards in {time.time() - start:.1f} s -> {args.out}")


def bc(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    actor = StrokeActor().to(device)
    settings = BehaviourCloningSettings(iterations=args.iterations)
    trainer = BehaviourCloningTrainer(actor, BehaviourCloningData.load(args.train),
                                      BehaviourCloningData.load(args.test),
                                      settings, device)
    log = trainer.fit()
    with open(args.out / "bc_log.jsonl", "w") as f:
        for row in log:
            f.write(json.dumps(row) + "\n")
    torch.save({"actor": actor.state_dict(), "settings": vars(settings) if hasattr(settings, "__dict__") else {},
                "train": str(args.train)}, args.out / "actor.pt")


EXCLUDED_HANZI = "中国人文字书法学写画山水永我心天风大"  # evaluation and earlier rounds
EXCLUDED_OTHER = "ABRSag&3ΩЖあク"  # evaluation
OTHER_PREFIXES = ("LATIN CAPITAL LETTER", "LATIN SMALL LETTER", "DIGIT", "GREEK", "CYRILLIC", "HIRAGANA",
                  "KATAKANA", "HANGUL SYLLABLE")
EM_MM, ORIGIN_MM = 70.0, 15.0


def training_glyphs(args: argparse.Namespace, builder: GlyphTaskBuilder) -> tuple[list[GlyphTask], list[GlyphTask]]:
    """Make Me a Hanzi characters with 2-10 strokes and other-script characters of LXGW WenKai, drawn with a fixed
    seed, without the evaluation characters."""
    rng = np.random.default_rng(5)
    catalog = FontCatalog(args.glyph_data)
    hanzi_source = MakeMeAHanziSource(catalog.path(catalog.template()))
    pool = [c for c in hanzi_source.chars() if c not in EXCLUDED_HANZI
            and 2 <= len(hanzi_source.glyph(c).strokes) <= 10]
    hanzi = [builder.from_glyph(hanzi_source.glyph(c)) for c in rng.choice(pool, args.hanzi_train, replace=False)]
    reader = catalog.reader("lxgw_wenkai")
    names = []
    for c in reader.chars():
        if c in EXCLUDED_OTHER or len(c) != 1:
            continue
        try:
            name = unicodedata.name(c)
        except ValueError:
            continue
        if name.startswith(OTHER_PREFIXES) and ("WITH" not in name or name.startswith("HANGUL")):
            names.append(c)
    other = [builder.from_rings(f"lxgw_wenkai:{c}", reader.outline(c).rings)
             for c in rng.choice(sorted(names), args.other_train, replace=False)]
    return hanzi, [g for g in other if g.strokes]


def bptt(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    actor = StrokeActor(residual=args.residual).to(device)
    if args.actor is not None:
        actor.load_state_dict(torch.load(args.actor, map_location=device)["actor"])
    critic = StrokeCritic().to(device)
    if args.critic is not None:
        critic.load_state_dict(torch.load(args.critic, map_location=device)["critic"])
    saved = torch.load(args.world_model, map_location=device)
    model = BrushWorldModel(saved["max_depth_mm"], saved["decoder"]).to(device)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    stepper = BrushStepper(BrushConfig.load(args.brush), CANVAS_MM)
    builder = GlyphTaskBuilder(CANVAS_MM, stepper.px_per_mm, EM_MM, ORIGIN_MM)
    hindsight = [StrokeTask.from_episode(e, program_start=False) for s in args.train_shards.split(",")
                 for e in TransitionShard.load(args.data / f"shard_{int(s):04d}.npz")]
    start = time.time()
    hanzi, other = training_glyphs(args, builder) if args.glyphs else ([], [])
    print(f"training glyphs: {len(hanzi)} hanzi, {len(other)} other in {time.time() - start:.1f} s", flush=True)
    pseudo = PseudoGlyphs(PseudoGlyphSettings(), CANVAS_MM, stepper.px_per_mm, EM_MM, ORIGIN_MM)
    weights = tuple(float(w) for w in args.pool_weights.split(",")) if args.glyphs else (1.0, 0.0, 0.0, 0.0)
    pool = TaskPool(TaskPoolSettings(weights=weights), hindsight, hanzi, other, pseudo, builder)
    val_rng = np.random.default_rng(23)
    val_glyphs = [GlyphTask(name="hindsight", strokes=(t,), target=t.target_canvas((builder.side, builder.side)))
                  for t in [StrokeTask.from_episode(e, program_start=False)
                            for e in TransitionShard.load(args.data / f"shard_{args.val_shard:04d}.npz")[:16]]]
    if args.glyphs:
        val_glyphs += hanzi[-8:] + other[-8:] + [builder.from_mask("pseudo", pseudo.mask(val_rng)) for _ in range(8)]
        hanzi, other = hanzi[:-8], other[:-8]
        pool = TaskPool(TaskPoolSettings(weights=weights), hindsight, hanzi, other, pseudo, builder)
    settings = BpttSettings(iterations=args.iterations, horizon=args.horizon, batch=args.batch,
                            critic_warmup=args.critic_warmup, collect_tasks=args.collect_tasks,
                            overdraw=args.overdraw, bc_weight=args.bc_weight, min_area=args.min_area,
                            reward_clip=args.reward_clip, target_rate=args.target_rate,
                            critic_bootstrap=not args.no_critic_bootstrap)
    cloning = BehaviourCloningData.load(args.cloning) if args.cloning is not None else None
    trainer = BpttTrainer(actor, critic, model, stepper, pool, val_glyphs, settings, device, cloning)
    log = trainer.train(initial_tasks=args.initial_tasks)
    with open(args.out / "bptt_log.jsonl", "w") as f:
        for row in log:
            f.write(json.dumps(row) + "\n")
    torch.save({"actor": actor.state_dict(), "residual": args.residual,
                "settings": {k: str(v) for k, v in vars(settings).items()},
                "world_model": str(args.world_model), "init": str(args.actor), "pool_weights": weights},
               args.out / "actor.pt")
    torch.save({"critic": critic.state_dict()}, args.out / "critic.pt")
    torch.save({"actor": trainer.best_actor, "residual": args.residual, "val_iou": trainer.best_iou,
                "world_model": str(args.world_model),
                "init": str(args.actor), "pool_weights": weights}, args.out / "best_actor.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("bc-data")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--shards", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged.json")
    p.add_argument("--jobs", type=int, default=8)
    p = sub.add_parser("bc")
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iterations", type=int, default=20000)
    p = sub.add_parser("bptt")
    p.add_argument("--actor", type=Path, default=None, help="initial actor (default: a new one)")
    p.add_argument("--residual", action="store_true", help="residual actor over the centreline follower")
    p.add_argument("--world-model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--train-shards", required=True)
    p.add_argument("--val-shard", type=int, default=22)
    p.add_argument("--val-tasks", type=int, default=48)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--brush", type=Path, default=REPO / "configs/brush_dragged.json")
    p.add_argument("--iterations", type=int, default=3000)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--initial-tasks", type=int, default=200)
    p.add_argument("--critic", type=Path, default=None)
    p.add_argument("--critic-warmup", type=int, default=300)
    p.add_argument("--collect-tasks", type=int, default=24)
    p.add_argument("--overdraw", type=float, default=1.0)
    p.add_argument("--bc-weight", type=float, default=0.0)
    p.add_argument("--min-area", type=float, default=200.0, help="patch cells")
    p.add_argument("--reward-clip", type=float, default=1e9)
    p.add_argument("--target-rate", type=float, default=1.0, help="1: TD targets from the current critic")
    p.add_argument("--no-critic-bootstrap", action="store_true", help="actor: the H-step return alone")
    p.add_argument("--cloning", type=Path, default=None, help="behaviour-cloning data for the anchor")
    p.add_argument("--glyphs", action="store_true", help="train on glyphs as well as hindsight strokes")
    p.add_argument("--pool-weights", default="0.3,0.3,0.2,0.2", help="hindsight, hanzi, other, pseudo")
    p.add_argument("--hanzi-train", type=int, default=600)
    p.add_argument("--other-train", type=int, default=400)
    p.add_argument("--glyph-data", type=Path, default=REPO / "data/glyph_sources")
    args = parser.parse_args()
    {"bc-data": bc_data, "bc": bc, "bptt": bptt}[args.mode](args)


if __name__ == "__main__":
    main()
