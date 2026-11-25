"""Training tasks of the Dyna loop: glyphs whose strokes the policy writes in order on one paper (`GlyphTask`).

Sources, drawn with probabilities `TaskPoolSettings.weights`:
- `hindsight`: one random program's stroke (`StrokeTask.from_episode`, default start) as a one-stroke glyph;
- `hanzi`: Make Me a Hanzi characters (medians as references);
- `other`: characters of other scripts from a font, split by the skeleton;
- `pseudo`: invented glyphs (`PseudoGlyphs`).
The character lists are given by the caller; evaluation characters must not be among them. Glyph tasks are built once
(`GlyphTaskBuilder`), invented glyphs on demand.
"""

from dataclasses import dataclass

import numpy as np

from ur3_draw.brush_learning.glyph_strokes import GlyphTask, GlyphTaskBuilder
from ur3_draw.brush_learning.pseudo_glyphs import PseudoGlyphs
from ur3_draw.brush_learning.stroke_task import StrokeTask

SOURCES: tuple[str, ...] = ("hindsight", "hanzi", "other", "pseudo")


@dataclass(frozen=True)
class TaskPoolSettings:
    weights: tuple[float, float, float, float] = (0.3, 0.3, 0.2, 0.2)


class TaskPool:
    def __init__(self, settings: TaskPoolSettings, hindsight: list[StrokeTask], hanzi: list[GlyphTask],
                 other: list[GlyphTask], pseudo: PseudoGlyphs, builder: GlyphTaskBuilder) -> None:
        self.settings = settings
        self.hindsight = hindsight
        self.hanzi = hanzi
        self.other = other
        self.pseudo = pseudo
        self.builder = builder

    def sample(self, rng: np.random.Generator) -> GlyphTask:
        weights = np.array(self.settings.weights, dtype=float)
        available = np.array([len(self.hindsight) > 0, len(self.hanzi) > 0, len(self.other) > 0, True])
        weights = weights * available
        source = SOURCES[int(rng.choice(len(SOURCES), p=weights / weights.sum()))]
        if source == "hindsight":
            task = self.hindsight[int(rng.integers(len(self.hindsight)))]
            return GlyphTask(name="hindsight", strokes=(task,), target=task.target_canvas(
                (self.builder.side, self.builder.side)))
        if source == "hanzi":
            return self.hanzi[int(rng.integers(len(self.hanzi)))]
        if source == "other":
            return self.other[int(rng.integers(len(self.other)))]
        return self.builder.from_mask("pseudo", self.pseudo.mask(rng))
