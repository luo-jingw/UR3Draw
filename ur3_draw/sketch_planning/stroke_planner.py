"""The interface `SketchEpisodeFactory` plans through, shared by the level planner (`SketchPlanner`) and the loop
planner (`LoopPlanner`).

- `pencil`: the pencil the strokes are planned for (the episode's box and scores use its raster);
- `plan(target, placement)` -> `SketchStrokes`, a deterministic function of the target, the placement and the
  planner's settings;
- `settings_record()` -> the planner's kind and settings as a JSON-serialisable dict, stored as the episode's
  `sketch_settings` attribute.
"""

from typing import Protocol

from sketch_targets.target_image import TargetImage
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.sketch_planning.sketch_planner import SketchStrokes


class StrokePlanner(Protocol):
    pencil: PencilConfig

    def plan(self, target: TargetImage, placement: GlyphPlacement) -> SketchStrokes: ...

    def settings_record(self) -> dict[str, object]: ...
