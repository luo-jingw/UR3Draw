"""The loop planner's forces for a pencil other than the one they were chosen for: one factor on every force.

The forces of `LoopSettings.default()` (bands 2.5 / 4 / 6 N, contours 8 N, backdrop force step 0.5 N) were chosen for
today's pencil, whose layer table is `LayerTable.reference()`, the anchor. `ForceRule(anchor)`:
- `factor(lightest, table)` -> s = F / `lightest`: F the force at which one layer of the pencil of `table` is as dark
  as one layer of the anchor pencil at `lightest` N at any spacing (equal line integral, `PencilLayer.force_for`),
  held within the table's forces: a pencil too dark to match even at the table's lowest force takes that force
  (1 N in the probed tables);
- `scaled(settings, table)` -> `settings` with `forces`, `contour_force` and `backdrop.force_step` times
  s = `factor(settings.forces[0], table)`, each rounded to a multiple of 1 / `FORCE_STEPS_PER_N` N.
The lightest band of a darker pencil thus lays the anchor's lightest layer, as far as the table reaches, and every
other force keeps its ratio to it. With the anchor's own table s is 1 up to rounding and the rounded forces are the
settings' own.
"""

import dataclasses

from ur3_draw.sketch_planning.loop_planner import LoopSettings
from ur3_draw.sketch_planning.pencil_layer import LayerTable, PencilLayer

FORCE_STEPS_PER_N: int = 20  # forces are rounded to 0.05 N


class ForceRule:
    def __init__(self, anchor: LayerTable) -> None:
        self.anchor = PencilLayer(anchor)

    def factor(self, lightest: float, table: LayerTable) -> float:
        return PencilLayer(table).force_for(self.anchor.line_integral(lightest)) / lightest

    def scaled(self, settings: LoopSettings, table: LayerTable) -> LoopSettings:
        s = self.factor(settings.forces[0], table)
        return dataclasses.replace(
            settings, forces=tuple(ForceRule._rounded(s * f) for f in settings.forces),
            contour_force=ForceRule._rounded(s * settings.contour_force),
            backdrop=dataclasses.replace(settings.backdrop,
                                         force_step=ForceRule._rounded(s * settings.backdrop.force_step)))

    @staticmethod
    def _rounded(force: float) -> float:
        return round(force * FORCE_STEPS_PER_N) / FORCE_STEPS_PER_N
