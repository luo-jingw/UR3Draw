# Real writing

A glyph's canvas rows as a brush-tip path in the real workcell's world, for the real left UR3. The path is computed
here; the robot side (`real_arm/`: `tool_path.py`, `tool_path_runner.py`, `scripts/follow_tool_path.py`, the robot
server's tool tip check; it runs inside the lab's left-arm robot stack, see `real_arm/README.md`) turns it into joint
paths and executes it.

Files: `ur3_draw/real_writing/tool_plan.py` (`RealPlacement`, `ToolSegment`, `ToolPlan`, `plan_glyph`),
`scripts/real_brush_plan.py`.

## Plan file

`scripts/real_brush_plan.py --rows <rows.npy> --glyph <char> --out <plan.json>` writes the plan and a top-down picture
(`plan.png`, as the top camera sees the table: world +y to the right, world −x up).

- Rows: (T, 6) canvas mm (x, y, depth, twist, lean x, lean y), 70 mm em in a 100 mm canvas, as `GlyphWriter` writes
  them (`docs/stroke_net.md`).
- Placement (`RealPlacement`): the canvas centre at a world xy, turned about world z; canvas x along world +y and
  canvas y along world +x (`GlyphFrame`'s map), so the glyph is upright for a reader at the table's far side.
  Default centre: the sheet paper of `configs/canvas_sheet.json` mirrored to the left arm's side, (−0.005, 0.300) m.
  Paper top default: table top + 0.5 mm, 0.7505 m.
- Depth: pressed depths times `depth_scale`, clipped to `max_depth_mm` (8 mm).
- Orientation: the brush tip site's `ToolOrientation`; by default vertical (twist and lean dropped) and twist reference
  along world +x (pen yaw 0).
- Segments: `approach` (30 mm straight down to the first row), `stroke k` (descent, pressed rows, lift), `air k`
  (moves between strokes at the rows' air height, 5 mm), `retreat` (30 mm up). Each sample carries its duration: 0.1 s
  per row (the sheet runs' stretch 2 at 20 Hz), 15 mm/s for the approach and the retreat.
- JSON keys: `glyph`, `source`, `placement`, `row_seconds`, `convention`, `segments` (`label`, `kind`, `rows`, `tip`
  (N, 3) m, `rotation` (N, 9) row-major tip-site axes as columns, `seconds`, `pressed`).

## Defaults, measured

永 (`runs/brush_sheet/yong3/net/rows/永_kai_net.npy`, `smp3c` on the Make Me a Hanzi design on LXGW WenKai; 289
rows, 5 strokes, 32.8 s at the rows' pace), checked by the robot server's own guard on the left arm
(`follow_tool_path.py --check`, brush tip 50 mm beyond the pinch, from the mirror of the policy's start pose):

| Rows | Pen yaw | Result |
|---|---|---|
| twist and lean kept | −90° | refused in stroke 3: wrist 3 reaches 6.28 rad (the cable limit ±2π); strokes 1–2 slowed ×5.4 and ×4.9 |
| twist and lean kept | 0° | strokes slowed ×4.9–7.2 by the acceleration cap (1.5 rad/s²) |
| twist dropped, lean kept | 0° | strokes slowed ×3.0–5.4; joint speeds up to 1.2 rad/s at 0.1 s per row |
| vertical | 0° | allowed; strokes slowed ×1.02–2.23, 58.2 s of motion for the glyph including the transit from the start pose; wrist 3 1.62–1.86 rad |

- The rows' lean changes by 0.033 rad from one pressed row to the next (95th percentile; at most 0.089) and the twist
  by 0.089 rad; an arm follows these only with wrist speeds above the server's 0.4 rad/s.
- The glyph twists by 3.3 rad in all (`GlyphWriter`'s turns in the air); with the twist reference along −y the left
  arm's wrist 3 starts at 3.05 rad and leaves its range.
- In the brush stepper (`configs/brush_dragged_lean.json`, ideal tracking) the vertical rows give IoU 0.910 against
  the design, the rows as written 0.967.
- Mapping: the left arm's joints, through the mirror and back by the left arm's forward kinematics, give the planned
  tip at every sample with error below 1 µm and the tool axis vertical.
- Robot server in `--virtual --arm left --auto --tool-tip-mm 0 0 50` mode: the 11 segments executed one `execute`
  each, none refused; 60.7 s of motion.

Real brush against the simulated one (2026-12-21, left UR3, water paper): four 30 mm lines pressed 2/4/6/8 mm
(`CalibrationPattern` lines, air 5 mm, 20 rows/s), widths from the wrist photo (darkness integral, scale from the 15 mm
line spacing): 2.6 / 5.5 / 8.2 / 9.8 mm against the simulation's 2.0 / 4.0 / 6.0 / 8.0 mm → `--depth-scale 0.73`
(the real depths giving the simulated widths). The real 8 mm line extends ~6 mm beyond its 30 mm path (top camera),
the simulated one 10.5 mm.

Twist and lean on the left UR3 (2026-12-21): the rows' twist accumulates over the strokes (马善政 永 stroke 5 at
+377..+401°); its strokes' headings spread ~290°, beyond the wrist's cable range (home ±135°), at every pen yaw, even
with the tool turned back to face home after each stroke (`real_arm` `homed_between`). `--twist-centre` shifts each
stroke's twist by its own mid value: all three 永 then stay within ±25° and fit at pen yaw −93° (twist 0 = the home
heading), each stroke's own turns kept; it replaces `--twist-limit-deg 90`, which had flattened 马善政 strokes 3–5.
`--lean-scale`: with the paper 19 mm farther from the arm, 行楷 stroke 3 (15° lean) has no IK in any top-row cell;
0.8 is the largest scale that fits. Written on the hardware with `--depth-scale 1.1`: 马善政 clear; 行楷 faint and
judged a failure by the user (the brush running dry, the lean changed).
