## Brush writing

A glyph written with a brush the left gripper holds by its handle: a tool path plan from VlaDrawingWriting
(`scripts/real_brush_plan.py`, `docs/real_writing.md` there: the brush tip's world pose per sample, in segments
approach, stroke k, air k, retreat) followed segment by segment through the robot server, one `execute` per segment,
so that in step mode the operator confirms each one.

- `pick_anything/real/tool_path.py`: a tip pose (p, R) is held by the pinch at (p − R t), `t` the brush tip in the
  pinch frame (`--tool-tip-mm`); the left pinch pose is mirrored to the server's right arm and solved by its analytic
  IK, each sample nearest the last; a segment is sampled at 30 Hz by its own durations, steps above 0.05 rad split.
  Transits: up to a least tip height where the start is lower, a straight line to that height over the end, down.
- `pick_anything/real/tool_path_runner.py`: `LiveRun` (the server) and `OfflineRun` (`--check`: the server's guard on
  the left arm, starting at the mirror of the policy's start pose, or with the brush held over the path's first pose).
- Scripts: `brush_pick.py` (take the brush from its stand, or put it back: the gripper comes in from the side at the
  grip height, closes, lifts the tip out of the stand), `brush_touch.py` (the paper's top: the tip goes down 1 mm a
  motion and the operator refuses the step after the tip touches; writes `lower_mm`), `follow_tool_path.py` (the
  glyph).
- The guard (`GuardLimits.tool_tip`, `min_tool`, `tool_held`; server `--tool-tip-mm X Y Z --tool-floor-mm F`): the
  brush is not in the robot's model, so with a tool given every tick whose gripper target is closed (below 0.2) also
  has its tool tip checked against F mm over the table top (default −12: the brush presses into the paper).

Reach: with the tool vertical, the left arm's pinch reaches at most 30 cm over the table, along a strip near its base
(x −0.25 to −0.10 m, y 0.15–0.25 and 0.40–0.55 m; nearer the base the shoulder singularity check refuses), and
25 cm at (−0.005, 0.30). Above the pinch the open fingers leave 9.2 cm free (the gripper's base); the left wrist
camera is 19 cm above the pinch. Hence for a handle whose top stands H over the table the grip height g is at least
H − 9 cm, and with the stand at (−0.18, 0.22) the tip lifts to at most 30 − g cm over the table:

| Grip height | Tip lifted to | 永 at (−0.005, 0.30) |
|---|---|---|
| 26 cm | 4 cm (6 cm refused) | no pose at the approach |
| 23 cm | 6 cm | — |
| 20 cm | 10 cm | allowed, 52.8 s of motion |

Measured on 永 (vertical brush, centre (−0.005, 0.300) m) with the tip 50 mm beyond the pinch: every segment passes
offline (58.2 s of motion), and the virtual server (`--virtual --arm left --auto --tool-tip-mm 0 0 50`) executed all
11 segments (60.7 s). Through the mirror and back by the left arm's forward kinematics the tip lies on the plan at
every sample (error below 1 µm).

### Running: the brush handed over

On the robot host, from `~/workspace/PickAnything-window-left`, the brush gripped 20 cm over the table by hand:
1. Camera server with `assets/real/cam_config_pickanything_left.yaml` (as above).
2. Robot server: `.venv/bin/python scripts/real_robot_server.py --arm left --top-calibration
   runs/real/calibration_hw_ep5.json --home sim --tool-tip-mm 0 0 200` (step mode; keep clear of the fingers while
   the gripper initialises).
3. `.venv/bin/python scripts/brush_pick.py --mode present --at -0.20 0.14 --grip-mm 200 --floor-mm 0`: the open
   gripper's pinch 20 cm over the table there. Put the brush between the fingers, its tip on the table, wet.
4. `.venv/bin/python scripts/brush_gripper.py close` (Enter at the server with the brush in place).
5. `.venv/bin/python scripts/brush_touch.py --tool-tip-mm 0 0 200 --at -0.005 0.300 --at -0.035 0.270 --at 0.025 0.330
   --out runs/brush_writing/touch.json`: refuse the step after the tip touches the paper, at each point.
6. `.venv/bin/python scripts/follow_tool_path.py --plan runs/brush_writing/yong_left_plan.json --tool-tip-mm 0 0 200
   --lower-mm <touch.json lower_mm>`: Enter per segment.
7. `.venv/bin/python scripts/brush_gripper.py open`, the brush held by hand.

Offline (`--check`) from the handover pose at (−0.20, 0.14): the transit to the glyph and its 11 segments are allowed,
73.0 s of motion, the pinch at most 25.0 cm over the table.

First brush run on the hardware (2026-12-21): the brush handed over at the policy's start pose raised 10 cm and
closed on (opening 0.043, caught); its length from a freedrive contact with the paper, 200.2 mm along the pinch axis
(the gripper 9° from vertical at the contact; `brush_contact.py`); the server restarted with `--gripper-keep`, the
brush still held. The top camera's calibration put the known tip 20 px (about 3 cm) off where the image shows it; that
offset placed a 永 scaled to 0.7 (depths 0.7) and turned −8° into an empty 59 mm cell of the grid paper. Every motion
passed the checks and ran (transit 18.7 s, five strokes 4.0–10.8 s, the brush tip at most 4.0 mm below the paper's
top); the photograph right after the retreat shows the lower strokes in the cell, the upper ones faint.

The whole glyph as one motion (`follow_tool_path.py --continuous`, `run_joined`): each part is smoothed over one row
(`SMOOTH` = 3 waypoints, Gaussian, ends kept), then slowed by itself to 0.9 of the caps and eased in and out. Without
the smoothing the corners between rows (one every 0.1 s, linear in between) set the acceleration and the strokes ran
3.5–4.8× slower than the rows (马善政 永, 1.0 rad/s, 4.0 rad/s²: 140.6 s of motion, run on the hardware); smoothed,
51.4 s, the tip at most 1.3 mm (z 1.0 mm) off the strokes' path. The speed cap then binds (the twist turns the wrist).

Calibration and caps (2026-12-21, the same brush):
- Caps: server `--max-joint-vel 3.0 --max-joint-acc 15.0 --tracking-limit 1.0` (the base joints' 180°/s; the arm lags
  its servo targets ~0.15 s, so the old 0.3 rad tracking stop fired near 2 rad/s); transits 0.3 m/s, joined parts eased
  over 4 waypoints. 马善政 永: 140.6 s of motion at 1.0 rad/s, 4 rad/s² unsmoothed → 25.2 s (its rows: 23.4 s).
- Tip off the wrist axis: eight 3 mm dots at one point (`spin_dots.json`: three at one twist 20 mm apart for the image
  scale, then twists ±45°, ±90°, then 0° again), the wrist photo after a 35 mm shift: the twisted dots lie on an arc of
  radius ~8 mm; least squares on dot(θ) − dot(0) = (R_θ − R_0) e gives e = (−1.06, 7.54) mm in the pinch frame
  (residuals 1.2–2.5 mm). Strokes that twist 25–45° had drifted 6–12 mm (the user's observation on 行楷 永).
  `--tool-tip-mm -1.06 7.54 200.2`; with it 行楷 永 at (−0.0628, 0.4166) is reachable at pen yaw −10° only (−70°: no
  IK in stroke 3, the arm nearly straight); written whole in 32.1 s.

Wrist turns and the end of the day (2026-12-21):
- `--continuous` turns wrist 3 so that the gripper faces the world as at home before and after the glyph (`Facing`,
  `left_arm.facing_home`: of the turns that do so, the one inside the cable range nearest the home's wrist 3), and after
  every stroke turns the tool in place to vertical, facing home, each air move then turning to the next stroke
  (`tool_path.homed_between`); `--no-face-home` drops them. With the drawing repo's `--twist-centre` every 永 fits the
  cable range at pen yaw −93°.
- Paper moved between runs: the wrist photo at the same joints as an earlier one, the red grid lines phase-correlated
  (+5.5, +20.2) px; two 10 mm probe moves give image = M · world with M ≈ [[−0.03, 1.09], [1.05, 0.03]] px/mm (tip
  ~36 mm over the paper, facing home) → the paper moved (+19.1, +5.5) mm. The top row then lies at the arm's reach:
  马善政 永 fits, 行楷 永 only with its lean × 0.8.
- The left home (`HOME_JOINTS_LEFT`) cannot be reached with the brush held: its pinch is 15.9 cm over the table, the
  brush tip would be 4 cm into it (the move was refused by the tool tip check). The arm was left over the paper, the
  brush held, the server and the camera server running.
