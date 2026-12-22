# Real arm: brush writing on the left UR3

The robot-side half of real brush writing. `scripts/real_brush_plan.py` (this repository, `docs/real_writing.md`)
turns a glyph's rows into a tool-tip plan (the brush tip's world pose per sample, in segments approach, stroke k,
air k, retreat); the files here follow that plan on the real left UR3, the brush held in its gripper.

They run inside the lab's left-arm robot stack, a separate private repository (package `pick_anything.real`: the
robot server `scripts/real_robot_server.py`, the motion guard, the left-arm mirror adapter that drives the left arm as
a mirrored right arm, the analytic IK, the arm model). The brush work started from that stack's commit `f819ee8`;
the files below are copied from its commit `f85c83c`, where they were written and run on the hardware.

## Layout

- `robot_stack/`: files new for the brush, at their paths in the stack's tree.
  - `pick_anything/real/tool_path.py`: a tip pose (p, R) held by the pinch at p − R t (t the tip in the pinch frame);
    poses mirrored to the virtual right arm and solved by the analytic IK, each sample nearest the last, densified so
    that a turn passes the IK's branch-jump check; transits (up, across, down); `homed_between` (after every stroke the
    tool turns in place to vertical, facing the world as at home; each air move turns from there to the next stroke).
  - `pick_anything/real/tool_path_runner.py`: `LiveRun` (the robot server) and `OfflineRun` (the server's guard,
    offline); `joined`: the whole glyph as one motion, each part smoothed over one row, timed to the joint caps,
    eased at its ends, with wrist-3 turns to face home before and after (`Facing`).
  - `scripts/follow_tool_path.py`: follow a plan (`--check` offline, `--continuous` one motion, `--video` the wrist
    camera to H.264 mp4, `--photos` frames after each segment, `--no-face-home`).
  - `scripts/brush_*.py`: take the brush from a stand or put it back (`brush_pick`), open/close the gripper with the
    arm still (`brush_gripper`), find the paper top step by step (`brush_touch`), raise the pinch (`brush_raise`),
    freedrive on/off (`brush_freedrive`), brush length from a freedrive contact (`brush_contact`), shift the tip
    (`brush_shift`), turn wrist 3 to its home angle or to face the world as at home (`brush_wrist3_home --world`).
  - `assets/real/cam_config_pickanything_left_hd.yaml`: cameras for writing (top 1280 x 720, left wrist 848 x 480 at a
    fixed exposure).
- `patches/shared_robot_stack.patch`: the brush's changes to files the stack shares with its other work, against
  `f819ee8`: the guard checks a held tool's tip against the table and wrist 3 within home ±135° (cables)
  (`motion_guard.py`, `left_arm.py`: `WRIST3_SPAN`, `facing_home`); the gripper reconnected without initialising
  (`deploy_hw.py`); server options `--tool-tip-mm --tool-floor-mm --wrist3-deg --max-seconds --gripper-keep
  --tracking-limit`, requests `freedrive` and `tool`, camera frames scaled down from whole multiples
  (`real_robot_server.py`).
- `docs/real_robot_brush.md`: the stack's notes on brush writing: reach, hand-over, calibration, measured runs.

Install on the stack's tree: check out `f819ee8`, `git apply patches/shared_robot_stack.patch`, copy `robot_stack/*`
over the tree.

## Running (robot host, the stack's tree)

1. Camera server with `assets/real/cam_config_pickanything_left_hd.yaml` (`--rs`).
2. Robot server, the brush already held (step mode: every motion is shown and confirmed with Enter):
   `.venv/bin/python scripts/real_robot_server.py --arm left --top-calibration runs/real/calibration_hw_ep5.json
   --gripper-keep --tool-tip-mm -1.06 7.54 200.2 --max-joint-vel 3.0 --max-joint-acc 15.0 --tracking-limit 1.0
   --max-seconds 300`
3. Plan, in this repository: `.venv/bin/python scripts/real_brush_plan.py --rows <rows.npy> --glyph 永 --out plan.json
   --centre X Y --paper-top 0.7505 --pen-yaw-deg -93 --turn-deg 4.5 --keep-orientation --twist-centre
   --depth-scale 1.1` (`--lean-scale` below 1 where a leaning stroke is out of reach).
4. Check, then write: `.venv/bin/python scripts/follow_tool_path.py --plan plan.json --tool-tip-mm -1.06 7.54 200.2
   --continuous --max-joint-vel 3.0 --max-joint-acc 15.0 --check`, then the same without `--check` and with
   `--video glyph.mp4`.

## The brush in use (2026-12-21)

- Tip in the pinch frame (−1.06, 7.54, 200.2) mm: length from a freedrive contact with the paper; the off-axis part
  from eight water dots pressed at one point at twists 0, ±45°, ±90° (an ~8 mm arc), least squares. Before it,
  strokes that twist 25–45° drifted 6–12 mm.
- Width: 1.3× the simulated brush's at the same depth (lines at 2/4/6/8 mm); `--depth-scale 0.73` matches the
  simulated widths, 1.1 was preferred on a freshly drained brush.
- Caps: 3.0 rad/s (the base joints' 180°/s), 15 rad/s², tracking stop 1.0 rad (the arm lags its targets ~0.15 s).
  A 永 takes ~28 s, its rows 23.4 s.
- Never send the arm to its home holding the brush: the pinch is 15.9 cm over the table there, the tip would be 4 cm
  into it (the guard refuses the move).

## Reproducing the written 永

- `real_arm/examples/designs/永_{kai,msz,xing}`: the three glyph designs written on the hardware (`design.json`, one
  SVG per stroke; Kai from Make Me a Hanzi, 马善政 from Ma Shan Zheng, 行楷 from Zhi Mang Xing).
- `real_arm/examples/rows/永_*_net.npy`: the stroke network's rows for them at a 45 mm em box, as written.
- Rows from the designs: `bash scripts/fetch_glyph_data.sh`, then `.venv/bin/python scripts/stroke_net_eval.py
  --net models/stroke_net_smp3c/net_best.pt --out OUT --design real_arm/examples/designs/永_msz --em-mm 45`
  (`models/stroke_net_smp3c/README.md`); from a fresh copy this gives the example rows exactly.
- Plan, check, write: the commands under Running, with `--rows real_arm/examples/rows/永_msz_net.npy` and the paper's
  grid cell as `--centre`.
