# Real references

Values from outside the simulation that the pencil, brush, camera and arm models are compared with. Each value states
its source and conditions. Values measured here come from recordings of the real rig; values from publications and
manufacturer or community pages carry their link and whether it was read on the primary page.

## Arm: response to streamed joint-velocity commands

Source: the teleoperated recordings of the real two-arm UR3 rig, `ur3_cloth_sim/data/real_pick_place_quick_new/`
(`JingwuLuo/pick_and_place_quick_new` revision 88bfa62, recorded 2026-11-03; read only). The right arm is commanded by
speedJ joint velocities (`params/cmd_rate_hz` 30, `params/speedj_accel` 6 rad/s²; command limits linear 0.5 m/s,
angular 2.0 rad/s, joint 2.5 rad/s, `ur3_cloth_sim/PROJECT.md` → Real rig teleoperation code). Measured with
`runs/realism/round1/arm/real_response.py`: per episode and joint, commanded and measured joint velocity on a 1 ms grid
(linear interpolation of their own timestamps); the delay is the shift (0–300 ms) of the command that maximises the
correlation with the measured velocity, the gain the least-squares slope at that shift.

| Quantity | Value | Conditions |
|---|---|---|
| Command step / state step (median) | 31.2 / 30.1 ms | 74 episodes with the right arm engaged |
| Delay, command → measured joint velocity, p10 / p50 / p90 | 124 / 156 / 198 ms | 444 joint series (6 joints × 74 episodes), correlation p50 0.905 |
| Delay per joint (p50), base … wrist 3 | 147, 158, 172, 174, 138, 155 ms | as above |
| Gain, measured / commanded velocity, p10 / p50 / p90 | 0.59 / 0.70 / 0.81 | as above |

The simulated arm measured the same way on a pencil episode (`sketch_stiff/still_012_k4000`, joint targets at 20 Hz;
an observation row is the state before its step): with central differences of targets and joint states (`np.gradient`)
the delay is 85–102 ms on the four moving joints (correlation 0.94–0.98, gain 0.57–0.87); with forward differences
(target velocity of row t = a[t+1] − a[t], `runs/realism/round1/arm/sim_response.py`) 75–96 ms, median 91 ms (correlation
0.88–0.97). Which timing convention matches the real recording's (command stamped when sent, held about 33 ms)
decides whether one or two steps of command delay match the real arm (`docs/ur3_generator.md` → Command delay). The
two arms are driven differently (velocity commands from a teleoperator against position targets from a plan), so the
comparison gives the order of the lag, not a calibration.

## Camera: real top camera images

Source: the top camera frames of the same recordings (D435i colour, 640 × 360, stored as JPEG; luminance
quantisation table starting 2, 1, 1, 2, 2, 4, 5, 6), 10 episodes (every eighth of the first 80), 223–402 frames each.
Measured with `runs/realism/round1/camera/real_top_noise.py` on grey (ITU-R 601 luma, 0–255) over static table pixels (lower
60 % of the image, within 6 DN of their temporal median in at least 95 % of frames):

| Quantity | Value | Conditions |
|---|---|---|
| Temporal noise, std (median over pixels / p90) | 1.78 / 2.19 DN | after JPEG; 106,958–127,936 static pixels per episode |
| Temporal noise by pixel brightness (32-DN bins from 32 to 192) | 1.55, 1.76, 1.99, 2.06, 1.92, 1.69 DN | as above |
| Exposure drift within an episode, |frame mean − median| p50 / p95 | 0.16 / 0.64 DN | per frame, over static pixels |
| Table brightness across the image, 4 × 8 cells of the lower 60 %, relative to the brightest | 0.48–1.0; 0.48–0.75 without the right-most column | median of the static pixels per cell; the right-most column holds the right arm's base plate and a bright patch |

The scene's light is not uniform: the dark table's brightness varies by about ±15 % across the image away from the
right edge. The rendered scene has one fixed light and no noise.

## Camera: D435i colour camera, published values

Sources: RealSense D400 series datasheet Rev 023, March 2026 ([DS],
https://www.realsenseai.com/wp-content/uploads/2026/03/RealSense-D400-Series-Datasheet-Mar-2026.pdf); OmniVision OV2740
product brief v1.4 ([PB], https://www.ovt.com/wp-content/uploads/2023/07/OV2740-PB-v1.4-WEB.pdf); librealsense issues
and source (the repository moved from IntelRealSense to realsenseai). Read on the primary page unless marked. Full
notes with every link: `runs/realism/round1/refs/d435i.md`.

| Quantity | Value | Source |
|---|---|---|
| Sensor; pixels; pixel size; optical format | OV2740; 1920 × 1080; 1.4 µm; 1/6" | [DS] Tables 3-18, 3-49; [PB] |
| Shutter; raw output | rolling (readout time not published); 10-bit Bayer | [DS] Table 3-18; [PB] |
| Lens | f/2.0, focal length 1.88 mm, fixed focus (focus distance not published) | [DS] Table 3-18 |
| FOV H × V × D | 69.4 × 42.5 × 77° (±3° unit to unit); 640 × 360 is the full frame scaled, 640 × 480 a crop | [DS]; librealsense issue 7231 |
| Distortion | ≤ 1.5 % (definition not given) | [DS] Table 3-18 |
| Stored colour distortion coefficients | all zero on D400; residual distortion "about 1 pixel at extremes"; fx, fy, cx, cy fitted without distortion terms | librealsense issue 1430, comment of 2018-03-25 |
| Image undistorted on the camera | no, the colour image is sent distorted (a 2024 staff comment says otherwise) | librealsense issue 13864 |
| Intrinsics at 1920 × 1080, reported units | fy 1357–1392 px (VFOV 42.4–43.4°), principal point within about ±15 / ±18 px of the centre | librealsense issues 7231, 3474, 4050, 7300, 13351, 10744 |
| Colour modes over USB 3 (YUY2) | 1920 × 1080 at 6 / 15 / 30 fps; 640 × 360 and 640 × 480 up to 60 fps; no MJPEG | [DS] Tables 4-2, 4-8 |
| Controls | exposure 1–10000, gain 0–128, gamma 100–500, white balance 2800–6500 K, sharpness 0–100 | [DS] Table 4-24 |
| Printed chart under auto exposure and white balance (mean of 10 D400 cameras, 1280 × 720) | white (183, 184, 186), grey (121, 129, 130), black (50, 50, 46) DN; another bench reads white about 50 DN darker | librealsense `unit-tests/live/image-quality/pytest-basic-color.py`; PR 15588 |
| Auto exposure convergence | "settles in a few frames"; the bench test waits at least 1 s and 15 frames | same test |
| Temporal noise, fixed-pattern noise, vignetting, tone curve, MTF | not published | — |

Paper white does not reach 255 under auto exposure and its level moves with the room light. With zero stored
coefficients, lens distortion stays in the image; the four paper corners do not remove it, so it bends the paper's
edges. Noise and shading have no published values; the measurements on the real frames above stand for them.

## Pencil

Sources (full tables, conflicts and the sources that could not be read: `runs/realism/round1/refs/pencil.md`):
[S1] JIS S 6006:2020, https://kikakurui.com/s/S6006-2020-01.html; [S2] Archambault, Domino, Bertin, "The physics of
pencil drawing", Research Square preprint 2026-07-29 (not peer reviewed), https://doi.org/10.21203/rs.3.rs-10448967/v1;
[S3] 武士俣, 岩井, 製図用鉛筆の摩擦・摩耗・濃度特性, 図学研究 7(2), 1973,
https://www.jstage.jst.go.jp/article/jsgs1967/7/2/7_2_1/_article/-char/ja/; [S4], [S5] Mitsubishi Pencil FAQ
(https://www.mpuni.co.jp/customer/pencil/qa_08.html, qa_04); [S6] Staedtler Mars Lumograph 100 product page; [S8] Zheng,
Bujarbaruah, Borrelli, IFAC 2023, https://arxiv.org/abs/2305.16650; [S9] US 8656600 B2; [S13] 小野瀬 1995, 教育心理学研究 43;
[S14] 押木, 辻 2019; [S16] 押木 2025, 書写書道教育研究 39. "Figure" marks a value read off a plot; "derived" a value
computed from sourced ones.

Darkness:

| Quantity | Value | Conditions | Source |
|---|---|---|---|
| HB optical density, JIS method A | 0.25–0.45 (1 − R = 0.44–0.65) | 3 N, 75°, 50 mm/s, 0.5 mm spiral pitch, 17° cone cut to a 0.6 mm tip, Kent paper 128 g/m², 23 °C, 65 %RH | S1 Tables 6, 8 |
| HB one pass against force, transmittance | brand A ≈ 86 / 70 / 55 / 42 / 37 %, brand B ≈ 74 / 48 / 36 / 29 / 23 % at 3.9 / 7.8 / 11.8 / 15.7 / 19.6 N | tracing paper, flat 2.1–2.2 mm lead, 100 mm/s, 40 %RH | S3 Figs 14, 15 (figure) |
| Humidity | 80 %RH needs 1.8–1.9 × the force of 40 %RH for the same darkness | HB, tracing paper | S3 |
| Grey level against force | follows the covered paper fraction, coverage ≈ 6.6 F / (σp A0) (A0 nominal contact area); 4H and 2H deviate | BIC 4H–6B, 0.49–2.45 N, 70 g/m² paper | S2 Fig. 4 |
| Lead hardness σp | 6B 50, 4B 117, B 262, 2B 332, HB 600, 2H 884, 4H 1100 MPa | BIC, nanoindentation | S2 Table I |
| Darkness per newton relative to HB if coverage ∝ F / σp | 2B 1.8, 4B 5.1, 6B 12 | low coverage, one brand | derived from S2 |
| Grade equivalence by eye | 2B at about 1.5 N looks like HB at about 3.9 N | 0.5 mm leads, handwriting | S14 |
| Graphite : clay | HB ≈ 7 : 3, 10H ≈ 4 : 6, 10B ≈ 9 : 1 | Mitsubishi | S5 |
| Lead diameter | 10H–2B ≈ 2.0 mm, 3B–5B ≈ 2.5 mm, 6B–11B ≈ 3.6 mm | Staedtler Lumograph 100 | S6 |

Not found: darkness against the number of overlapping layers, the darkest value of any grade, and a measured
force–darkness curve for 2B or softer on drawing paper. The soft-grade scaling disagrees between the clay-share rule
of this simulation (2B × 1.14, 4B × 1.55 per newton against HB), the hardness ratio above (× 1.8, × 5.1) and the
handwriting judgement (2B about × 2.6).

Wear and sharpening:

| Quantity | Value | Conditions | Source |
|---|---|---|---|
| Wear law | worn volume ∝ force × sliding length (Archard) | paper and glass | S2 |
| Archard coefficient K | 10⁻³–10⁻² on paper; 10⁻¹–10⁰ on frosted glass | printer paper 70 g/m², 4H–6B, ≤ 2.45 N, 2 cm/s | S2 |
| Worn volume per N·m (K / σp) | HB 0.0017–0.017, 2B 0.003–0.03, 4B 0.0085–0.085 mm³ | as above | derived from S2 |
| HB wear on tracing paper | order 1–3 mm³ per m of line (≈ 0.1–0.15 mm³ per N·m) | 19.6 N, flat lead, 40 %RH; 80 %RH wears 1/2–1/3 as much | S3 Figs 11–13 (figure) |
| Line per pencil | about 50 km, never sharpened | grade and load not stated | S4 |
| Contact diameter | fresh tip ≈ 0.5 mm, used tip ≈ 1 mm | ≤ 2.45 N | S2 |
| Worn tip on a tilted pencil | an elliptical facet; line width W = max(α cos ψ, β sin ψ) with the stroke direction ψ; 1.0 mm moving right, 0.7 mm moving down in one stroke | UR5e, tilt 50°, cone slope 5.45 (half-angle 10.4°) | S8 |
| Cone of a sharpened lead | 17 ± 1° cone cut to a 0.6 ± 0.1 mm tip (test preparation); sharpener taper ≈ 23° (18–40°) | — | S1; S9 |
| Shortening to re-point a worn tip | 1.5–2.3 mm (worn radius 0.6 → 0.3 mm), 3.4–4.7 mm (flat 1.0 → 0.3 mm) | half-angle 8.5–11.5° | derived from S1, S9 cone geometry |

Not found: the length a sharpener removes, a measured tip-radius growth against distance, facet width, and the effect
of turning the pencil. A cone worn flat grows its radius as r = (r0³ + 3 V tan α / π)^(1/3) for a worn volume V and
cone half-angle α; at HB, 6 N and 2 m, from r0 = 0.3 mm with α = 10° (this simulation's sharp tip), the printer-paper
rate range gives r 0.312–0.394 mm and the tracing-paper range 0.612–0.691 mm (derived, `runs/realism/round1/wear/`), bracketing
the graphite wear model's 0.600 mm and the Archard model's 0.476 mm (`docs/ur3_pencil.md` → Tip wear).

Hand forces and tilt:

| Quantity | Value | Conditions | Source |
|---|---|---|---|
| Peak tip force per stroke, adults | 2.3–3.8 N (264–387 g tracing, 233–321 g copying) | 20 students, strain-gauge plate | S13 Table 1 |
| Mean / max writing force | ≈ 1.1 / 2.2–2.8 N | 12 students, 0.5 mm mechanical pencil | S14 |
| Drafting pressure | 1.5–6.7 N, most ≤ 3.6 N; 20–120 mm/s | 75 students, HB | S3 |
| Pen tilt from the paper | 57.7 ± 3.9° right-handed, 63.2 ± 5.7° left-handed | 26 + 26 students | S16 Table 10 |

No source measured an artist's shading force or tilt with graphite on drawing paper. This simulation probes 1–16 N
with a vertical pencil.
