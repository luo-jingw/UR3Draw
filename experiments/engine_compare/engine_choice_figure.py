"""One figure for the engine choice: the brush on the paper in MuJoCo and in Isaac Sim at the same moments of one
glyph, the written glyphs, and the measured reasons in a table.

Usage: .venv/bin/python experiments/engine_compare/engine_choice_figure.py --replay runs/engines/isaac_glyph/孩
Reads `replay.npz`, `isaac.npz`, `isaac_summary.json`, `mujoco_closeup/`, `isaac_closeup/` (`isaac_glyph_replay.py`);
writes `engine_choice.png`. The table's numbers are those of `docs/engine_comparison.md`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
MOMENTS = (72, 152, 272)  # close-up indices (0.1 s apart)
SHOT = (480, 360)
CELL = 360
MARGIN = 40
GAP = 12
INK = (30, 30, 30)
MUTED = (100, 100, 100)
RULE = (210, 210, 210)
MJ_ACCENT = (36, 99, 180)
IS_ACCENT = (190, 90, 30)
ISAAC_RUNS = (0.325, 0.324, 0.328)  # the three replays of the same rows (docs/engine_comparison.md)


def overlay(ink: np.ndarray, target: np.ndarray) -> np.ndarray:
    img = np.full(ink.shape + (3,), 255, np.uint8)
    img[target] = (200, 200, 200)
    img[ink & target] = (25, 25, 25)
    img[ink & ~target] = (215, 60, 45)
    return img


def wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines, line = [], ""
    for ch in text:
        if draw.textlength(line + ch, font=font) > width:
            lines.append(line)
            line = ch
        else:
            line += ch
    return lines + [line]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--char", default="孩")
    args = p.parse_args()
    rec = np.load(args.replay / "replay.npz")
    isaac = np.load(args.replay / "isaac.npz")
    summary = json.loads((args.replay / "isaac_summary.json").read_text())
    side = int(rec["side"])
    target = rec["target"].astype(bool)
    f = {k: ImageFont.truetype(FONT, k) for k in (17, 19, 21)}
    bold = {k: ImageFont.truetype(FONT_BOLD, k) for k in (21, 30)}

    row_w = 3 * SHOT[0] + 3 * GAP + CELL
    width = row_w + 2 * MARGIN
    table = [
        ("对比项", "MuJoCo 3.17（当前流程）", "Isaac Sim 6.2"),
        ("同一轨迹写出的字", f"IoU {summary['iou_mujoco']:.3f}，墨迹面积为目标的 {summary['area_ratio_mujoco']:.0%}",
         f"IoU {min(ISAAC_RUNS):.3f}–{max(ISAAC_RUNS):.3f}，墨迹面积为目标的 {summary['area_ratio_isaac']:.0%}；"
         "笔尖只画出细线，侧弯处甩出墨团"),
        ("结果能否复现", "三次运行 IoU 完全相同（0.70449）",
         "同一输入跑三次：0.325 / 0.324 / 0.328，FEM 不能逐位复现"),
        ("笔毛模型是否稳定",
         "运动学笔印模型：没有稳定性参数；笔参数可由校准图案辨识，相机辨识后孪生与真笔墨迹 IoU 0.995–0.999",
         "链条笔毛随运笔方向在“散开 / 回折”之间切换；FEM 笔毛不跟运笔方向侧弯，网格加密后单例笔印变化达 23.5 mm"),
        ("速度", "笔印模型每秒 25,867 次更新（CPU）；写这个字 13 s，含机械臂仿真、学生网络和出图",
         f"FEM 每秒 {summary['steps_per_s']:.0f} 步（GPU，1 ms 步长）；写这个字 {summary['wall_s']:.0f} s"
         f"（笔毛物理 {summary['physics_s']:.0f} s + 出图 {summary['render_s']:.0f} s，不含机械臂）"),
        ("资源与许可", "CPU 即可；MuJoCo 安装包 72 MB（pip）；Apache-2.0",
         f"安装环境 23.8 GB（含 Kit 扩展）；每个进程显存 {summary['gpu_mib'] / 1024:.1f} GB；NVIDIA Omniverse 许可"),
        ("接入机械臂场景", "直接加载 UR3 + AG-105 的 MJCF 和整个工作台；纸面贴图可实时更新",
         "需要先由 MuJoCo 导出一份改好网格路径的副本才能导入；批量并行要另装 Isaac Lab（未测）"),
    ]
    col = (330, (row_w - 330) // 2, row_w - 330 - (row_w - 330) // 2)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    table_rows = [[wrap(probe, cell, bold[21] if r == 0 else f[19], c - 24) for cell, c in zip(row, col)]
                  for r, row in enumerate(table)]
    line_h = 29
    table_h = sum(max(len(c) for c in row) * line_h + 18 for row in table_rows)
    head_h = 120
    block_h = 36 + 30 + SHOT[1]
    height = head_h + 2 * block_h + 3 * GAP + 54 + table_h + 120
    img = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(img)

    d.text((MARGIN, 26), "毛笔仿真：为什么用 MuJoCo 而不是 Isaac Sim", fill=INK, font=bold[30])
    d.text((MARGIN, 74), f"同一条笔杆轨迹写「{args.char}」：轨迹由 MuJoCo 里的传感学生闭环写出；"
           "Isaac Sim 按记录的笔杆位姿逐毫秒回放，两边机位相同。", fill=MUTED, font=f[19])

    y = head_h
    rows = (
        ("mujoco_closeup", rec["inks_packed"][-1], rec["final_ink"].astype(bool), MJ_ACCENT,
         "MuJoCo 3.17：笔头是刚体，不变形；墨迹由标定过的笔印模型盖出", summary["iou_mujoco"]),
        ("isaac_closeup", isaac["inks_packed"][-1], isaac["final_ink"].astype(bool), IS_ACCENT,
         "Isaac Sim 6.2：PhysX FEM 笔毛（777 个节点）真实弯曲；墨迹由贴着纸的节点盖出", summary["iou_isaac"]),
    )
    for folder, _, final, accent, title, iou in rows:
        d.rectangle((MARGIN, y + 6, MARGIN + 6, y + 30), fill=accent)
        d.text((MARGIN + 16, y + 4), title, fill=INK, font=bold[21])
        y += 36
        x = MARGIN
        for k in MOMENTS:
            d.text((x, y), f"第 {k * 0.1:.1f} s", fill=MUTED, font=f[17])
            shot = Image.open(args.replay / folder / f"{k:06d}.png").convert("RGB").resize(SHOT, Image.LANCZOS)
            img.paste(shot, (x, y + 30))
            x += SHOT[0] + GAP
        d.text((x, y), f"写完：IoU {iou:.3f}", fill=INK, font=bold[21])
        cell = Image.fromarray(overlay(final[:side, :side], target)).resize((CELL, CELL), Image.NEAREST)
        img.paste(cell, (x, y + 30))
        d.rectangle((x, y + 30, x + CELL - 1, y + 30 + CELL - 1), outline=RULE)
        y += 30 + SHOT[1] + GAP
    d.text((MARGIN + 3 * (SHOT[0] + GAP), y - 4), "灰 = 目标，黑 = 目标内的墨，红 = 出界的墨", fill=MUTED, font=f[17])
    y += 34

    for r, row in enumerate(table_rows):
        h = max(len(c) for c in row) * line_h + 18
        if r == 0:
            d.rectangle((MARGIN, y, MARGIN + row_w, y + h), fill=(244, 244, 244))
        x = MARGIN
        for c, (lines, cw) in enumerate(zip(row, col)):
            colour = INK if r == 0 or c == 0 else (MJ_ACCENT if c == 1 else IS_ACCENT)
            font = bold[21] if r == 0 else (f[19] if c else bold[21].font_variant(size=19))
            for i, line in enumerate(lines):
                d.text((x + 12, y + 9 + i * line_h), line, fill=colour if r == 0 or c == 0 else INK, font=font)
            x += cw
        d.line((MARGIN, y + h, MARGIN + row_w, y + h), fill=RULE, width=1)
        y += h
    notes = (
        "结论：机械臂场景和毛笔都用 MuJoCo。需要 GPU 大批量并行时，同一份 MJCF 可以直接在 MuJoCo Warp 上跑，"
        "不必换到 Isaac。Isaac 的长处在 RTX 渲染画质。",
        "说明：这条轨迹是在 MuJoCo 笔印模型上训练的学生写的，换别的笔开环照写本身就吃亏；"
        "FEM 材料（E = 50 kPa）没有对真毛笔标定过。但笔毛模型不稳定、不可复现，这和轨迹从哪里来无关。"
        "Isaac 一列中“笔毛模型是否稳定”“接入机械臂场景”来自 2026-11-20 的引擎对比，其余来自 2026-12-02 的回放。"
        "数据：runs/engines/isaac_glyph/孩/，docs/engine_comparison.md。",
    )
    y += 16
    for note in notes:
        for line in wrap(d, note, f[17], row_w):
            d.text((MARGIN, y), line, fill=MUTED, font=f[17])
            y += 26
        y += 6
    img.crop((0, 0, width, y + 24)).save(args.replay / "engine_choice.png")


if __name__ == "__main__":
    main()
