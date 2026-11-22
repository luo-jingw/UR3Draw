"""Subject masks of a sketch target set: SAM 2 proposals, then the reviewed selection written into the set.

Needs the `segment` dependency group (`uv sync --extra segment`); SAM 2 runs on `--device` (default cuda; cpu when
the GPU is taken, with `CUDA_VISIBLE_DEVICES=` set empty, since SAM 2 builds its position encoding on a visible GPU).

`propose`: for each target (`--targets`, all of the set when empty) the image SAM 2 sees is the source file in colour
(an `image_file` target: its crop box resized to the target's shape, Lanczos) or the grey target (paper white);
`SamProposals.propose` -> `<set>/proposals/<target>.npz` (masks, scores) and `<set>/proposals/<target>.png` (the
image beside the numbered masks, `SamProposals.overlay`).

The reviewer (an agent session) reads the overlays and writes `<set>/subject_review.json` (`SubjectReview`): per
target the ids of the proposals that make up the subject, point prompts (x, y image px; label 1 adds, 0 removes the
region SAM 2 segments from that point) and a note.

`apply`: for each selection in the review, `SubjectReview.compose` of its proposals with the regions of its point
prompts (`SamProposals.from_points`, loaded only when a selection has points) -> `TargetSet.set_subjects`; writes
`<set>/proposals/subjects.png`, every target with its subject tinted and outlined.

Usage (repository root):
  .venv/bin/python scripts/segment_subjects.py propose --target-set image_copy_v2
  .venv/bin/python scripts/segment_subjects.py apply --target-set image_copy_v2
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from sketch_targets.image_file import ImageFileSource
from sketch_targets.sam_proposals import SamProposals
from sketch_targets.subject_review import MaskProposals, SubjectReview
from sketch_targets.target_image import TargetImage
from sketch_targets.target_set import TargetSet

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
MODEL = "facebook/sam2.1-hiera-large"
REVIEW_FILE = "subject_review.json"
PROPOSALS_DIR = "proposals"
OVERLAY_SIDE = 640  # px, longer side of each half of an overlay
SHEET_HEIGHT = 320  # px, height of each target on the subjects sheet
TINT = np.array([0.95, 0.35, 0.2])  # colour of the subject on the sheet


def model_image(target: TargetImage) -> np.ndarray:
    """(H, W, 3) uint8: the image SAM 2 sees for `target`."""
    source = target.source
    if isinstance(source, ImageFileSource):
        with Image.open(source.path) as image:
            part = image.convert("RGB").crop(source.crop_box)
        height, width = target.shape
        if part.size != (width, height):
            part = part.resize((width, height), Image.Resampling.LANCZOS)
        return np.asarray(part, dtype=np.uint8)
    grey = np.rint(255.0 * (1.0 - target.darkness.astype(np.float64))).astype(np.uint8)
    return np.stack([grey] * 3, axis=-1)


def propose(targets: list[TargetImage], out: Path, model: SamProposals) -> None:
    out.mkdir(exist_ok=True)
    for target in targets:
        rgb = model_image(target)
        proposals = model.propose(rgb)
        np.savez_compressed(out / f"{target.name}.npz", masks=proposals.masks, scores=proposals.scores)
        Image.fromarray(SamProposals.overlay(rgb, proposals, OVERLAY_SIDE)).save(out / f"{target.name}.png")
        print(f"{target.name}: {len(proposals.masks)} proposals", flush=True)


def apply(target_set: TargetSet, set_name: str, targets: list[TargetImage], out: Path, device: str) -> None:
    review = SubjectReview.load(target_set.directory(set_name) / REVIEW_FILE)
    by_name = {t.name: t for t in targets}
    model = SamProposals(MODEL, device) if any(s.points for s in review.values()) else None
    subjects = {}
    for name, selection in review.items():
        target = by_name[name]
        stored = np.load(out / f"{name}.npz")
        proposals = MaskProposals(masks=stored["masks"], scores=stored["scores"])
        added = removed = None
        if selection.points:
            rgb = model_image(target)
            adds = np.array([(x, y) for x, y, label in selection.points if label == 1], dtype=float)
            drops = np.array([(x, y) for x, y, label in selection.points if label == 0], dtype=float)
            added = model.from_points(rgb, adds) if len(adds) else None
            removed = model.from_points(rgb, drops) if len(drops) else None
        subjects[name] = SubjectReview.compose(proposals, selection, added, removed)
        print(f"{name}: subject {subjects[name].mean():.3f} of the image", flush=True)
    target_set.set_subjects(set_name, subjects)
    tiles = []
    for name, subject in subjects.items():
        grey = 1.0 - by_name[name].darkness.astype(np.float64)[..., None]
        tinted = np.where(subject[..., None], 0.55 * grey + 0.45 * TINT, grey)
        outline = subject ^ ndimage.binary_erosion(subject, iterations=2)
        tinted[outline] = TINT * 0.6
        tile = Image.fromarray(np.rint(255 * tinted).astype(np.uint8))
        tiles.append(tile.resize((round(tile.width * SHEET_HEIGHT / tile.height), SHEET_HEIGHT), Image.LANCZOS))
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 8 * (len(tiles) - 1), SHEET_HEIGHT), "white")
    x = 0
    for tile in tiles:
        sheet.paste(tile, (x, 0))
        x += tile.width + 8
    sheet.save(out / "subjects.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("propose", "apply"))
    parser.add_argument("--target-set", required=True)
    parser.add_argument("--targets", default="", help="comma-separated target names; all of the set when empty")
    parser.add_argument("--root", type=Path, default=REPOSITORY_ROOT / "data/sketch_targets")
    parser.add_argument("--device", default="cuda", help="torch device of SAM 2: cuda or cpu")
    args = parser.parse_args()
    target_set = TargetSet(args.root)
    targets = target_set.load(args.target_set)
    if args.targets:
        wanted = args.targets.split(",")
        targets = [t for t in targets if t.name in wanted]
        missing = set(wanted) - {t.name for t in targets}
        if missing:
            raise SystemExit(f"unknown targets: {sorted(missing)}")
    out = target_set.directory(args.target_set) / PROPOSALS_DIR
    if args.command == "propose":
        propose(targets, out, SamProposals(MODEL, args.device))
    else:
        apply(target_set, args.target_set, targets, out, args.device)


if __name__ == "__main__":
    main()
