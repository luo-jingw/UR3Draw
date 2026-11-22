"""SAM 2 mask proposals of a sketch target and point-prompted masks (needs the `segment` dependency group).

`SamProposals(model_id, device)` loads SAM 2 (`facebook/sam2.1-hiera-large` from the Hugging Face hub) twice: as the
automatic mask generator (default settings) and as the point predictor.
- `propose(rgb)` -> `MaskProposals` (`subject_review.py`): the generator's masks of an (H, W, 3) uint8 image, largest
  first.
- `from_points(rgb, points)` -> (H, W) bool: for each (x, y) image pixel of `points` the predictor's best mask of one
  positive point (largest predicted IoU of its three), the union over the points.
- `overlay(rgb, proposals, side)` -> (h, w, 3) uint8: the image beside the proposals painted in distinct colours
  (larger masks first, smaller on top), each with its id at its most interior pixel (largest distance to its
  border), scaled so that the longer side of each half is `side` px. It is what the reviewer reads.

This is the only module of the repository that imports torch or sam2; `sketch_targets/__init__.py` does not export
it.
"""

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.sam2_image_predictor import SAM2ImagePredictor
from scipy.ndimage import distance_transform_edt

from sketch_targets.subject_review import MaskProposals

PALETTE_SEED: int = 0  # colours of the overlay
LABEL_SIZE: int = 18  # px, id font size on the overlay


class SamProposals:
    def __init__(self, model_id: str, device: str) -> None:
        self.generator = SAM2AutomaticMaskGenerator.from_pretrained(model_id, device=device)
        self.predictor = SAM2ImagePredictor.from_pretrained(model_id, device=device)

    def propose(self, rgb: np.ndarray) -> MaskProposals:
        with torch.inference_mode():
            found = self.generator.generate(np.ascontiguousarray(rgb))
        found = sorted(found, key=lambda m: -int(m["area"]))
        return MaskProposals(masks=np.stack([m["segmentation"] for m in found]).astype(bool),
                             scores=np.array([float(m["predicted_iou"]) for m in found]))

    def from_points(self, rgb: np.ndarray, points: np.ndarray) -> np.ndarray:
        out = np.zeros(rgb.shape[:2], dtype=bool)
        with torch.inference_mode():
            self.predictor.set_image(np.ascontiguousarray(rgb))
            for x, y in np.asarray(points, dtype=float).reshape(-1, 2):
                masks, scores, _ = self.predictor.predict(point_coords=np.array([[x, y]]), point_labels=np.array([1]),
                                                          multimask_output=True)
                out |= masks[int(np.argmax(scores))].astype(bool)
        return out

    @staticmethod
    def overlay(rgb: np.ndarray, proposals: MaskProposals, side: int) -> np.ndarray:
        height, width = rgb.shape[:2]
        scale = side / float(max(height, width))
        size = (round(width * scale), round(height * scale))
        colours = np.random.default_rng(PALETTE_SEED).random((len(proposals.masks), 3)) * 0.75 + 0.25
        label = np.full((height, width), -1)
        for i in np.argsort([-m.sum() for m in proposals.masks], kind="stable"):
            label[proposals.masks[i]] = i
        grey = rgb.astype(np.float64).mean(axis=2, keepdims=True) / 255.0
        painted = np.where(label[..., None] >= 0, 0.55 * colours[np.clip(label, 0, None)] + 0.45 * grey, grey)
        right = Image.fromarray(np.rint(255 * painted).astype(np.uint8)).resize(size, Image.NEAREST)
        draw = ImageDraw.Draw(right)
        font = ImageFont.load_default(size=LABEL_SIZE)
        for i, mask in enumerate(proposals.masks):
            visible = label == i
            if not visible.any():
                continue
            inside = distance_transform_edt(np.pad(visible, 1))[1:-1, 1:-1]
            r, c = np.unravel_index(int(np.argmax(inside)), inside.shape)
            draw.text((c * scale, r * scale), str(i), fill=(0, 0, 0), font=font, anchor="mm", stroke_width=3,
                      stroke_fill=(255, 255, 255))
        left = Image.fromarray(np.ascontiguousarray(rgb)).resize(size, Image.LANCZOS)
        sheet = Image.new("RGB", (2 * size[0] + 8, size[1]), "white")
        sheet.paste(left, (0, 0))
        sheet.paste(right, (size[0] + 8, 0))
        return np.asarray(sheet)
