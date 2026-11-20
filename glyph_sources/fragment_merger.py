"""Assignment of ink fragments that no stroke region covers to the stroke region they touch most.

Works in target raster pixels. The unassigned ink (ink outside every stroke component) is split into 8-connected
fragments; each fragment joins the stroke component that shares the most pixels with the fragment's one-pixel
8-connected border. A fragment that touches no stroke component stays unassigned. Each component stays connected,
since a fragment joins only a component it touches.
"""

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import binary_dilation, find_objects, label

EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


class FragmentMerger:
    def merge(self, ink: np.ndarray, components: Sequence[np.ndarray]) -> tuple[list[np.ndarray], int]:
        """ink (H, W) bool, components S x (H, W) bool -> merged components and the number of pixels merged."""
        merged = [c.copy() for c in components]
        covered = np.zeros_like(ink)
        for c in merged:
            covered |= c
        labels, count = label(ink & ~covered, structure=EIGHT_CONNECTED)
        moved = 0
        height, width = ink.shape
        for index, box in enumerate(find_objects(labels), start=1):
            rows = slice(max(0, box[0].start - 1), min(height, box[0].stop + 1))
            cols = slice(max(0, box[1].start - 1), min(width, box[1].stop + 1))
            fragment = labels[rows, cols] == index
            border = binary_dilation(fragment, structure=EIGHT_CONNECTED) & ~fragment
            contact = [int(np.count_nonzero(border & c[rows, cols])) for c in merged]
            best = int(np.argmax(contact))
            if contact[best] == 0:
                continue
            merged[best][rows, cols] |= fragment
            moved += int(fragment.sum())
        return merged, moved
