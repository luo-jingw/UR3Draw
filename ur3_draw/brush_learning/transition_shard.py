"""On-disk shard of recorded episodes (`EpisodeTransitions`): one `.npz` with the per-step arrays concatenated over
episodes and offsets that cut them apart again.

Arrays: `states` (sum(T + 1), STATE_DIM), `actions` (sum T, 3), `poses` (sum(T + 1), 3), `footprints` (sum T,
INK_SUBSTEPS, FOOTPRINT_DIM) float32, `valid` (sum T, INK_SUBSTEPS) bool, `contact_path` (sum M, 2) float32,
`mask_box` (E, 4), the masks bit-packed row by row (`mask_bits`, `mask_offset`), and the offsets `step_offset` (E + 1,)
into the per-step arrays, `path_offset` (E + 1,) into the contact paths. Episode e has steps
step_offset[e] ... step_offset[e + 1] - 1, and states and poses rows step_offset[e] + e ... step_offset[e + 1] + e.
"""

from pathlib import Path

import numpy as np

from ur3_draw.brush_learning.transition_recorder import EpisodeTransitions


class TransitionShard:
    @staticmethod
    def save(path: Path, episodes: list[EpisodeTransitions]) -> None:
        steps = np.cumsum([0] + [len(e.actions) for e in episodes])
        paths = np.cumsum([0] + [len(e.contact_path) for e in episodes])
        bits = [np.packbits(e.mask, axis=None) for e in episodes]
        mask_offset = np.cumsum([0] + [len(b) for b in bits])
        np.savez_compressed(
            path, states=np.concatenate([e.states for e in episodes]).astype(np.float32),
            actions=np.concatenate([e.actions for e in episodes]).astype(np.float32),
            poses=np.concatenate([e.poses for e in episodes]).astype(np.float32),
            footprints=np.concatenate([e.footprints for e in episodes]).astype(np.float32),
            valid=np.concatenate([e.valid for e in episodes]),
            contact_path=np.concatenate([e.contact_path for e in episodes]).astype(np.float32),
            mask_box=np.stack([e.mask_box for e in episodes]), mask_bits=np.concatenate(bits),
            mask_offset=mask_offset, step_offset=steps, path_offset=paths)

    @staticmethod
    def load(path: Path) -> list[EpisodeTransitions]:
        with np.load(path) as f:
            z = {key: f[key] for key in f.files}
        out = []
        steps, paths, moff = z["step_offset"], z["path_offset"], z["mask_offset"]
        for e in range(len(steps) - 1):
            s0, s1 = int(steps[e]), int(steps[e + 1])
            box = z["mask_box"][e]
            shape = (int(box[2] - box[0]), int(box[3] - box[1]))
            bits = z["mask_bits"][int(moff[e]):int(moff[e + 1])]
            mask = np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape).astype(bool)
            out.append(EpisodeTransitions(
                states=z["states"][s0 + e:s1 + e + 1], actions=z["actions"][s0:s1], poses=z["poses"][s0 + e:s1 + e + 1],
                footprints=z["footprints"][s0:s1], valid=z["valid"][s0:s1],
                contact_path=z["contact_path"][int(paths[e]):int(paths[e + 1])], mask_box=box, mask=mask))
        return out
