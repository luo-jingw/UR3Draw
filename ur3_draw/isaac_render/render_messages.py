"""The messages between the pipeline (client) and the Isaac Sim render server, as bytes without pickle.

Wire format (`MessageCodec`): an 8-byte little-endian length of a UTF-8 JSON header, the header padded with spaces
to a multiple of `ALIGN` bytes, then the raw bytes of the message's arrays one after another, each starting at a
multiple of `ALIGN` bytes, so the decoded arrays are aligned (USD's `FromNumpy` refuses unaligned buffers). The header
holds the message kind, its scalar fields and, per array, its name, dtype, shape and byte offset. Both sides only need
numpy and the standard library; the connection carries one message per `send_bytes` / `recv_bytes`
(`multiprocessing.connection` on a Unix socket).

Kinds and their dataclasses:
- `SETUP` (`SceneSetup`, client -> server, once): the visible geoms of the MuJoCo model (type, size, rgba, meshes in
  the geom frame, a label each: `geom_label`, sent as one newline-joined scalar), which geom is the paper and which
  the brush tuft, the tuft's length and diameter, and the paper texture (`model.tex_data` layout: rows along the
  paper's -y from its +y edge, columns along its +x).
- `TEXTURE` (`TexturePatch`, client -> server): a rectangle of the paper texture that changed.
- `RENDER` (`RenderRequest`, client -> server): the simulation time, the geoms' world poses, the tool-tip site pose,
  the brush footprint (NaN when lifted), the paper top, and one camera: name, image size, vertical field of view,
  world pose (rotation columns: the camera's x, y, z axes; MuJoCo and USD cameras both look along -z with y up), with
  or without depth.
- `REPLY` (`RenderReply`, server -> client): the RGB image (top row first), the depth image (m along the optical
  axis, inf where nothing was hit; empty without depth) and the server's render time.
- `CLIP_NEAR`, `CLIP_FAR`: the clipping range of the server's cameras.
- `CLOSE` (client -> server): the server shuts down.
"""

import json
import struct
from dataclasses import dataclass

import numpy as np

SETUP: str = "setup"
TEXTURE: str = "texture"
RENDER: str = "render"
REPLY: str = "reply"
CLOSE: str = "close"
HEADER_LENGTH: struct.Struct = struct.Struct("<Q")
ALIGN: int = 16  # bytes
CLIP_NEAR: float = 0.005  # m, the server cameras' clipping range
CLIP_FAR: float = 50.0  # m


@dataclass(frozen=True)
class Message:
    kind: str
    scalars: dict[str, float | int | str | bool]
    arrays: dict[str, np.ndarray]


class MessageCodec:
    @staticmethod
    def encode(message: Message) -> bytes:
        entries, blobs, offset = [], [], 0
        for name, array in message.arrays.items():
            data = np.ascontiguousarray(array)
            entries.append({"name": name, "dtype": data.dtype.str, "shape": list(data.shape), "offset": offset})
            pad = -data.nbytes % ALIGN
            blobs.append(data.tobytes() + b"\0" * pad)
            offset += data.nbytes + pad
        header = json.dumps({"kind": message.kind, "scalars": message.scalars, "arrays": entries}).encode()
        header += b" " * (-(HEADER_LENGTH.size + len(header)) % ALIGN)
        return HEADER_LENGTH.pack(len(header)) + header + b"".join(blobs)

    @staticmethod
    def decode(data: bytes) -> Message:
        (length,) = HEADER_LENGTH.unpack_from(data, 0)
        start = HEADER_LENGTH.size
        header = json.loads(data[start:start + length].decode())
        body = memoryview(data)[start + length:]
        arrays = {}
        for entry in header["arrays"]:
            dtype = np.dtype(entry["dtype"])
            count = int(np.prod(entry["shape"], dtype=np.int64))
            arrays[entry["name"]] = np.frombuffer(body, dtype=dtype, count=count,
                                                  offset=entry["offset"]).reshape(entry["shape"])
        return Message(kind=header["kind"], scalars=header["scalars"], arrays=arrays)


@dataclass(frozen=True)
class SceneSetup:
    types: np.ndarray  # (n,) int32, mjtGeom
    sizes: np.ndarray  # (n, 3) float64, mjModel.geom_size
    rgba: np.ndarray  # (n, 4) float32
    mesh_of: np.ndarray  # (n, 4) int64: vertex start, vertex count, face start, face count; -1 starts without a mesh
    mesh_vert: np.ndarray  # (V, 3) float32, geom frame
    mesh_face: np.ndarray  # (F, 3) int32
    paper_index: int  # into the n geoms
    tuft_index: int
    tuft_length: float  # m
    tuft_diameter: float  # m
    texture: np.ndarray  # (H, W, 3) uint8, sRGB
    labels: tuple[str, ...]  # per geom, `geom_label`

    def message(self) -> Message:
        return Message(SETUP, {"paper_index": self.paper_index, "tuft_index": self.tuft_index,
                               "tuft_length": self.tuft_length, "tuft_diameter": self.tuft_diameter,
                               "labels": "\n".join(self.labels)},
                       {"types": self.types, "sizes": self.sizes, "rgba": self.rgba, "mesh_of": self.mesh_of,
                        "mesh_vert": self.mesh_vert, "mesh_face": self.mesh_face, "texture": self.texture})

    @staticmethod
    def of(message: Message) -> "SceneSetup":
        s, a = message.scalars, message.arrays
        return SceneSetup(types=a["types"], sizes=a["sizes"], rgba=a["rgba"], mesh_of=a["mesh_of"],
                          mesh_vert=a["mesh_vert"], mesh_face=a["mesh_face"], paper_index=int(s["paper_index"]),
                          tuft_index=int(s["tuft_index"]), tuft_length=float(s["tuft_length"]),
                          tuft_diameter=float(s["tuft_diameter"]), texture=a["texture"],
                          labels=tuple(str(s["labels"]).split("\n")))


@dataclass(frozen=True)
class TexturePatch:
    row: int
    col: int
    rgb: np.ndarray  # (h, w, 3) uint8, sRGB

    def message(self) -> Message:
        return Message(TEXTURE, {"row": self.row, "col": self.col}, {"rgb": self.rgb})

    @staticmethod
    def of(message: Message) -> "TexturePatch":
        return TexturePatch(row=int(message.scalars["row"]), col=int(message.scalars["col"]),
                            rgb=message.arrays["rgb"])


@dataclass(frozen=True)
class RenderRequest:
    camera: str
    height: int
    width: int
    fovy: float  # deg
    rotation: np.ndarray  # (3, 3) world, columns the camera axes
    position: np.ndarray  # (3,) world, m
    depth: bool
    xpos: np.ndarray  # (n, 3) geom world positions
    xmat: np.ndarray  # (n, 9) geom world rotations, row-major
    tip: np.ndarray  # (12,) tool-tip site position and row-major rotation
    footprint: np.ndarray  # (7,) belly centre xy, belly radius, bristle tip xy, bristle direction xy; NaN lifted
    paper_top: float  # m, world z
    time: float  # s, simulation time of the state

    def message(self) -> Message:
        return Message(RENDER, {"camera": self.camera, "height": self.height, "width": self.width,
                                "fovy": self.fovy, "depth": self.depth, "paper_top": self.paper_top,
                                "time": self.time},
                       {"rotation": self.rotation, "position": self.position, "xpos": self.xpos, "xmat": self.xmat,
                        "tip": self.tip, "footprint": self.footprint})

    @staticmethod
    def of(message: Message) -> "RenderRequest":
        s, a = message.scalars, message.arrays
        return RenderRequest(camera=str(s["camera"]), height=int(s["height"]), width=int(s["width"]),
                             fovy=float(s["fovy"]), rotation=a["rotation"], position=a["position"],
                             depth=bool(s["depth"]), xpos=a["xpos"], xmat=a["xmat"], tip=a["tip"],
                             footprint=a["footprint"], paper_top=float(s["paper_top"]), time=float(s["time"]))


@dataclass(frozen=True)
class RenderReply:
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32, or (0, 0) without depth
    render_s: float  # server time from the request's arrival to the images' readback

    def message(self) -> Message:
        return Message(REPLY, {"render_s": self.render_s}, {"rgb": self.rgb, "depth": self.depth})

    @staticmethod
    def of(message: Message) -> "RenderReply":
        return RenderReply(rgb=message.arrays["rgb"], depth=message.arrays["depth"],
                           render_s=float(message.scalars["render_s"]))
