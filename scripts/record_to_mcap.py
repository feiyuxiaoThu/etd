#!/usr/bin/env python3
"""Convert GaeaRT ``.ad.record`` + OT-MPC diagnostic CSV to offline Foxglove ``.mcap``.

Zero ``.proto`` compilation: every topic is encoded as JSON with an embedded
JSON Schema (``foxglove.FrameTransform``, ``foxglove.SceneUpdate`` and a flat
``etd.OTMPCDiag`` object).  The MCAP v0 writer is implemented in pure Python
(Header / Schema / Channel / Message / DataEnd / Summary+Statistics / Footer
with CRC-32) so it works with or without the third-party ``mcap`` package.

Usage examples::

    python scripts/record_to_mcap.py \
        --otmpc-record examples/foxglove_sample_113400/otmpc_113400_20s.ad.record \
        --diag-csv examples/foxglove_sample_113400/diag_113400_pred.csv \
        --out /tmp/otmpc_sample_only.mcap --inspect

    python scripts/record_to_mcap.py \
        --raw-record /data/.../ad.record \
        --otmpc-record examples/foxglove_sample_113400/otmpc_113400_20s.ad.record \
        --diag-csv examples/foxglove_sample_113400/diag_113400_pred.csv \
        --only-hard-windows --out /tmp/otmpc_hard.mcap --inspect
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Iterable, Sequence

# ---------------------------------------------------------------------------
# Vehicle geometry (robotruck_vehicle_param.yaml, base_link frame)
# ---------------------------------------------------------------------------
TRACTOR_LENGTH = 7.50
TRACTOR_WIDTH = 3.056
TRACTOR_HEIGHT = 3.30
TRACTOR_REAR_OVERHANG = 1.504
TRACTOR_CENTER_X = 0.5 * TRACTOR_LENGTH - TRACTOR_REAR_OVERHANG  # +2.246
TRACTOR_CENTER_Z = 0.5 * TRACTOR_HEIGHT  # 1.65

HITCH_X = 0.326  # fifth wheel ahead of rear axle
TRAILER_LENGTH = 13.00
TRAILER_WIDTH = 2.55
TRAILER_HEIGHT = 3.80
TRAILER_WHEELBASE = 8.095
TRAILER_REAR_OVERHANG = 3.55
HITCH_OFFSET = -0.326
TRAILER_CENTER_OFFSET = (TRAILER_WHEELBASE + TRAILER_REAR_OVERHANG) - 0.5 * TRAILER_LENGTH  # 5.145
TRAILER_CENTER_Z = 0.5 * TRAILER_HEIGHT  # 1.90

TRACTOR_DISC_RADIUS = 0.5 * TRACTOR_WIDTH  # 1.528
TRAILER_DISC_RADIUS = 0.5 * TRAILER_WIDTH  # 1.275

MAX_HITCH_DEG = 65.0
LANE_HALF_WIDTH = 3.25
PRED_HORIZON = 40
PRED_DT = 0.1
GHOST_TARGET_TIMES = (1.0, 2.0, 3.0, 4.0)

# ---------------------------------------------------------------------------
# Canonical topic names (must match docs/foxglove_otmpc_layout.json)
# ---------------------------------------------------------------------------
TOPICS = [
    "/tf",
    "/viz/ego_truck",
    "/viz/ego_discs",
    "/viz/traj_diffusion",
    "/viz/traj_guard",
    "/viz/traj_ilqr_main",
    "/viz/traj_ilqr_redundency",
    "/viz/traj_otmpc",
    "/viz/ghost_trailer",
    "/viz/obstacles",
    "/viz/obs_pred_cv",
    "/viz/obs_pred_neural",
    "/viz/road_corridor",
    "/diag/otmpc",
]

DIAG_COLUMNS = [
    "seq",
    "ts",
    "elapsed_ms",
    "mrm",
    "cost",
    "v0",
    "hitch_deg",
    "n_obs",
    "pred_matched",
    "n_diff",
    "n_guard",
    "trc_gap_m",
    "trl_gap_m",
    "max_hitch_deg",
    "max_alat",
    "max_dkappa",
    "path_len_m",
    "pred_vs_cv_max_dev_m",
]
DIAG_INT_COLUMNS = {"seq", "mrm", "n_obs", "pred_matched", "n_diff", "n_guard"}


def _time_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "sec": {"type": "integer", "minimum": 0},
            "nsec": {"type": "integer", "minimum": 0, "maximum": 999999999},
        },
        "required": ["sec", "nsec"],
    }


def _vec3_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "x": {"type": "number"},
            "y": {"type": "number"},
            "z": {"type": "number"},
        },
        "required": ["x", "y", "z"],
    }


def _quat_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "x": {"type": "number"},
            "y": {"type": "number"},
            "z": {"type": "number"},
            "w": {"type": "number"},
        },
        "required": ["x", "y", "z", "w"],
    }


def _color_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "r": {"type": "number"},
            "g": {"type": "number"},
            "b": {"type": "number"},
            "a": {"type": "number"},
        },
        "required": ["r", "g", "b", "a"],
    }


def _pose_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "position": _vec3_schema(),
            "orientation": _quat_schema(),
        },
        "required": ["position", "orientation"],
    }


def _scene_update_schema() -> dict[str, Any]:
    line_schema = {
        "type": "object",
        "properties": {
            "type": {"type": "integer", "enum": [0, 1, 2]},
            "pose": _pose_schema(),
            "thickness": {"type": "number"},
            "scale_invariant": {"type": "boolean"},
            "points": {"type": "array", "items": _vec3_schema()},
            "color": _color_schema(),
            "colors": {"type": "array", "items": _color_schema()},
            "indices": {"type": "array", "items": {"type": "integer"}},
        },
        "required": ["type", "pose", "thickness", "points", "color"],
    }
    cube_schema = {
        "type": "object",
        "properties": {
            "pose": _pose_schema(),
            "size": _vec3_schema(),
            "color": _color_schema(),
        },
        "required": ["pose", "size", "color"],
    }
    sphere_schema = {
        "type": "object",
        "properties": {
            "pose": _pose_schema(),
            "size": _vec3_schema(),
            "color": _color_schema(),
        },
        "required": ["pose", "size", "color"],
    }
    arrow_schema = {
        "type": "object",
        "properties": {
            "pose": _pose_schema(),
            "shaft_length": {"type": "number"},
            "shaft_diameter": {"type": "number"},
            "head_length": {"type": "number"},
            "head_diameter": {"type": "number"},
            "color": _color_schema(),
        },
        "required": ["pose", "shaft_length", "shaft_diameter", "head_length", "head_diameter", "color"],
    }
    triangle_schema = {
        "type": "object",
        "properties": {
            "pose": _pose_schema(),
            "points": {"type": "array", "items": _vec3_schema()},
            "color": _color_schema(),
        },
        "required": ["pose", "points", "color"],
    }
    entity_schema = {
        "type": "object",
        "properties": {
            "timestamp": _time_schema(),
            "frame_id": {"type": "string"},
            "id": {"type": "string"},
            "lifetime": _time_schema(),
            "frame_locked": {"type": "boolean"},
            "metadata": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string"},
                        "value": {"type": "string"},
                    },
                    "required": ["key", "value"],
                },
            },
            "arrows": {"type": "array", "items": arrow_schema},
            "cubes": {"type": "array", "items": cube_schema},
            "spheres": {"type": "array", "items": sphere_schema},
            "lines": {"type": "array", "items": line_schema},
            "triangles": {"type": "array", "items": triangle_schema},
        },
        "required": ["timestamp", "frame_id", "id"],
    }
    deletion_schema = {
        "type": "object",
        "properties": {
            "timestamp": _time_schema(),
            "type": {"type": "integer", "enum": [0, 1]},
            "id": {"type": "string"},
        },
        "required": ["timestamp", "type", "id"],
    }
    return {
        "type": "object",
        "properties": {
            "deletions": {"type": "array", "items": deletion_schema},
            "entities": {"type": "array", "items": entity_schema},
        },
        "required": ["deletions", "entities"],
    }


def _frame_transform_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "timestamp": _time_schema(),
            "parent_frame_id": {"type": "string"},
            "child_frame_id": {"type": "string"},
            "translation": _vec3_schema(),
            "rotation": _quat_schema(),
        },
        "required": ["timestamp", "parent_frame_id", "child_frame_id", "translation", "rotation"],
    }


def _diag_schema() -> dict[str, Any]:
    props: dict[str, Any] = {}
    for col in DIAG_COLUMNS:
        props[col] = {"type": "integer"} if col in DIAG_INT_COLUMNS else {"type": "number"}
    return {
        "type": "object",
        "properties": props,
        "required": list(DIAG_COLUMNS),
    }


SCHEMA_DEFS: dict[str, dict[str, Any]] = {
    "foxglove.FrameTransform": _frame_transform_schema(),
    "foxglove.SceneUpdate": _scene_update_schema(),
    "etd.OTMPCDiag": _diag_schema(),
}


# ---------------------------------------------------------------------------
# Math / formatting helpers
# ---------------------------------------------------------------------------
def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quat_from_yaw(yaw: float) -> dict[str, float]:
    half = 0.5 * yaw
    return {"x": 0.0, "y": 0.0, "z": math.sin(half), "w": math.cos(half)}


def yaw_from_quat(qx: float, qy: float, qz: float, qw: float) -> float | None:
    n2 = qx * qx + qy * qy + qz * qz + qw * qw
    if n2 <= 1e-6:
        return None
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def normalize_quat(qx: float, qy: float, qz: float, qw: float) -> dict[str, float]:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n <= 1e-9:
        return {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}
    return {"x": qx / n, "y": qy / n, "z": qz / n, "w": qw / n}


def extract_yaw_and_quat(msg: Any) -> tuple[float, dict[str, float]]:
    """Prefer orientation quaternion; fall back to heading (degrees or radians)."""
    ori = getattr(msg, "orientation", None)
    if ori is not None:
        qx = float(getattr(ori, "qx", 0.0))
        qy = float(getattr(ori, "qy", 0.0))
        qz = float(getattr(ori, "qz", 0.0))
        qw = float(getattr(ori, "qw", 0.0))
        yaw = yaw_from_quat(qx, qy, qz, qw)
        if yaw is not None:
            return wrap_angle(yaw), normalize_quat(qx, qy, qz, qw)
    h = float(getattr(msg, "heading", 0.0))
    if abs(h) > 2.0 * math.pi:
        h = math.radians(h)
    yaw = wrap_angle(h)
    return yaw, quat_from_yaw(yaw)


def sanitize(obj: Any) -> Any:
    """Recursively coerce numeric values to JSON-safe finite primitives."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else 0.0
    return obj


def time_msg(ts_s: float) -> dict[str, int]:
    sec = int(math.floor(ts_s))
    nsec = int(round((ts_s - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    return {"sec": sec, "nsec": max(0, nsec)}


def _color(r: float, g: float, b: float, a: float = 1.0) -> dict[str, float]:
    return {"r": float(r), "g": float(g), "b": float(b), "a": float(a)}


def _pose(
    x: float,
    y: float,
    z: float = 0.0,
    yaw: float = 0.0,
    quat: dict[str, float] | None = None,
) -> dict[str, Any]:
    return {
        "position": {"x": float(x), "y": float(y), "z": float(z)},
        "orientation": quat if quat is not None else quat_from_yaw(yaw),
    }


def _identity_pose() -> dict[str, Any]:
    return {
        "position": {"x": 0.0, "y": 0.0, "z": 0.0},
        "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
    }


def _line_prim(
    points: Sequence[tuple[float, float, float] | dict[str, float]],
    color: dict[str, float],
    thickness: float = 0.1,
    line_type: int = 0,
    dashed: bool = False,
) -> dict[str, Any]:
    pts = []
    for p in points:
        if isinstance(p, dict):
            pts.append({"x": float(p["x"]), "y": float(p["y"]), "z": float(p["z"])})
        else:
            pts.append({"x": float(p[0]), "y": float(p[1]), "z": float(p[2])})
    if dashed and len(pts) >= 2:
        dashed_pts = []
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            mid = {
                "x": 0.5 * (a["x"] + b["x"]),
                "y": 0.5 * (a["y"] + b["y"]),
                "z": 0.5 * (a["z"] + b["z"]),
            }
            dashed_pts.append(a)
            dashed_pts.append(mid)
        pts = dashed_pts
        line_type = 2
    return {
        "type": int(line_type),
        "pose": _identity_pose(),
        "thickness": float(thickness),
        "scale_invariant": False,
        "points": pts,
        "color": color,
    }


def _scene_entity(
    entity_id: str,
    frame_id: str,
    ts_s: float,
    lines: list[dict[str, Any]] | None = None,
    cubes: list[dict[str, Any]] | None = None,
    spheres: list[dict[str, Any]] | None = None,
    arrows: list[dict[str, Any]] | None = None,
    triangles: list[dict[str, Any]] | None = None,
    lifetime: dict[str, int] | None = None,
) -> dict[str, Any]:
    ent: dict[str, Any] = {
        "timestamp": time_msg(ts_s),
        "frame_id": frame_id,
        "id": entity_id,
    }
    if lifetime is not None:
        ent["lifetime"] = lifetime
    if lines:
        ent["lines"] = lines
    if cubes:
        ent["cubes"] = cubes
    if spheres:
        ent["spheres"] = spheres
    if arrows:
        ent["arrows"] = arrows
    if triangles:
        ent["triangles"] = triangles
    return ent


def _delete_all(ts_s: float) -> list[dict[str, Any]]:
    return [{"timestamp": time_msg(ts_s), "type": 1, "id": ""}]


DYNAMIC_DELETE_TOPICS = frozenset(
    {
        "/viz/obstacles",
        "/viz/obs_pred_cv",
        "/viz/obs_pred_neural",
        "/viz/road_corridor",
        "/viz/traj_diffusion",
        "/viz/traj_guard",
    }
)


def scene_update(
    ts_s: float,
    frame_id: str,
    entities: list[dict[str, Any]],
    deletions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    # Official foxglove.SceneUpdate has only deletions + entities; frame_id lives
    # on each SceneEntity.
    del frame_id
    return {"deletions": list(deletions or []), "entities": entities}


# ---------------------------------------------------------------------------
# Pure-Python MCAP v0 writer / reader
# ---------------------------------------------------------------------------
MCAP_MAGIC = b"\x89MCAP0\r\n"
OP_HEADER = 0x01
OP_FOOTER = 0x02
OP_SCHEMA = 0x03
OP_CHANNEL = 0x04
OP_MESSAGE = 0x05
OP_DATA_END = 0x0F
OP_STATISTICS = 0x0B
OP_SUMMARY_OFFSET = 0x0E


def _rec(opcode: int, body: bytes) -> bytes:
    return struct.pack("<BQ", opcode, len(body)) + body


def _pstr(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _pmap(mapping: dict[str, str]) -> bytes:
    body = b"".join(_pstr(k) + _pstr(v) for k, v in mapping.items())
    return struct.pack("<I", len(body)) + body


def _schema_record(schema_id: int, name: str, encoding: str, data: bytes) -> bytes:
    body = struct.pack("<H", schema_id) + _pstr(name) + _pstr(encoding)
    body += struct.pack("<I", len(data)) + data
    return _rec(OP_SCHEMA, body)


def _channel_record(
    channel_id: int, schema_id: int, topic: str, message_encoding: str
) -> bytes:
    body = struct.pack("<HH", channel_id, schema_id)
    body += _pstr(topic) + _pstr(message_encoding) + _pmap({})
    return _rec(OP_CHANNEL, body)


def _message_record(
    channel_id: int, sequence: int, log_time_ns: int, publish_time_ns: int, data: bytes
) -> bytes:
    body = struct.pack("<HIQQ", channel_id, sequence, log_time_ns, publish_time_ns) + data
    return _rec(OP_MESSAGE, body)


def _statistics_record(
    message_count: int,
    schema_count: int,
    channel_count: int,
    channel_counts: dict[int, int],
    start_ns: int,
    end_ns: int,
) -> bytes:
    body = struct.pack(
        "<QHIIIIQQI",
        message_count,
        schema_count,
        channel_count,
        0,  # attachments
        0,  # metadata
        0,  # chunks (unchunked output)
        start_ns,
        end_ns,
        len(channel_counts) * 10,
    )
    for cid, count in sorted(channel_counts.items()):
        body += struct.pack("<HQ", cid, count)
    return _rec(OP_STATISTICS, body)


def _summary_offset_record(group_opcode: int, group_start: int, group_length: int) -> bytes:
    return _rec(OP_SUMMARY_OFFSET, struct.pack("<BQQ", group_opcode, group_start, group_length))


class MCAPWriter:
    """Minimal unchunked MCAP v0 writer with summary, statistics and CRC-32."""

    def __init__(self, path: str | Path, library: str = "etd-record-to-mcap/1.0"):
        self.path = Path(path)
        self.library = library
        self._schemas: list[tuple[int, str, str, bytes]] = []
        self._channels: list[tuple[int, int, str, str]] = []
        self._messages: list[tuple[int, int, int, int, bytes]] = []
        self._schema_ids: dict[str, int] = {}
        self._channel_ids: dict[str, int] = {}
        self._seq: dict[int, int] = {}

    def add_schema(self, name: str, encoding: str, data: bytes) -> int:
        if name in self._schema_ids:
            return self._schema_ids[name]
        sid = len(self._schemas) + 1
        self._schema_ids[name] = sid
        self._schemas.append((sid, name, encoding, data))
        return sid

    def add_channel(self, topic: str, message_encoding: str, schema_id: int) -> int:
        if topic in self._channel_ids:
            return self._channel_ids[topic]
        cid = len(self._channels) + 1
        self._channel_ids[topic] = cid
        self._channels.append((cid, schema_id, topic, message_encoding))
        return cid

    def add_message(
        self,
        topic: str,
        log_time_ns: int,
        data: bytes,
        publish_time_ns: int | None = None,
        sequence: int | None = None,
    ) -> None:
        if topic not in self._channel_ids:
            raise KeyError(f"channel not registered: {topic}")
        cid = self._channel_ids[topic]
        if sequence is None:
            sequence = self._seq.get(cid, 0)
            self._seq[cid] = sequence + 1
        if publish_time_ns is None:
            publish_time_ns = log_time_ns
        self._messages.append((int(log_time_ns), cid, int(sequence), int(publish_time_ns), data))

    def close(self) -> None:
        header_rec = _rec(
            OP_HEADER, _pstr("") + _pstr(self.library)
        )
        schema_recs = [
            _schema_record(sid, name, enc, data) for sid, name, enc, data in self._schemas
        ]
        channel_recs = [
            _channel_record(cid, sid, topic, enc)
            for cid, sid, topic, enc in self._channels
        ]
        # Stable chronological order, preserving insertion order on ties.
        ordered = sorted(enumerate(self._messages), key=lambda item: (item[1][0], item[0]))
        message_recs = []
        channel_counts: dict[int, int] = {}
        start_ns = None
        end_ns = None
        for _, (log_ns, cid, seq, pub_ns, data) in ordered:
            message_recs.append(_message_record(cid, seq, log_ns, pub_ns, data))
            channel_counts[cid] = channel_counts.get(cid, 0) + 1
            if start_ns is None or log_ns < start_ns:
                start_ns = log_ns
            if end_ns is None or log_ns > end_ns:
                end_ns = log_ns

        data_prefix = (
            MCAP_MAGIC
            + header_rec
            + b"".join(schema_recs)
            + b"".join(channel_recs)
            + b"".join(message_recs)
        )
        data_crc = zlib.crc32(data_prefix) & 0xFFFFFFFF
        data_end_rec = _rec(OP_DATA_END, struct.pack("<I", data_crc))
        data_bytes = data_prefix + data_end_rec

        summary_start = len(data_bytes)
        summary = bytearray()
        # Repeated schemas.
        group_start = summary_start
        group = b"".join(schema_recs)
        summary.extend(group)
        offsets = [(OP_SCHEMA, group_start, len(group))]
        # Repeated channels.
        group_start = summary_start + len(summary)
        group = b"".join(channel_recs)
        summary.extend(group)
        offsets.append((OP_CHANNEL, group_start, len(group)))
        # Statistics.
        group_start = summary_start + len(summary)
        stats = _statistics_record(
            len(self._messages),
            len(self._schemas),
            len(self._channels),
            channel_counts,
            start_ns or 0,
            end_ns or 0,
        )
        summary.extend(stats)
        offsets.append((OP_STATISTICS, group_start, len(stats)))
        # Summary offsets.
        summary_offset_start = summary_start + len(summary)
        for opcode, start, length in offsets:
            summary.extend(_summary_offset_record(opcode, start, length))

        summary_bytes = bytes(summary)
        footer_prefix = struct.pack(
            "<BQQQ", OP_FOOTER, 20, summary_start, summary_offset_start
        )
        summary_crc = zlib.crc32(summary_bytes)
        summary_crc = zlib.crc32(footer_prefix, summary_crc) & 0xFFFFFFFF
        footer_rec = footer_prefix + struct.pack("<I", summary_crc)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "wb") as f:
            f.write(data_bytes)
            f.write(summary_bytes)
            f.write(footer_rec)
            f.write(MCAP_MAGIC)


def _read_pstr(buf: bytes, pos: int) -> tuple[str, int]:
    (length,) = struct.unpack_from("<I", buf, pos)
    pos += 4
    return buf[pos : pos + length].decode("utf-8"), pos + length


def read_mcap(path: str | Path) -> dict[str, Any]:
    """Parse an MCAP v0 file (including summary) with CRC validation."""
    raw = Path(path).read_bytes()
    if len(raw) < 16 or raw[:8] != MCAP_MAGIC or raw[-8:] != MCAP_MAGIC:
        raise ValueError("not an MCAP v0 file (bad magic)")
    pos = 8
    limit = len(raw) - 8
    header: dict[str, Any] = {}
    schemas: dict[int, dict[str, Any]] = {}
    channels: dict[int, dict[str, Any]] = {}
    messages: list[dict[str, Any]] = []
    statistics: dict[str, Any] | None = None
    data_end: dict[str, Any] | None = None
    footer: dict[str, Any] | None = None
    data_end_start = None
    footer_start = None
    in_summary = False
    while pos < limit:
        rec_start = pos
        opcode, length = struct.unpack_from("<BQ", raw, pos)
        pos += 9
        body = raw[pos : pos + length]
        pos += length
        if opcode == OP_HEADER:
            profile, p = _read_pstr(body, 0)
            library, _ = _read_pstr(body, p)
            header = {"profile": profile, "library": library}
        elif opcode == OP_SCHEMA:
            sid = struct.unpack_from("<H", body, 0)[0]
            name, p = _read_pstr(body, 2)
            encoding, p = _read_pstr(body, p)
            (dlen,) = struct.unpack_from("<I", body, p)
            p += 4
            schemas[sid] = {
                "id": sid,
                "name": name,
                "encoding": encoding,
                "data": body[p : p + dlen],
            }
        elif opcode == OP_CHANNEL:
            cid, sid = struct.unpack_from("<HH", body, 0)
            topic, p = _read_pstr(body, 4)
            encoding, p = _read_pstr(body, p)
            channels[cid] = {
                "id": cid,
                "schema_id": sid,
                "topic": topic,
                "message_encoding": encoding,
            }
        elif opcode == OP_MESSAGE:
            cid, seq, log_ns, pub_ns = struct.unpack_from("<HIQQ", body, 0)
            payload = body[22:]
            if not in_summary:
                messages.append(
                    {
                        "channel_id": cid,
                        "topic": channels.get(cid, {}).get("topic", f"channel:{cid}"),
                        "sequence": seq,
                        "log_time": log_ns,
                        "publish_time": pub_ns,
                        "data": payload,
                    }
                )
        elif opcode == OP_DATA_END:
            (crc,) = struct.unpack_from("<I", body, 0)
            data_end = {"data_section_crc": crc}
            data_end_start = rec_start
            in_summary = True
        elif opcode == OP_STATISTICS:
            (
                message_count,
                schema_count,
                channel_count,
                attachment_count,
                metadata_count,
                chunk_count,
                start_ns,
                end_ns,
                map_len,
            ) = struct.unpack_from("<QHIIIIQQI", body, 0)
            p = struct.calcsize("<QHIIIIQQI")
            counts: dict[int, int] = {}
            end = p + map_len
            while p < end:
                cid, count = struct.unpack_from("<HQ", body, p)
                counts[cid] = count
                p += 10
            statistics = {
                "message_count": message_count,
                "schema_count": schema_count,
                "channel_count": channel_count,
                "attachment_count": attachment_count,
                "metadata_count": metadata_count,
                "chunk_count": chunk_count,
                "message_start_time": start_ns,
                "message_end_time": end_ns,
                "channel_message_counts": counts,
            }
        elif opcode == OP_FOOTER:
            summary_start, summary_offset_start, summary_crc = struct.unpack_from(
                "<QQI", body, 0
            )
            footer = {
                "summary_start": summary_start,
                "summary_offset_start": summary_offset_start,
                "summary_crc": summary_crc,
            }
            footer_start = rec_start
            break
        # Unknown/other records in summary are ignored.

    if footer is None or data_end is None:
        raise ValueError("MCAP missing DataEnd or Footer record")
    # Validate data section CRC (magic + header + schemas/channels/messages).
    calc_data_crc = zlib.crc32(raw[:data_end_start]) & 0xFFFFFFFF
    if calc_data_crc != data_end["data_section_crc"]:
        raise ValueError("MCAP data section CRC mismatch")
    # Validate summary CRC.
    if footer_start is not None:
        summary_bytes = raw[footer["summary_start"] : footer_start]
        footer_prefix = raw[footer_start : footer_start + 25]
        calc_summary_crc = zlib.crc32(summary_bytes)
        calc_summary_crc = zlib.crc32(footer_prefix, calc_summary_crc) & 0xFFFFFFFF
        if calc_summary_crc != footer["summary_crc"]:
            raise ValueError("MCAP summary CRC mismatch")

    return {
        "header": header,
        "schemas": schemas,
        "channels": channels,
        "messages": messages,
        "statistics": statistics,
        "data_end": data_end,
        "footer": footer,
        "size": len(raw),
    }


def _check_finite_json(obj: Any) -> bool:
    if isinstance(obj, dict):
        return all(_check_finite_json(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_check_finite_json(v) for v in obj)
    if isinstance(obj, float):
        return math.isfinite(obj)
    return True


def inspect_mcap(path: str | Path) -> dict[str, Any]:
    """Round-trip parse an MCAP file and report per-topic counts / validation."""
    parsed = read_mcap(path)
    counts: dict[str, int] = {}
    errors: list[str] = []
    first_ts = None
    last_ts = None
    schemas_by_id = parsed["schemas"]
    for ch in parsed["channels"].values():
        sid = ch["schema_id"]
        if sid and sid not in schemas_by_id:
            errors.append(f"channel {ch['topic']} references missing schema {sid}")
    for sid, sch in schemas_by_id.items():
        if sch["encoding"] == "jsonschema":
            try:
                schema_obj = json.loads(sch["data"].decode("utf-8"))
                if schema_obj.get("type") != "object":
                    errors.append(f"schema {sid} is not a JSON object schema")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"schema {sid} invalid JSON: {exc}")
    for msg in parsed["messages"]:
        topic = msg["topic"]
        counts[topic] = counts.get(topic, 0) + 1
        ts = msg["log_time"]
        first_ts = ts if first_ts is None else min(first_ts, ts)
        last_ts = ts if last_ts is None else max(last_ts, ts)
        try:
            payload = json.loads(
                msg["data"].decode("utf-8"),
                parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"non-finite {x}")),
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{topic}: invalid JSON ({exc})")
            continue
        if not _check_finite_json(payload):
            errors.append(f"{topic}: non-finite number")
    duration_s = 0.0 if first_ts is None else (last_ts - first_ts) / 1e9
    report = {
        "path": str(path),
        "size": parsed["size"],
        "messages": len(parsed["messages"]),
        "counts": counts,
        "duration_s": duration_s,
        "schemas": sorted(s["name"] for s in parsed["schemas"].values()),
        "channels": sorted(c["topic"] for c in parsed["channels"].values()),
        "statistics": parsed["statistics"],
        "errors": errors,
        "parsed": parsed,
    }
    return report


# ---------------------------------------------------------------------------
# Diagnostic CSV parsing and hard-window selection
# ---------------------------------------------------------------------------
def parse_diag_csv(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            if not raw or raw.get("seq") in (None, ""):
                continue
            row: dict[str, Any] = {}
            for col in DIAG_COLUMNS:
                val = raw.get(col, "0")
                if col in DIAG_INT_COLUMNS:
                    row[col] = int(float(val))
                else:
                    fval = float(val)
                    row[col] = fval if math.isfinite(fval) else 0.0
            rows.append(row)
    rows.sort(key=lambda r: r["ts"])
    return rows


def compute_hard_windows(
    diag_rows: Sequence[dict[str, Any]],
    pad_s: float = 5.0,
    trl_gap_thresh: float = 0.5,
) -> list[tuple[float, float]]:
    """Union of ``[ts-pad, ts+pad]`` around mrm==1 or trl_gap_m < thresh rows."""
    intervals: list[tuple[float, float]] = []
    for row in diag_rows:
        if int(row["mrm"]) == 1 or float(row["trl_gap_m"]) < float(trl_gap_thresh):
            ts = float(row["ts"])
            intervals.append((ts - pad_s, ts + pad_s))
    if not intervals:
        return []
    intervals.sort()
    merged: list[tuple[float, float]] = []
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    merged.append((cur_start, cur_end))
    return merged


def in_windows(ts: float, windows: Sequence[tuple[float, float]]) -> bool:
    return any(start <= ts <= end for start, end in windows)


# ---------------------------------------------------------------------------
# GaeaRT record extraction
# ---------------------------------------------------------------------------
RAW_TOPICS = [
    "/hirain/localization/global_pose",
    "/hirain/planning/main_trajectory",
    "/hirain/planning/redundency_trajectory",
    "/hirain/planner/trajectories",
    "/hirain/flowdrive/planner/trajectories",
    "/hirain/perception/lidar_tracking_obstacles",
    "/hirain/planning/agent_prediction_debug",
    "/hirain/perception/corrected_route_line",
    "/hirain/perception/lidar_trailer_angle",
]
OTMPC_TOPIC = "/hirain/otmpc/planning/trajectory"


def _msg_ts(msg: Any, fallback_s: float) -> float:
    header = getattr(msg, "header", None)
    if header is not None:
        ts = float(getattr(header, "timestamp_sec", 0.0) or 0.0)
        if ts > 1e8:
            return ts
        mt = float(getattr(header, "measurement_time", 0.0) or 0.0)
        if mt > 1e8:
            return mt
    return float(fallback_s)


def read_otmpc_trajectories(path: str | Path) -> list[dict[str, Any]]:
    """Read ``ADCTrajectory`` messages from the OT-MPC record (header time)."""
    from cyber_record.record import Record

    out: list[dict[str, Any]] = []
    with Record(str(path)) as rec:
        for _topic, msg, rec_ns in rec.read_messages(topics=[OTMPC_TOPIC]):
            ts = _msg_ts(msg, rec_ns / 1e9)
            pts = extract_adc_points(msg)
            if not pts:
                continue
            out.append({"ts": ts, "points": pts, "msg": msg})
    out.sort(key=lambda r: r["ts"])
    return out


def read_raw_channels(
    path: str | Path,
    tmin: float | None = None,
    tmax: float | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Read only visualization-relevant raw channels from an ``ad.record``."""
    from cyber_record.record import Record

    out: dict[str, list[dict[str, Any]]] = {topic: [] for topic in RAW_TOPICS}
    kwargs: dict[str, Any] = {"topics": RAW_TOPICS}
    if tmin is not None:
        kwargs["start_time"] = int((tmin - 1.0) * 1e9)
    if tmax is not None:
        kwargs["end_time"] = int((tmax + 1.0) * 1e9)
    with Record(str(path)) as rec:
        for topic, msg, rec_ns in rec.read_messages(**kwargs):
            if topic not in out:
                continue
            ts = _msg_ts(msg, rec_ns / 1e9)
            out[topic].append({"ts": ts, "msg": msg})
    for topic in out:
        out[topic].sort(key=lambda r: r["ts"])
    return out


def extract_pose(msg: Any) -> dict[str, Any]:
    pos = msg.position_enu
    x = float(pos.x)
    y = float(pos.y)
    z = float(pos.z)
    yaw, quat = extract_yaw_and_quat(msg)
    vel = getattr(msg, "linear_velocity", None)
    speed = 0.0
    if vel is not None:
        speed = math.hypot(float(getattr(vel, "x", 0.0)), float(getattr(vel, "y", 0.0)))
    return {"x": x, "y": y, "z": z, "yaw": yaw, "quat": quat, "v": speed}


def extract_adc_points(msg: Any) -> list[dict[str, float]]:
    pts: list[dict[str, float]] = []
    for tp in getattr(msg, "trajectory_point", []) or []:
        pp = getattr(tp, "path_point", None)
        if pp is None:
            pp = tp
        pts.append(
            {
                "x": float(getattr(pp, "x", 0.0)),
                "y": float(getattr(pp, "y", 0.0)),
                "z": float(getattr(pp, "z", 0.0) or 0.0),
                "theta": float(getattr(pp, "theta", 0.0)),
                "kappa": float(getattr(pp, "kappa", 0.0) or 0.0),
                "s": float(getattr(pp, "s", 0.0) or 0.0),
                "v": float(getattr(tp, "v", 0.0) or 0.0),
                "a": float(getattr(tp, "a", 0.0) or 0.0),
                "t": float(getattr(tp, "relative_time", 0.0) or 0.0),
            }
        )
    return pts


def extract_planner_trajectory(msg: Any) -> tuple[list[dict[str, float]], int]:
    """Extract selected mode from a base_link ``PlannerModelResult``."""
    modes = getattr(msg, "trajectories", []) or []
    sel = int(getattr(msg, "selected_mode", 0) or 0)
    if sel < 0 or sel >= len(modes):
        sel = 0
    if not modes:
        return [], sel
    tr = modes[sel]
    raw_pts = getattr(tr, "points", None) or getattr(tr, "trajectory_point", []) or []
    pts: list[dict[str, float]] = []
    for tp in raw_pts:
        p = getattr(tp, "point", None)
        if p is None:
            p = tp
        pts.append(
            {
                "x": float(getattr(p, "x", 0.0)),
                "y": float(getattr(p, "y", 0.0)),
                "z": 0.0,
                "theta": float(getattr(p, "theta", 0.0)),
                "v": float(getattr(tp, "v", 0.0) or 0.0),
                "t": float(getattr(tp, "relative_time", 0.0) or 0.0),
            }
        )
    return pts, sel


def extract_obstacles(msg: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for o in getattr(msg, "perception_obstacles", []) or []:
        pos = getattr(o, "position", None)
        vel = getattr(o, "velocity", None)
        if pos is None:
            continue
        x = float(getattr(pos, "x", 0.0))
        y = float(getattr(pos, "y", 0.0))
        if math.hypot(x, y) > 85.0:
            continue
        out.append(
            {
                "id": int(getattr(o, "id", 0)),
                "x": x,
                "y": y,
                "z": float(getattr(pos, "z", 0.0) or 0.0),
                "vx": float(getattr(vel, "x", 0.0)) if vel is not None else 0.0,
                "vy": float(getattr(vel, "y", 0.0)) if vel is not None else 0.0,
                "theta": float(getattr(o, "theta", 0.0) or 0.0),
                "length": max(float(getattr(o, "length", 2.0) or 2.0), 0.3),
                "width": max(float(getattr(o, "width", 1.5) or 1.5), 0.3),
                "height": max(float(getattr(o, "height", 1.5) or 1.5), 0.3),
            }
        )
    return out


def extract_agent_predictions(msg: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ag in getattr(msg, "agents_prediction", []) or []:
        ft = [
            (float(p.x), float(p.y))
            for p in (getattr(ag, "future_tracklet", []) or [])
        ]
        out.append(
            {
                "track_id": int(getattr(ag, "track_id", 0)),
                "future_tracklet": ft,
            }
        )
    return out


def extract_route_centerlines(msg: Any) -> list[list[tuple[float, float, float]]]:
    lines: list[list[tuple[float, float, float]]] = []
    for cl in getattr(msg, "center_line", []) or []:
        pts: list[tuple[float, float, float]] = []
        for p in getattr(cl, "point", []) or []:
            pt = getattr(p, "point", None)
            if pt is None:
                pt = p
            pts.append(
                (
                    float(getattr(pt, "x", 0.0)),
                    float(getattr(pt, "y", 0.0)),
                    float(getattr(pt, "z", 0.0) or 0.0),
                )
            )
        if len(pts) >= 2:
            lines.append(pts)
    return lines


def extract_trailer_angle(msg: Any) -> tuple[float, int]:
    angle = float(getattr(msg, "TrailerAngle", 0.0) or 0.0)
    flag_raw = getattr(msg, "TrailerFlag", 0)
    try:
        flag = int(flag_raw)
    except Exception:  # noqa: BLE001
        flag = 0
    return angle, flag


# ---------------------------------------------------------------------------
# Trailer RK4 kinematics + LiDAR observer
# ---------------------------------------------------------------------------
def step_trailer_rk4(
    yaw1_start: float,
    yaw1_end: float,
    yaw2: float,
    v_avg: float,
    dt: float,
    trailer_wheelbase: float = TRAILER_WHEELBASE,
    hitch_offset: float = HITCH_OFFSET,
) -> float:
    if dt <= 1e-6:
        return wrap_angle(yaw2)
    dth1 = wrap_angle(yaw1_end - yaw1_start)
    w1 = dth1 / dt
    inv_l2 = 1.0 / trailer_wheelbase
    h_ratio = hitch_offset * inv_l2

    def deriv(tau: float, th2: float) -> float:
        h = (yaw1_start + tau * dth1) - th2
        return (v_avg * inv_l2) * math.sin(h) - h_ratio * w1 * math.cos(h)

    k1 = deriv(0.0, yaw2)
    k2 = deriv(0.5, yaw2 + 0.5 * dt * k1)
    k3 = deriv(0.5, yaw2 + 0.5 * dt * k2)
    k4 = deriv(1.0, yaw2 + dt * k3)
    return wrap_angle(yaw2 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))


def fuse_trailer_hitch_rk4(
    yaw1: Sequence[float],
    speed: Sequence[float],
    timestamps: Sequence[float],
    tr_ang_deg: Sequence[float],
    tr_flg: Sequence[int],
    lidar_sign: float = -1.0,
    max_valid_deg: float = 58.0,
    gate_deg: float = 15.0,
    alpha: float = 0.20,
) -> list[float]:
    """Innovation-gated RK4 + LiDAR complementary observer (hitch = yaw1 - yaw2)."""
    n = len(timestamps)
    hitch = [0.0] * n
    if n == 0:
        return hitch
    yaw2 = float(yaw1[0])
    if int(tr_flg[0]) != 0 and abs(float(tr_ang_deg[0])) < max_valid_deg:
        yaw2 = wrap_angle(yaw1[0] - lidar_sign * math.radians(float(tr_ang_deg[0])))
    hitch[0] = wrap_angle(yaw1[0] - yaw2)
    consist: list[float] = []
    for i in range(1, n):
        dt = max(float(timestamps[i] - timestamps[i - 1]), 1e-3)
        v_avg = 0.5 * float(speed[i - 1] + speed[i])
        yaw1_prev = float(yaw1[i - 1])
        yaw1_curr = float(yaw1[i])
        yaw2_pred = step_trailer_rk4(yaw1_prev, yaw1_curr, yaw2, v_avg, dt)
        h_pred = wrap_angle(yaw1_curr - yaw2_pred)
        raw_d = float(tr_ang_deg[i])
        if int(tr_flg[i]) != 0 and abs(raw_d) < max_valid_deg:
            z = lidar_sign * math.radians(raw_d)
            consist.append(z)
            if len(consist) > 5:
                consist.pop(0)
            innov = wrap_angle(z - h_pred)
            stable = (
                len(consist) == 5
                and (max(consist) - min(consist)) <= math.radians(6.0)
            )
            if abs(innov) <= math.radians(gate_deg) or stable:
                h_fused = wrap_angle(h_pred + alpha * innov)
                yaw2 = wrap_angle(yaw1_curr - h_fused)
            else:
                yaw2 = yaw2_pred
        else:
            consist.clear()
            yaw2 = yaw2_pred
        hitch[i] = wrap_angle(yaw1_curr - yaw2)
    return hitch


def _nearest_lookup(
    timestamps: Sequence[float], ts: float, max_dt: float | None = None
) -> int | None:
    if not timestamps:
        return None
    idx = bisect.bisect_left(timestamps, ts)
    best: int | None = None
    best_d = float("inf")
    for cand in (idx - 1, idx):
        if 0 <= cand < len(timestamps):
            d = abs(timestamps[cand] - ts)
            if d < best_d:
                best_d = d
                best = cand
    if best is None:
        return None
    if max_dt is not None and best_d > max_dt:
        return None
    return best


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def tractor_disc_x() -> list[float]:
    r = TRACTOR_DISC_RADIUS
    rear = -TRACTOR_REAR_OVERHANG + r
    front = (TRACTOR_LENGTH - TRACTOR_REAR_OVERHANG) - r
    return [rear, 0.5 * (rear + front), front]


def trailer_disc_s() -> list[float]:
    r = TRAILER_DISC_RADIUS
    tail = TRAILER_WHEELBASE + TRAILER_REAR_OVERHANG
    front = tail - TRAILER_LENGTH
    s_front = front + r
    s_tail = tail - r
    return [s_front + (s_tail - s_front) * (i / 4.0) for i in range(5)]


def trailer_center_base_link(hitch_rad: float) -> tuple[float, float, float]:
    yaw2 = -hitch_rad
    cx = HITCH_X - TRAILER_CENTER_OFFSET * math.cos(yaw2)
    cy = 0.0 - TRAILER_CENTER_OFFSET * math.sin(yaw2)
    return cx, cy, yaw2


def ego_disc_positions_base_link(hitch_rad: float) -> list[dict[str, Any]]:
    yaw2 = -hitch_rad
    discs: list[dict[str, Any]] = []
    for i, x in enumerate(tractor_disc_x()):
        discs.append(
            {
                "id": f"tractor_disc_{i}",
                "x": x,
                "y": 0.0,
                "z": 1.0,
                "r": TRACTOR_DISC_RADIUS,
            }
        )
    c2, s2 = math.cos(yaw2), math.sin(yaw2)
    for i, s in enumerate(trailer_disc_s()):
        discs.append(
            {
                "id": f"trailer_disc_{i}",
                "x": HITCH_X - s * c2,
                "y": -s * s2,
                "z": 1.0,
                "r": TRAILER_DISC_RADIUS,
            }
        )
    return discs


def anchor_prediction_to_base_link(
    obs_x: float,
    obs_y: float,
    yaw_enu: float,
    future_tracklet: Sequence[tuple[float, float]],
    horizon: int = PRED_HORIZON,
) -> list[tuple[float, float]]:
    """``obs_t0 + R_enu2ego * (ft[src_i] - ft[0])`` matching otmpc_component.cpp."""
    if not future_tracklet:
        return []
    f0_x, f0_y = future_tracklet[0]
    c = math.cos(yaw_enu)
    s = math.sin(yaw_enu)
    n_ft = len(future_tracklet)
    out: list[tuple[float, float]] = []
    for t in range(horizon):
        src_i = min(t + 1, n_ft - 1)
        dx_e = future_tracklet[src_i][0] - f0_x
        dy_e = future_tracklet[src_i][1] - f0_y
        lx = obs_x + (c * dx_e + s * dy_e)
        ly = obs_y + (-s * dx_e + c * dy_e)
        out.append((lx, ly))
    return out


def cv_prediction_base_link(
    obs_x: float,
    obs_y: float,
    vx: float,
    vy: float,
    horizon: int = PRED_HORIZON,
    dt: float = PRED_DT,
) -> list[tuple[float, float]]:
    return [(obs_x + (t + 1) * dt * vx, obs_y + (t + 1) * dt * vy) for t in range(horizon)]


def ghost_trailer_poses(
    samples: Sequence[dict[str, float]],
    hitch0_rad: float,
    targets: Sequence[float] = GHOST_TARGET_TIMES,
) -> list[dict[str, float]]:
    """Propagate yaw2 with RK4 along trajectory samples; return trailer poses in map."""
    if not samples:
        return []
    ordered = sorted(samples, key=lambda s: s["t"])
    if ordered[0]["t"] > 1e-6:
        ordered = [{"t": 0.0, **ordered[0]}] + ordered
    yaw2 = wrap_angle(ordered[0]["theta"] - hitch0_rad)
    states: list[dict[str, float]] = [
        {
            "t": ordered[0]["t"],
            "x": ordered[0]["x"],
            "y": ordered[0]["y"],
            "theta": ordered[0]["theta"],
            "yaw2": yaw2,
            "v": ordered[0].get("v", 0.0),
        }
    ]
    for s in ordered[1:]:
        prev = states[-1]
        dt = float(s["t"]) - prev["t"]
        if dt > 1e-6:
            v_avg = 0.5 * (prev["v"] + float(s.get("v", 0.0)))
            yaw2 = step_trailer_rk4(
                prev["theta"], float(s["theta"]), yaw2, v_avg, dt
            )
        states.append(
            {
                "t": float(s["t"]),
                "x": float(s["x"]),
                "y": float(s["y"]),
                "theta": float(s["theta"]),
                "yaw2": yaw2,
                "v": float(s.get("v", 0.0)),
            }
        )
    out: list[dict[str, float]] = []
    max_t = states[-1]["t"]
    for tau in targets:
        if tau > max_t + 1e-6:
            continue
        lo = states[0]
        hi = states[-1]
        for i in range(len(states) - 1):
            if states[i]["t"] <= tau <= states[i + 1]["t"]:
                lo, hi = states[i], states[i + 1]
                break
        span = hi["t"] - lo["t"]
        alpha = 0.0 if span <= 1e-9 else (tau - lo["t"]) / span
        x = lo["x"] + alpha * (hi["x"] - lo["x"])
        y = lo["y"] + alpha * (hi["y"] - lo["y"])
        th = lo["theta"] + alpha * wrap_angle(hi["theta"] - lo["theta"])
        y2 = lo["yaw2"] + alpha * wrap_angle(hi["yaw2"] - lo["yaw2"])
        hx = x + HITCH_X * math.cos(th)
        hy = y + HITCH_X * math.sin(th)
        cx = hx - TRAILER_CENTER_OFFSET * math.cos(y2)
        cy = hy - TRAILER_CENTER_OFFSET * math.sin(y2)
        out.append({"t": float(tau), "x": cx, "y": cy, "yaw": wrap_angle(y2)})
    return out


def trailer_rect_corners(
    cx: float,
    cy: float,
    yaw: float,
    z: float = 0.2,
    length: float = TRAILER_LENGTH,
    width: float = TRAILER_WIDTH,
) -> list[tuple[float, float, float]]:
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = 0.5 * length, 0.5 * width
    local = [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)]
    return [
        (cx + lx * c - ly * s, cy + lx * s + ly * c, z) for lx, ly in local
    ]


# ---------------------------------------------------------------------------
# Event collector / scene builders
# ---------------------------------------------------------------------------
class EventCollector:
    def __init__(self) -> None:
        self.events: list[tuple[int, int, str, int, bytes]] = []
        self._seq: dict[str, int] = {}

    def add(self, topic: str, ts_s: float, payload: dict[str, Any]) -> None:
        ts_ns = int(round(ts_s * 1e9))
        seq = self._seq.get(topic, 0)
        self._seq[topic] = seq + 1
        data = json.dumps(
            sanitize(payload), separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        self.events.append((ts_ns, len(self.events), topic, seq, data))

    def write(self, path: str | Path) -> None:
        writer = MCAPWriter(path)
        schema_ids = {
            name: writer.add_schema(name, "jsonschema", json.dumps(schema).encode("utf-8"))
            for name, schema in SCHEMA_DEFS.items()
        }
        topic_schema = {
            "/tf": "foxglove.FrameTransform",
            "/diag/otmpc": "etd.OTMPCDiag",
        }
        for topic in TOPICS:
            schema_name = topic_schema.get(topic, "foxglove.SceneUpdate")
            writer.add_channel(topic, "json", schema_ids[schema_name])
        for ts_ns, _, topic, seq, data in sorted(self.events, key=lambda e: (e[0], e[1])):
            writer.add_message(topic, ts_ns, data, publish_time_ns=ts_ns, sequence=seq)
        writer.close()


def tf_payload(ts_s: float, pose: dict[str, Any]) -> dict[str, Any]:
    return {
        "timestamp": time_msg(ts_s),
        "parent_frame_id": "map",
        "child_frame_id": "base_link",
        "translation": {
            "x": float(pose["x"]),
            "y": float(pose["y"]),
            "z": float(pose["z"]),
        },
        "rotation": pose.get("quat", quat_from_yaw(pose["yaw"])),
    }


def _cube_prim(pose: dict[str, Any], size: tuple[float, float, float], color: dict[str, float]) -> dict[str, Any]:
    return {
        "pose": pose,
        "size": {"x": float(size[0]), "y": float(size[1]), "z": float(size[2])},
        "color": color,
    }


def _sphere_prim(
    pose: dict[str, Any], size: tuple[float, float, float], color: dict[str, float]
) -> dict[str, Any]:
    return {
        "pose": pose,
        "size": {"x": float(size[0]), "y": float(size[1]), "z": float(size[2])},
        "color": color,
    }


def _arrow_prim(
    pose: dict[str, Any],
    shaft_length: float,
    color: dict[str, float],
    shaft_diameter: float = 0.12,
    head_length: float = 0.6,
    head_diameter: float = 0.35,
) -> dict[str, Any]:
    return {
        "pose": pose,
        "shaft_length": float(shaft_length),
        "shaft_diameter": float(shaft_diameter),
        "head_length": float(head_length),
        "head_diameter": float(head_diameter),
        "color": color,
    }


def add_ego_messages(
    collector: EventCollector, ts_s: float, pose: dict[str, Any], hitch_rad: float
) -> None:
    cx_trl, cy_trl, yaw2 = trailer_center_base_link(hitch_rad)
    tractor_color = _color(0.20, 0.55, 0.95, 0.55)
    trailer_color = _color(0.00, 0.75, 0.80, 0.45)
    hitch_color = _color(1.0, 0.85, 0.10, 0.95)
    entities = [
        _scene_entity(
            "ego_tractor",
            "base_link",
            ts_s,
            cubes=[
                _cube_prim(
                    _pose(TRACTOR_CENTER_X, 0.0, TRACTOR_CENTER_Z, 0.0),
                    (TRACTOR_LENGTH, TRACTOR_WIDTH, TRACTOR_HEIGHT),
                    tractor_color,
                )
            ],
            spheres=[
                _sphere_prim(
                    _pose(HITCH_X, 0.0, 1.0, 0.0), (0.35, 0.35, 0.35), hitch_color
                )
            ],
        ),
        _scene_entity(
            "ego_trailer",
            "base_link",
            ts_s,
            cubes=[
                _cube_prim(
                    _pose(cx_trl, cy_trl, TRAILER_CENTER_Z, yaw2),
                    (TRAILER_LENGTH, TRAILER_WIDTH, TRAILER_HEIGHT),
                    trailer_color,
                )
            ],
        ),
    ]
    collector.add("/viz/ego_truck", ts_s, scene_update(ts_s, "base_link", entities))

    disc_color = _color(1.0, 0.45, 0.0, 0.22)
    spheres = []
    for disc in ego_disc_positions_base_link(hitch_rad):
        spheres.append(
            _sphere_prim(
                _pose(disc["x"], disc["y"], disc["z"], 0.0),
                (2.0 * disc["r"], 2.0 * disc["r"], 0.18),
                disc_color,
            )
        )
    disc_entity = _scene_entity("ego_discs", "base_link", ts_s, spheres=spheres)
    collector.add(
        "/viz/ego_discs", ts_s, scene_update(ts_s, "base_link", [disc_entity])
    )


def _traj_entity(
    entity_id: str,
    frame_id: str,
    ts_s: float,
    points: Sequence[dict[str, float] | tuple[float, float, float]],
    color: dict[str, float],
    thickness: float,
    z_offset: float = 0.15,
    dashed: bool = False,
) -> dict[str, Any]:
    pts: list[tuple[float, float, float]] = []
    for p in points:
        if isinstance(p, dict):
            pts.append((float(p["x"]), float(p["y"]), float(p.get("z", 0.0)) + z_offset))
        else:
            pts.append((float(p[0]), float(p[1]), float(p[2]) + z_offset))
    if len(pts) < 2:
        pts = []
    return _scene_entity(
        entity_id,
        frame_id,
        ts_s,
        lines=[_line_prim(pts, color, thickness=thickness, dashed=dashed)] if pts else [],
    )


def add_trajectory_message(
    collector: EventCollector,
    topic: str,
    ts_s: float,
    frame_id: str,
    entity_id: str,
    points: Sequence[dict[str, float]],
    color: dict[str, float],
    thickness: float,
    dashed: bool = False,
) -> None:
    if not points:
        if topic in DYNAMIC_DELETE_TOPICS:
            collector.add(
                topic,
                ts_s,
                scene_update(ts_s, frame_id, [], _delete_all(ts_s)),
            )
        return
    ent = _traj_entity(
        entity_id, frame_id, ts_s, points, color, thickness, dashed=dashed
    )
    deletions = _delete_all(ts_s) if topic in DYNAMIC_DELETE_TOPICS else None
    collector.add(topic, ts_s, scene_update(ts_s, frame_id, [ent], deletions))


def add_ghost_trailer_message(
    collector: EventCollector,
    ts_s: float,
    poses: Sequence[dict[str, float]],
    color: dict[str, float],
    prefix: str,
) -> None:
    if not poses:
        return
    entities = []
    for pose in poses:
        corners = trailer_rect_corners(pose["x"], pose["y"], pose["yaw"], z=0.25)
        ent = _scene_entity(
            f"{prefix}_t{int(round(pose['t']))}",
            "map",
            ts_s,
            lines=[
                _line_prim(corners, color, thickness=0.14, line_type=1),
            ],
            lifetime={"sec": 0, "nsec": 250_000_000},
        )
        entities.append(ent)
    collector.add(
        "/viz/ghost_trailer", ts_s, scene_update(ts_s, "map", entities)
    )


def add_obstacles_message(
    collector: EventCollector, ts_s: float, obstacles: Sequence[dict[str, Any]]
) -> None:
    if not obstacles:
        collector.add(
            "/viz/obstacles",
            ts_s,
            scene_update(ts_s, "base_link", [], _delete_all(ts_s)),
        )
        return
    box_color = _color(1.0, 0.35, 0.15, 0.45)
    arrow_color = _color(1.0, 0.9, 0.0, 0.9)
    entities = []
    for obs in obstacles:
        z_center = obs["z"] if obs["z"] > 0.1 else 0.5 * obs["height"]
        cube = _cube_prim(
            _pose(obs["x"], obs["y"], z_center, obs["theta"]),
            (obs["length"], obs["width"], obs["height"]),
            box_color,
        )
        speed = math.hypot(obs["vx"], obs["vy"])
        arrows = []
        if speed > 0.05:
            arrow_yaw = math.atan2(obs["vy"], obs["vx"])
            arrows.append(
                _arrow_prim(
                    _pose(obs["x"], obs["y"], z_center + 0.5 * obs["height"], arrow_yaw),
                    max(speed, 0.2),
                    arrow_color,
                )
            )
        entities.append(
            _scene_entity(
                f"obs_{obs['id']}",
                "base_link",
                ts_s,
                cubes=[cube],
                arrows=arrows,
            )
        )
    collector.add(
        "/viz/obstacles",
        ts_s,
        scene_update(ts_s, "base_link", entities, _delete_all(ts_s)),
    )


def add_obs_predictions_message(
    collector: EventCollector,
    ts_s: float,
    obstacles: Sequence[dict[str, Any]],
    agent_preds: Sequence[dict[str, Any]] | None,
    yaw_enu: float,
) -> None:
    cv_color = _color(1.0, 0.15, 0.15, 0.95)
    neural_color = _color(0.15, 0.45, 1.0, 0.95)
    cv_entities = []
    neural_entities = []
    pred_by_id = {p["track_id"]: p["future_tracklet"] for p in (agent_preds or [])}
    for obs in obstacles:
        cv_pts = cv_prediction_base_link(obs["x"], obs["y"], obs["vx"], obs["vy"])
        cv_xyz = [(x, y, 0.45) for x, y in cv_pts]
        cv_entities.append(
            _scene_entity(
                f"cv_{obs['id']}",
                "base_link",
                ts_s,
                lines=[_line_prim(cv_xyz, cv_color, thickness=0.08, dashed=True)],
            )
        )
        ft = pred_by_id.get(obs["id"])
        if ft:
            pred_pts = anchor_prediction_to_base_link(
                obs["x"], obs["y"], yaw_enu, ft, horizon=PRED_HORIZON
            )
            if pred_pts:
                xyz = [(x, y, 0.55) for x, y in pred_pts]
                neural_entities.append(
                    _scene_entity(
                        f"neural_{obs['id']}",
                        "base_link",
                        ts_s,
                        lines=[_line_prim(xyz, neural_color, thickness=0.12)],
                    )
                )
    collector.add(
        "/viz/obs_pred_cv",
        ts_s,
        scene_update(ts_s, "base_link", cv_entities, _delete_all(ts_s)),
    )
    collector.add(
        "/viz/obs_pred_neural",
        ts_s,
        scene_update(ts_s, "base_link", neural_entities, _delete_all(ts_s)),
    )


def add_road_corridor_message(
    collector: EventCollector,
    ts_s: float,
    centerlines: Sequence[Sequence[tuple[float, float, float]]],
) -> None:
    if not centerlines:
        collector.add(
            "/viz/road_corridor",
            ts_s,
            scene_update(ts_s, "base_link", [], _delete_all(ts_s)),
        )
        return
    center_color = _color(1.0, 1.0, 1.0, 0.95)
    band_color = _color(1.0, 1.0, 1.0, 0.14)
    edge_color = _color(1.0, 1.0, 1.0, 0.45)
    entities = []
    for lane_i, pts in enumerate(centerlines):
        if len(pts) < 2:
            continue
        center_xyz = [(x, y, z + 0.05) for x, y, z in pts]
        left: list[tuple[float, float, float]] = []
        right: list[tuple[float, float, float]] = []
        triangle_points: list[dict[str, float]] = []
        normals: list[tuple[float, float]] = []
        for i in range(len(pts)):
            if i == 0:
                dx = pts[1][0] - pts[0][0]
                dy = pts[1][1] - pts[0][1]
            elif i == len(pts) - 1:
                dx = pts[-1][0] - pts[-2][0]
                dy = pts[-1][1] - pts[-2][1]
            else:
                dx = pts[i + 1][0] - pts[i - 1][0]
                dy = pts[i + 1][1] - pts[i - 1][1]
            norm = math.hypot(dx, dy)
            if norm < 1e-9:
                nx, ny = 0.0, 1.0
            else:
                nx, ny = -dy / norm, dx / norm
            normals.append((nx, ny))
            left.append(
                (
                    pts[i][0] + LANE_HALF_WIDTH * nx,
                    pts[i][1] + LANE_HALF_WIDTH * ny,
                    pts[i][2] + 0.05,
                )
            )
            right.append(
                (
                    pts[i][0] - LANE_HALF_WIDTH * nx,
                    pts[i][1] - LANE_HALF_WIDTH * ny,
                    pts[i][2] + 0.05,
                )
            )
        for i in range(len(pts) - 1):
            l0, l1 = left[i], left[i + 1]
            r0, r1 = right[i], right[i + 1]
            for tri in ((l0, l1, r1), (l0, r1, r0)):
                for vx, vy, vz in tri:
                    triangle_points.append({"x": vx, "y": vy, "z": vz})
        triangles = [
            {
                "pose": _identity_pose(),
                "points": triangle_points,
                "color": band_color,
            }
        ]
        lines = [
            _line_prim(center_xyz, center_color, thickness=0.14),
            _line_prim(left, edge_color, thickness=0.06),
            _line_prim(right, edge_color, thickness=0.06),
        ]
        entities.append(
            _scene_entity(
                f"corridor_lane_{lane_i}",
                "base_link",
                ts_s,
                lines=lines,
                triangles=triangles,
            )
        )
    collector.add(
        "/viz/road_corridor",
        ts_s,
        scene_update(ts_s, "base_link", entities, _delete_all(ts_s)),
    )


# ---------------------------------------------------------------------------
# Conversion pipelines
# ---------------------------------------------------------------------------
def _write_diag_messages(
    collector: EventCollector,
    diag_rows: Sequence[dict[str, Any]],
    windows: Sequence[tuple[float, float]] | None,
) -> None:
    for row in diag_rows:
        ts = float(row["ts"])
        if windows is not None and not in_windows(ts, windows):
            continue
        payload = {col: row[col] for col in DIAG_COLUMNS}
        collector.add("/diag/otmpc", ts, payload)


def _diag_hitch_lookup(
    diag_ts: Sequence[float], diag_hitch_rad: Sequence[float], ts: float
) -> float | None:
    idx = _nearest_lookup(diag_ts, ts, max_dt=1.0)
    if idx is None:
        return None
    return float(diag_hitch_rad[idx])


def _trajectory_samples_from_adc(
    pts: Sequence[dict[str, float]],
    pose0: dict[str, Any] | None = None,
) -> list[dict[str, float]]:
    samples: list[dict[str, float]] = []
    if pose0 is not None:
        samples.append(
            {
                "t": 0.0,
                "x": float(pose0["x"]),
                "y": float(pose0["y"]),
                "theta": float(pose0["yaw"]),
                "v": float(pose0.get("v", 0.0)),
            }
        )
        for p in pts:
            t = float(p["t"])
            if t <= 1e-6:
                continue
            samples.append(
                {
                    "t": t,
                    "x": float(p["x"]),
                    "y": float(p["y"]),
                    "theta": float(p["theta"]),
                    "v": float(p.get("v", 0.0)),
                }
            )
    else:
        for i, p in enumerate(pts):
            t = float(p["t"])
            if i == 0 and t > 1e-6:
                t = 0.0
            samples.append(
                {
                    "t": t,
                    "x": float(p["x"]),
                    "y": float(p["y"]),
                    "theta": float(p["theta"]),
                    "v": float(p.get("v", 0.0)),
                }
            )
    samples.sort(key=lambda s: s["t"])
    # Ensure strictly increasing times for RK4 integration.
    cleaned: list[dict[str, float]] = []
    for s in samples:
        if cleaned and s["t"] <= cleaned[-1]["t"] + 1e-6:
            continue
        cleaned.append(s)
    return cleaned


def convert_single(
    otmpc_record: str | Path,
    diag_csv: str | Path,
    out_path: str | Path,
    only_hard_windows: bool = False,
    window_pad_s: float = 5.0,
    trl_gap_thresh: float = 0.5,
) -> dict[str, Any]:
    """Single-package mode: only otmpc record + diag CSV (no raw record)."""
    diag_rows = parse_diag_csv(diag_csv)
    diag_ts = [float(r["ts"]) for r in diag_rows]
    diag_hitch = [math.radians(float(r["hitch_deg"])) for r in diag_rows]
    windows = (
        compute_hard_windows(diag_rows, window_pad_s, trl_gap_thresh)
        if only_hard_windows
        else None
    )
    otmpc_msgs = read_otmpc_trajectories(otmpc_record)
    collector = EventCollector()

    otmpc_color = _color(0.0, 0.90, 0.30, 1.0)
    ghost_color = _color(0.0, 0.90, 0.30, 0.35)
    for rec in otmpc_msgs:
        ts = float(rec["ts"])
        if windows is not None and not in_windows(ts, windows):
            continue
        pts = rec["points"]
        p0 = pts[0]
        pose = {
            "x": float(p0["x"]),
            "y": float(p0["y"]),
            "z": float(p0["z"]),
            "yaw": float(p0["theta"]),
            "quat": quat_from_yaw(float(p0["theta"])),
            "v": float(p0.get("v", 0.0)),
        }
        collector.add("/tf", ts, tf_payload(ts, pose))
        hitch = _diag_hitch_lookup(diag_ts, diag_hitch, ts)
        if hitch is None:
            hitch = 0.0
        add_ego_messages(collector, ts, pose, hitch)
        add_trajectory_message(
            collector,
            "/viz/traj_otmpc",
            ts,
            "map",
            "otmpc_traj",
            pts,
            otmpc_color,
            thickness=0.25,
        )
        samples = _trajectory_samples_from_adc(pts, pose0=None)
        ghost_poses = ghost_trailer_poses(samples, hitch)
        add_ghost_trailer_message(
            collector, ts, ghost_poses, ghost_color, "ghost_otmpc"
        )

    _write_diag_messages(collector, diag_rows, windows)
    collector.write(out_path)
    return inspect_mcap(out_path)


def convert_merged(
    raw_record: str | Path,
    otmpc_record: str | Path,
    diag_csv: str | Path,
    out_path: str | Path,
    full_raw: bool = False,
    only_hard_windows: bool = False,
    window_pad_s: float = 5.0,
    trl_gap_thresh: float = 0.5,
) -> dict[str, Any]:
    """Merged mode: crop raw record to OT-MPC window (default) and combine layers."""
    diag_rows = parse_diag_csv(diag_csv)
    diag_ts = [float(r["ts"]) for r in diag_rows]
    diag_hitch = [math.radians(float(r["hitch_deg"])) for r in diag_rows]
    windows = (
        compute_hard_windows(diag_rows, window_pad_s, trl_gap_thresh)
        if only_hard_windows
        else None
    )
    otmpc_msgs = read_otmpc_trajectories(otmpc_record)
    if not otmpc_msgs:
        raise RuntimeError(f"no {OTMPC_TOPIC} messages in {otmpc_record}")
    otmpc_tmin = min(float(r["ts"]) for r in otmpc_msgs)
    otmpc_tmax = max(float(r["ts"]) for r in otmpc_msgs)

    if only_hard_windows or full_raw:
        raw_tmin, raw_tmax = None, None
    else:
        raw_tmin, raw_tmax = otmpc_tmin, otmpc_tmax
    raw = read_raw_channels(raw_record, raw_tmin, raw_tmax)

    def keep_raw(ts: float) -> bool:
        if only_hard_windows:
            return windows is not None and in_windows(ts, windows)
        if full_raw:
            return True
        return otmpc_tmin <= ts <= otmpc_tmax

    # --- Poses and trailer hitch observer (raw LiDAR + RK4 fallback) ---
    pose_msgs = [r for r in raw["/hirain/localization/global_pose"] if keep_raw(r["ts"])]
    poses = []
    for rec in pose_msgs:
        pose = extract_pose(rec["msg"])
        pose["ts"] = float(rec["ts"])
        poses.append(pose)
    poses.sort(key=lambda p: p["ts"])
    pose_ts = [p["ts"] for p in poses]

    # RK4 + LiDAR hitch observer across the full raw pose stream (crop after).
    all_pose_msgs = raw["/hirain/localization/global_pose"]
    all_poses = []
    for rec in all_pose_msgs:
        pose = extract_pose(rec["msg"])
        pose["ts"] = float(rec["ts"])
        all_poses.append(pose)
    all_poses.sort(key=lambda p: p["ts"])
    trailer_ts = [r["ts"] for r in raw["/hirain/perception/lidar_trailer_angle"]]
    trailer_vals = [extract_trailer_angle(r["msg"]) for r in raw["/hirain/perception/lidar_trailer_angle"]]
    lidar_hitch_map: dict[float, float] = {}
    if all_poses:
        yaw1_arr = [p["yaw"] for p in all_poses]
        speed_arr = [p["v"] for p in all_poses]
        ts_arr = [p["ts"] for p in all_poses]
        ang_arr = []
        flg_arr = []
        for ts_p in ts_arr:
            idx = _nearest_lookup(trailer_ts, ts_p, max_dt=0.5)
            if idx is None:
                ang_arr.append(0.0)
                flg_arr.append(0)
            else:
                ang, flg = trailer_vals[idx]
                ang_arr.append(ang)
                flg_arr.append(flg)
        fused = fuse_trailer_hitch_rk4(
            yaw1_arr, speed_arr, ts_arr, ang_arr, flg_arr
        )
        lidar_hitch_map = {ts_arr[i]: fused[i] for i in range(len(ts_arr))}

    def hitch_for_ts(ts: float) -> float:
        h = _diag_hitch_lookup(diag_ts, diag_hitch, ts)
        if h is not None:
            return h
        idx = _nearest_lookup(pose_ts, ts, max_dt=0.5)
        if idx is not None:
            return lidar_hitch_map.get(pose_ts[idx], 0.0)
        return 0.0

    def pose_at(ts: float) -> dict[str, Any] | None:
        idx = _nearest_lookup(pose_ts, ts, max_dt=0.5)
        if idx is None:
            return None
        return poses[idx]

    collector = EventCollector()

    # --- TF + ego truck + ego discs at every global pose ---
    for pose in poses:
        ts = pose["ts"]
        collector.add("/tf", ts, tf_payload(ts, pose))
        add_ego_messages(collector, ts, pose, hitch_for_ts(ts))

    # --- OT-MPC trajectory + ghost trailer (green) ---
    otmpc_color = _color(0.0, 0.90, 0.30, 1.0)
    ghost_otmpc_color = _color(0.0, 0.90, 0.30, 0.35)
    for rec in otmpc_msgs:
        ts = float(rec["ts"])
        if only_hard_windows and (windows is None or not in_windows(ts, windows)):
            continue
        pts = rec["points"]
        add_trajectory_message(
            collector,
            "/viz/traj_otmpc",
            ts,
            "map",
            "otmpc_traj",
            pts,
            otmpc_color,
            thickness=0.25,
        )
        p_at = pose_at(ts)
        samples = _trajectory_samples_from_adc(
            pts, pose0=p_at if pts[0]["t"] > 0.05 else None
        )
        ghost_poses = ghost_trailer_poses(samples, hitch_for_ts(ts))
        add_ghost_trailer_message(
            collector, ts, ghost_poses, ghost_otmpc_color, "ghost_otmpc"
        )

    # --- iLQR main / redundancy trajectories + orange ghost trailers ---
    ilqr_color = _color(1.0, 0.55, 0.0, 1.0)
    ghost_ilqr_color = _color(1.0, 0.55, 0.0, 0.35)
    for topic, out_topic, entity_id, prefix in (
        (
            "/hirain/planning/main_trajectory",
            "/viz/traj_ilqr_main",
            "ilqr_main",
            "ghost_ilqr_main",
        ),
        (
            "/hirain/planning/redundency_trajectory",
            "/viz/traj_ilqr_redundency",
            "ilqr_redundency",
            "ghost_ilqr_redundency",
        ),
    ):
        for rec in raw[topic]:
            ts = float(rec["ts"])
            if not keep_raw(ts):
                continue
            pts = extract_adc_points(rec["msg"])
            if not pts:
                continue
            add_trajectory_message(
                collector, out_topic, ts, "map", entity_id, pts, ilqr_color, thickness=0.18
            )
            p_at = pose_at(ts)
            samples = _trajectory_samples_from_adc(pts, pose0=p_at)
            ghost_poses = ghost_trailer_poses(samples, hitch_for_ts(ts))
            add_ghost_trailer_message(
                collector, ts, ghost_poses, ghost_ilqr_color, prefix
            )

    # --- Upstream one-stage Diffusion and two-stage GuardModel (base_link) ---
    diffusion_color = _color(0.62, 0.62, 0.62, 1.0)
    guard_color = _color(0.35, 0.75, 1.0, 1.0)
    for rec in raw["/hirain/planner/trajectories"]:
        ts = float(rec["ts"])
        if not keep_raw(ts):
            continue
        pts, sel = extract_planner_trajectory(rec["msg"])
        add_trajectory_message(
            collector,
            "/viz/traj_diffusion",
            ts,
            "base_link",
            f"diffusion_mode_{sel}",
            pts,
            diffusion_color,
            thickness=0.12,
            dashed=True,
        )
    for rec in raw["/hirain/flowdrive/planner/trajectories"]:
        ts = float(rec["ts"])
        if not keep_raw(ts):
            continue
        pts, sel = extract_planner_trajectory(rec["msg"])
        add_trajectory_message(
            collector,
            "/viz/traj_guard",
            ts,
            "base_link",
            f"guard_mode_{sel}",
            pts,
            guard_color,
            thickness=0.12,
            dashed=True,
        )

    # --- Obstacles + CV / neural predictions ---
    agent_msgs = raw["/hirain/planning/agent_prediction_debug"]
    agent_ts = [float(r["ts"]) for r in agent_msgs]
    for rec in raw["/hirain/perception/lidar_tracking_obstacles"]:
        ts = float(rec["ts"])
        if not keep_raw(ts):
            continue
        obstacles = extract_obstacles(rec["msg"])
        add_obstacles_message(collector, ts, obstacles)
        p_at = pose_at(ts)
        yaw_enu = float(p_at["yaw"]) if p_at is not None else 0.0
        preds = None
        a_idx = _nearest_lookup(agent_ts, ts, max_dt=0.5)
        if a_idx is not None:
            preds = extract_agent_predictions(agent_msgs[a_idx]["msg"])
        add_obs_predictions_message(collector, ts, obstacles, preds, yaw_enu)

    # --- Road corridor (base_link) ---
    for rec in raw["/hirain/perception/corrected_route_line"]:
        ts = float(rec["ts"])
        if not keep_raw(ts):
            continue
        centerlines = extract_route_centerlines(rec["msg"])
        add_road_corridor_message(collector, ts, centerlines)

    # --- Diagnostic CSV topic ---
    _write_diag_messages(collector, diag_rows, windows if only_hard_windows else None)

    collector.write(out_path)
    return inspect_mcap(out_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print_inspect(report: dict[str, Any]) -> None:
    print(f"Wrote {report['path']} ({report['size']} bytes, {report['messages']} messages, "
          f"duration={report['duration_s']:.3f}s)")
    print(f"MCAP schemas: {', '.join(report['schemas'])}")
    print("Topic message counts:")
    for topic in TOPICS:
        print(f"  {topic}: {report['counts'].get(topic, 0)}")
    extra = sorted(set(report["counts"]) - set(TOPICS))
    for topic in extra:
        print(f"  {topic}: {report['counts'][topic]}")
    if report["errors"]:
        print(f"Validation: FAILED ({len(report['errors'])} errors)")
        for err in report["errors"][:20]:
            print(f"  - {err}")
    else:
        print(f"Validation: OK ({report['messages']} messages parsed, no NaN, CRCs valid)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert GaeaRT ad.record + OT-MPC diag CSV to offline Foxglove MCAP."
    )
    parser.add_argument("--raw-record", default=None, help="Raw full ad.record (merged mode)")
    parser.add_argument("--otmpc-record", required=True, help="OT-MPC output ad.record")
    parser.add_argument("--diag-csv", required=True, help="OT-MPC diagnostic CSV")
    parser.add_argument("--out", required=True, help="Output .mcap path")
    parser.add_argument(
        "--full-raw",
        action="store_true",
        help="Merged mode: keep the full raw record instead of cropping to OT-MPC window",
    )
    parser.add_argument(
        "--only-hard-windows",
        action="store_true",
        help="Export only +/-window-pad-s windows around mrm==1 or trl_gap_m < thresh",
    )
    parser.add_argument("--window-pad-s", type=float, default=5.0)
    parser.add_argument("--trl-gap-thresh", type=float, default=0.5)
    parser.add_argument("--inspect", action="store_true", help="Round-trip inspect output MCAP")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.raw_record:
        report = convert_merged(
            args.raw_record,
            args.otmpc_record,
            args.diag_csv,
            args.out,
            full_raw=args.full_raw,
            only_hard_windows=args.only_hard_windows,
            window_pad_s=args.window_pad_s,
            trl_gap_thresh=args.trl_gap_thresh,
        )
    else:
        report = convert_single(
            args.otmpc_record,
            args.diag_csv,
            args.out,
            only_hard_windows=args.only_hard_windows,
            window_pad_s=args.window_pad_s,
            trl_gap_thresh=args.trl_gap_thresh,
        )
    if args.inspect:
        _print_inspect(report)
    else:
        print(
            f"Wrote {report['path']} ({report['size']} bytes, "
            f"{report['messages']} messages)"
        )
    if report["errors"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
