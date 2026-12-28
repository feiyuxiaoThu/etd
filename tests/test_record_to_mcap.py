"""Unit and end-to-end tests for scripts/record_to_mcap.py (Foxglove MCAP export)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "record_to_mcap.py"
SAMPLE_DIR = ROOT / "examples" / "foxglove_sample_113400"
SAMPLE_OTMPC = SAMPLE_DIR / "otmpc_113400_20s.ad.record"
SAMPLE_DIAG = SAMPLE_DIR / "diag_113400_pred.csv"
RAW_RECORD = Path(
    "/data/datasets/AD_Datasets/HR/truck_20261214/20261214113400/ad.record"
)
LAYOUT_PATH = ROOT / "docs" / "foxglove_otmpc_layout.json"


def _load_module():
    spec = importlib.util.spec_from_file_location("record_to_mcap", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


rtm = _load_module()


# ---------------------------------------------------------------------------
# MCAP v0 writer / reader / schemas
# ---------------------------------------------------------------------------
def test_mcap_writer_roundtrip_magic_crc_and_third_party_compat(tmp_path):
    out = tmp_path / "roundtrip.mcap"
    writer = rtm.MCAPWriter(out)
    schema_data = json.dumps(rtm.SCHEMA_DEFS["foxglove.FrameTransform"]).encode()
    sid = writer.add_schema("foxglove.FrameTransform", "jsonschema", schema_data)
    cid = writer.add_channel("/tf", "json", sid)
    payload1 = json.dumps({"x": 1.0, "y": 2.0}).encode()
    payload2 = json.dumps({"x": 3.0, "y": 4.0}).encode()
    writer.add_message("/tf", 2_000_000_000, payload2, sequence=1)
    writer.add_message("/tf", 1_000_000_000, payload1, sequence=0)
    writer.close()

    raw = out.read_bytes()
    assert raw[:8] == rtm.MCAP_MAGIC
    assert raw[-8:] == rtm.MCAP_MAGIC

    parsed = rtm.read_mcap(out)
    assert parsed["header"]["library"]
    assert [m["topic"] for m in parsed["messages"]] == ["/tf", "/tf"]
    # Messages are written in chronological order.
    assert parsed["messages"][0]["log_time"] == 1_000_000_000
    assert parsed["messages"][0]["data"] == payload1
    assert parsed["messages"][1]["data"] == payload2
    assert parsed["statistics"]["message_count"] == 2
    assert parsed["statistics"]["channel_message_counts"][cid] == 2
    assert parsed["schemas"][sid]["name"] == "foxglove.FrameTransform"

    report = rtm.inspect_mcap(out)
    assert report["errors"] == []
    assert report["counts"] == {"/tf": 2}

    mcap = pytest.importorskip("mcap.reader")
    with open(out, "rb") as f:
        reader = mcap.make_reader(f, validate_crcs=True)
        summary = reader.get_summary()
        assert summary is not None
        assert summary.statistics is not None
        assert summary.statistics.message_count == 2
        assert {s.name for s in summary.schemas.values()} == {"foxglove.FrameTransform"}
        seen = [(ch.topic, msg.data) for _, ch, msg in reader.iter_messages()]
        assert seen == [("/tf", payload1), ("/tf", payload2)]


def test_embedded_schemas_are_valid_json_schema():
    assert set(rtm.SCHEMA_DEFS) == {
        "foxglove.FrameTransform",
        "foxglove.SceneUpdate",
        "etd.OTMPCDiag",
    }
    for name, schema in rtm.SCHEMA_DEFS.items():
        encoded = json.dumps(schema)
        decoded = json.loads(encoded)
        assert decoded["type"] == "object"
        assert "properties" in decoded
        if name == "etd.OTMPCDiag":
            assert set(decoded["required"]) == set(rtm.DIAG_COLUMNS)
            assert len(rtm.DIAG_COLUMNS) == 18


def test_empty_dynamic_layer_emits_deletion_only_scene_update():
    collector = rtm.EventCollector()
    rtm.add_obstacles_message(collector, 1.0, [])
    rtm.add_obs_predictions_message(collector, 1.0, [], None, 0.0)
    rtm.add_road_corridor_message(collector, 1.0, [])
    rtm.add_trajectory_message(
        collector,
        "/viz/traj_diffusion",
        1.0,
        "base_link",
        "diffusion_mode_0",
        [],
        rtm._color(0.5, 0.5, 0.5, 1.0),
        0.1,
        dashed=True,
    )
    payloads = [json.loads(e[4]) for e in collector.events]
    assert len(payloads) == 5
    for payload in payloads:
        assert payload["entities"] == []
        assert payload["deletions"] == [
            {"timestamp": rtm.time_msg(1.0), "type": 1, "id": ""}
        ]


# ---------------------------------------------------------------------------
# Coordinate / geometry contracts
# ---------------------------------------------------------------------------
def test_pose_yaw_prefers_quaternion_and_falls_back_to_heading_degrees():
    # Quaternion encoding yaw = 152.06 deg should win over a bogus heading.
    yaw_rad = math.radians(152.06)
    q = rtm.quat_from_yaw(yaw_rad)
    msg = SimpleNamespace(
        orientation=SimpleNamespace(qx=q["x"], qy=q["y"], qz=q["z"], qw=q["w"]),
        heading=-123.0,
    )
    yaw, quat = rtm.extract_yaw_and_quat(msg)
    assert yaw == pytest.approx(yaw_rad, abs=1e-9)
    assert math.sqrt(sum(v * v for v in quat.values())) == pytest.approx(1.0)

    # Invalid quaternion (all zeros) -> heading is in degrees.
    msg_bad = SimpleNamespace(
        orientation=SimpleNamespace(qx=0.0, qy=0.0, qz=0.0, qw=0.0),
        heading=152.06,
    )
    yaw2, quat2 = rtm.extract_yaw_and_quat(msg_bad)
    assert yaw2 == pytest.approx(yaw_rad, abs=1e-9)
    assert quat2["w"] == pytest.approx(math.cos(0.5 * yaw_rad))


def test_ego_geometry_49t_centers_hitch_and_discs():
    # Tractor center: L/2 - rear_overhang = 3.75 - 1.504 = 2.246
    assert rtm.TRACTOR_CENTER_X == pytest.approx(2.246)
    assert rtm.TRACTOR_CENTER_Z == pytest.approx(1.65)
    assert rtm.HITCH_X == pytest.approx(0.326)

    # Straight trailer: center 5.145 m behind hitch.
    cx, cy, yaw2 = rtm.trailer_center_base_link(0.0)
    assert cx == pytest.approx(0.326 - 5.145)
    assert cy == pytest.approx(0.0)
    assert yaw2 == pytest.approx(0.0)

    # Articulated trailer: yaw2 = -hitch.
    hitch = math.radians(20.0)
    cx2, cy2, yaw2b = rtm.trailer_center_base_link(hitch)
    assert yaw2b == pytest.approx(-hitch)
    assert cx2 == pytest.approx(0.326 - 5.145 * math.cos(-hitch))
    assert cy2 == pytest.approx(-5.145 * math.sin(-hitch))

    # 8-disc envelope matching VehicleParams::tractor_disc_x / trailer_disc_s.
    tx = rtm.tractor_disc_x()
    assert tx == pytest.approx([0.024, 2.246, 4.468])
    ts = rtm.trailer_disc_s()
    assert len(ts) == 5
    assert ts[0] == pytest.approx(-0.08)
    assert ts[-1] == pytest.approx(10.37)
    assert ts == sorted(ts)
    assert rtm.TRACTOR_DISC_RADIUS == pytest.approx(1.528)
    assert rtm.TRAILER_DISC_RADIUS == pytest.approx(1.275)
    discs = rtm.ego_disc_positions_base_link(0.0)
    assert len(discs) == 8
    assert [d["r"] for d in discs] == pytest.approx([1.528] * 3 + [1.275] * 5)
    # Trailer disc i sits behind the hitch along +x for straight trailer.
    for disc, s in zip(discs[3:], ts):
        assert disc["x"] == pytest.approx(0.326 - s)
        assert disc["y"] == pytest.approx(0.0)


def test_ghost_trailer_rk4_and_rectangles():
    # Straight motion: trailer yaw stays equal to tractor yaw.
    samples = [
        {"t": 0.1 * i, "x": 2.0 * i, "y": 0.0, "theta": 0.0, "v": 2.0}
        for i in range(41)
    ]
    ghosts = rtm.ghost_trailer_poses(samples, hitch0_rad=0.0)
    assert [g["t"] for g in ghosts] == [1.0, 2.0, 3.0, 4.0]
    for g in ghosts:
        assert g["yaw"] == pytest.approx(0.0, abs=1e-6)
        # Hitch at (x+0.326, 0); trailer center 5.145 behind hitch.
        expected_x = 20.0 * g["t"] + 0.326 - 5.145
        assert g["x"] == pytest.approx(expected_x, abs=1e-6)
        assert g["y"] == pytest.approx(0.0, abs=1e-6)

    # Turning trajectory produces nonzero articulation; RK4 matches reference step.
    yaw2_next = rtm.step_trailer_rk4(0.0, 0.1, 0.0, 5.0, 0.1)
    assert 0.0 < yaw2_next < 0.1  # trailer yaw lags tractor yaw
    assert yaw2_next == pytest.approx(0.0069, abs=2e-3)
    turn_samples = [
        {"t": 0.1 * i, "x": 5.0 * i, "y": 0.0, "theta": 0.02 * i, "v": 5.0}
        for i in range(41)
    ]
    ghosts_turn = rtm.ghost_trailer_poses(turn_samples, hitch0_rad=0.0)
    # Tractor yaw at t=1 is 0.2 rad; trailer lags behind (yaw2 < yaw1).
    assert ghosts_turn[0]["yaw"] < 0.2
    assert ghosts_turn[0]["yaw"] < ghosts_turn[1]["yaw"] < ghosts_turn[2]["yaw"]

    corners = rtm.trailer_rect_corners(0.0, 0.0, 0.0)
    assert len(corners) == 4
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    assert max(xs) - min(xs) == pytest.approx(13.0)
    assert max(ys) - min(ys) == pytest.approx(2.55)


def test_agent_prediction_anchoring_matches_cpp_formula_and_removes_offset():
    obs_x, obs_y = 10.0, 2.0
    yaw = math.radians(90.0)
    # ENU future tracklet displaced by a constant 1.29 m offset plus relative motion.
    offset = (1.29, -2.0)
    ft = [
        (100.0 + offset[0] + 0.5 * i, 200.0 + offset[1] + 0.0 * i)
        for i in range(10)
    ]
    anchored = rtm.anchor_prediction_to_base_link(obs_x, obs_y, yaw, ft, horizon=4)
    # R_enu2ego = [[c, s], [-s, c]] with yaw=90 deg maps ENU +x (0.5) to base_link -y.
    assert anchored[0] == pytest.approx((obs_x, obs_y - 0.5))
    # Adding any constant ENU offset to the whole tracklet cancels out.
    ft_shifted = [(x + 5.0, y - 7.0) for x, y in ft]
    anchored_shifted = rtm.anchor_prediction_to_base_link(
        obs_x, obs_y, yaw, ft_shifted, horizon=4
    )
    for (ax, ay), (bx, by) in zip(anchored, anchored_shifted):
        assert ax == pytest.approx(bx)
        assert ay == pytest.approx(by)

    # CV extrapolation uses live base_link velocity.
    cv = rtm.cv_prediction_base_link(1.0, 2.0, 2.0, -1.0, horizon=4, dt=0.1)
    assert cv[0] == pytest.approx((1.2, 1.9))
    assert cv[3] == pytest.approx((1.8, 1.6))


# ---------------------------------------------------------------------------
# Diag CSV + hard windows
# ---------------------------------------------------------------------------
def test_diag_csv_18_columns_and_hard_windows():
    rows = rtm.parse_diag_csv(SAMPLE_DIAG)
    assert len(rows) == 164
    assert set(rows[0]) == set(rtm.DIAG_COLUMNS)
    for col in rtm.DIAG_INT_COLUMNS:
        assert isinstance(rows[0][col], int)
    for row in rows:
        assert math.isfinite(row["ts"])
        assert row["trl_gap_m"] >= -10.0

    hard_rows = [
        r for r in rows if int(r["mrm"]) == 1 or float(r["trl_gap_m"]) < 0.5
    ]
    assert len(hard_rows) == 7
    windows = rtm.compute_hard_windows(rows, pad_s=5.0, trl_gap_thresh=0.5)
    assert len(windows) == 1
    assert windows[0][0] == pytest.approx(1797219237.425)
    assert windows[0][1] == pytest.approx(1797219257.438)
    for row in hard_rows:
        assert rtm.in_windows(row["ts"], windows)
    kept = [r for r in rows if rtm.in_windows(r["ts"], windows)]
    assert len(kept) < len(rows)
    assert len(kept) == 145  # excludes ~2.4 s before and ~2.2 s after

    # Synthetic non-overlapping windows merge only when overlapping.
    synth = [
        {"mrm": 1, "trl_gap_m": 5.0, "ts": 100.0},
        {"mrm": 0, "trl_gap_m": 0.1, "ts": 108.0},
        {"mrm": 0, "trl_gap_m": 1.0, "ts": 200.0},
        {"mrm": 1, "trl_gap_m": 5.0, "ts": 220.0},
    ]
    merged = rtm.compute_hard_windows(synth, pad_s=5.0, trl_gap_thresh=0.5)
    assert merged == [(95.0, 113.0), (215.0, 225.0)]
    assert rtm.compute_hard_windows([{"mrm": 0, "trl_gap_m": 1.0, "ts": 0.0}]) == []


# ---------------------------------------------------------------------------
# End-to-end single-package mode
# ---------------------------------------------------------------------------
def test_convert_single_end_to_end(tmp_path):
    out = tmp_path / "sample_only.mcap"
    report = rtm.convert_single(SAMPLE_OTMPC, SAMPLE_DIAG, out)
    assert report["errors"] == []
    counts = report["counts"]
    for topic in (
        "/tf",
        "/viz/ego_truck",
        "/viz/ego_discs",
        "/viz/traj_otmpc",
        "/viz/ghost_trailer",
        "/diag/otmpc",
    ):
        assert counts[topic] == 164
    # Single-package mode has no raw record -> raw-only layers stay empty.
    assert counts.get("/viz/obstacles", 0) == 0

    parsed = report["parsed"]
    by_topic: dict[str, list[dict]] = {}
    for msg in parsed["messages"]:
        by_topic.setdefault(msg["topic"], []).append(msg)

    tf0 = json.loads(by_topic["/tf"][0]["data"])
    assert tf0["parent_frame_id"] == "map"
    assert tf0["child_frame_id"] == "base_link"
    assert math.sqrt(sum(tf0["rotation"][k] ** 2 for k in "xyzw")) == pytest.approx(1.0)

    diag0 = json.loads(by_topic["/diag/otmpc"][0]["data"])
    assert set(diag0) == set(rtm.DIAG_COLUMNS)

    truck = json.loads(by_topic["/viz/ego_truck"][0]["data"])
    assert set(truck) == {"deletions", "entities"}
    ids = {e["id"] for e in truck["entities"]}
    assert {"ego_tractor", "ego_trailer"} <= ids
    tractor = next(e for e in truck["entities"] if e["id"] == "ego_tractor")
    hitch_sphere = tractor["spheres"][0]
    assert isinstance(hitch_sphere["size"], dict)
    assert set(hitch_sphere["size"]) == {"x", "y", "z"}
    assert hitch_sphere["size"]["x"] == pytest.approx(0.35)
    assert hitch_sphere["size"]["y"] == pytest.approx(0.35)
    assert hitch_sphere["size"]["z"] == pytest.approx(0.35)
    discs = json.loads(by_topic["/viz/ego_discs"][0]["data"])
    assert set(discs) == {"deletions", "entities"}
    spheres = discs["entities"][0]["spheres"]
    assert len(spheres) == 8
    for sp in spheres:
        assert isinstance(sp["size"], dict)
        assert set(sp["size"]) == {"x", "y", "z"}
        assert sp["size"]["x"] == sp["size"]["y"]
        assert sp["size"]["z"] == pytest.approx(0.18)

    ghosts = json.loads(by_topic["/viz/ghost_trailer"][0]["data"])
    assert set(ghosts) == {"deletions", "entities"}
    assert {e["id"] for e in ghosts["entities"]} == {
        "ghost_otmpc_t1",
        "ghost_otmpc_t2",
        "ghost_otmpc_t3",
        "ghost_otmpc_t4",
    }
    for ent in ghosts["entities"]:
        assert ent["lifetime"] == {"sec": 0, "nsec": 250_000_000}
        line = ent["lines"][0]
        assert line["type"] == 1  # LINE_LOOP
        assert len(line["points"]) == 4
        assert line["color"]["g"] > line["color"]["r"]

    # Third-party MCAP reader accepts the converted file with CRC validation.
    mcap = pytest.importorskip("mcap.reader")
    with open(out, "rb") as f:
        reader = mcap.make_reader(f, validate_crcs=True)
        summary = reader.get_summary()
        assert summary is not None
        assert summary.statistics is not None
        assert summary.statistics.message_count == report["messages"]
        seen_count = sum(1 for _ in reader.iter_messages())
        assert seen_count == report["messages"]


def test_convert_single_only_hard_windows(tmp_path):
    out_full = tmp_path / "full.mcap"
    out_hard = tmp_path / "hard.mcap"
    full = rtm.convert_single(SAMPLE_OTMPC, SAMPLE_DIAG, out_full)
    hard = rtm.convert_single(
        SAMPLE_OTMPC, SAMPLE_DIAG, out_hard, only_hard_windows=True
    )
    assert hard["errors"] == []
    assert hard["counts"]["/diag/otmpc"] == 145
    assert hard["messages"] < full["messages"]
    rows = rtm.parse_diag_csv(SAMPLE_DIAG)
    windows = rtm.compute_hard_windows(rows)
    for msg in hard["parsed"]["messages"]:
        if msg["topic"] == "/diag/otmpc":
            payload = json.loads(msg["data"])
            assert rtm.in_windows(payload["ts"], windows)


# ---------------------------------------------------------------------------
# End-to-end merged mode on host raw record (skipped if dataset absent)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not RAW_RECORD.exists(), reason="host raw ad.record not present")
def test_convert_merged_real_raw_all_layers_and_hard_windows(tmp_path):
    out_full = tmp_path / "merged.mcap"
    full = rtm.convert_merged(
        RAW_RECORD, SAMPLE_OTMPC, SAMPLE_DIAG, out_full, full_raw=False
    )
    assert full["errors"] == []
    for topic in rtm.TOPICS:
        assert full["counts"].get(topic, 0) > 0, f"{topic} has no messages"

    by_topic: dict[str, list[dict]] = {}
    for msg in full["parsed"]["messages"]:
        by_topic.setdefault(msg["topic"], []).append(msg)

    # Ghost trailer contains both green OT-MPC and orange iLQR outlines.
    ghost_colors = set()
    for msg in by_topic["/viz/ghost_trailer"]:
        payload = json.loads(msg["data"])
        for ent in payload["entities"]:
            for line in ent.get("lines", []):
                c = line["color"]
                ghost_colors.add((round(c["r"], 2), round(c["g"], 2), round(c["b"], 2)))
    assert (0.0, 0.9, 0.3) in ghost_colors
    assert (1.0, 0.55, 0.0) in ghost_colors

    # Dynamic-ID layers clear stale entities every frame.
    for topic in (
        "/viz/obstacles",
        "/viz/obs_pred_cv",
        "/viz/obs_pred_neural",
        "/viz/road_corridor",
        "/viz/traj_diffusion",
        "/viz/traj_guard",
    ):
        payload = json.loads(by_topic[topic][0]["data"])
        assert set(payload) == {"deletions", "entities"}
        assert len(payload["deletions"]) == 1
        deletion = payload["deletions"][0]
        assert deletion["type"] == 1  # DELETE_ALL
        assert deletion["id"] == ""
        assert set(deletion["timestamp"]) == {"sec", "nsec"}

    # Diffusion / GuardModel trajectories render as dashed LINE_LIST.
    for topic in ("/viz/traj_diffusion", "/viz/traj_guard"):
        payload = json.loads(by_topic[topic][0]["data"])
        for ent in payload["entities"]:
            line = ent["lines"][0]
            assert line["type"] == 2  # LINE_LIST
            assert len(line["points"]) % 2 == 0
            assert len(line["points"]) >= 2

    # Obstacle neural prediction is anchored in base_link (finite, near obstacle).
    obs_payload = json.loads(by_topic["/viz/obstacles"][0]["data"])
    pred_payload = json.loads(by_topic["/viz/obs_pred_neural"][0]["data"])
    assert {e["frame_id"] for e in obs_payload["entities"]} == {"base_link"}
    assert {e["frame_id"] for e in pred_payload["entities"]} == {"base_link"}
    assert pred_payload["entities"]
    for ent in pred_payload["entities"]:
        pts = ent["lines"][0]["points"]
        assert len(pts) == rtm.PRED_HORIZON
        assert all(math.isfinite(p["x"]) and math.isfinite(p["y"]) for p in pts)

    # Road corridor has white centerline + one merged translucent triangle strip.
    corr = json.loads(by_topic["/viz/road_corridor"][0]["data"])
    assert {e["frame_id"] for e in corr["entities"]} == {"base_link"}
    ent = corr["entities"][0]
    assert ent["lines"][0]["color"]["r"] == pytest.approx(1.0)
    assert len(ent["triangles"]) == 1
    tri = ent["triangles"][0]
    assert tri["color"]["a"] < 0.3
    n_lane_pts = len(ent["lines"][0]["points"])
    assert len(tri["points"]) == 6 * (n_lane_pts - 1)

    # Hard-window export is a strict subset covering all hard diag rows.
    out_hard = tmp_path / "merged_hard.mcap"
    hard = rtm.convert_merged(
        RAW_RECORD,
        SAMPLE_OTMPC,
        SAMPLE_DIAG,
        out_hard,
        full_raw=False,
        only_hard_windows=True,
    )
    assert hard["errors"] == []
    assert hard["messages"] < full["messages"]
    assert hard["messages"] <= 0.92 * full["messages"]
    rows = rtm.parse_diag_csv(SAMPLE_DIAG)
    windows = rtm.compute_hard_windows(rows)
    diag_hard = [
        json.loads(m["data"])["ts"]
        for m in hard["parsed"]["messages"]
        if m["topic"] == "/diag/otmpc"
    ]
    assert len(diag_hard) == 145
    for ts in diag_hard:
        assert rtm.in_windows(ts, windows)
    for row in rows:
        if int(row["mrm"]) == 1 or float(row["trl_gap_m"]) < 0.5:
            assert any(abs(row["ts"] - ts) < 1e-6 for ts in diag_hard)


# ---------------------------------------------------------------------------
# Layout JSON contract
# ---------------------------------------------------------------------------
def test_layout_json_valid_and_topics_match_output():
    layout = json.loads(LAYOUT_PATH.read_text(encoding="utf-8"))
    configs = layout["configById"]
    panels_3d = [c for c in configs.values() if c.get("type") == "3D"]
    assert len(panels_3d) == 1
    p3d = panels_3d[0]
    assert p3d["displayFrame"] == "map"
    assert p3d["fixedFrame"] == "map"
    assert p3d["followTf"] == "base_link"

    plot_panels = [c for c in configs.values() if c.get("type") == "Plot"]
    assert len(plot_panels) == 4
    referenced_topics = set(p3d["topics"].keys())
    plot_fields: dict[str, list[str]] = {}
    for panel in plot_panels:
        fields = []
        for path in panel["paths"]:
            value = path["value"]
            topic, field = value.rsplit(".", 1)
            assert topic == "/diag/otmpc"
            fields.append(field)
            referenced_topics.add(topic)
        plot_fields[panel["foxglovePanelTitle"]] = fields
        assert "referenceLines" in panel

    assert referenced_topics == set(rtm.TOPICS)
    # Spec 4.2 curve coverage across the four Plot panels.
    all_plot_fields = {f for fields in plot_fields.values() for f in fields}
    expected = {
        "trl_gap_m",
        "trc_gap_m",
        "hitch_deg",
        "max_hitch_deg",
        "max_alat",
        "max_dkappa",
        "v0",
        "path_len_m",
        "elapsed_ms",
        "mrm",
        "pred_matched",
        "pred_vs_cv_max_dev_m",
    }
    assert expected <= all_plot_fields
    # Layout references every panel in the mosaic.
    mosaic_text = json.dumps(layout["layout"])
    for panel_id in configs:
        assert panel_id in mosaic_text
