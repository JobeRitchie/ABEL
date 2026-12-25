"""ROI sizes in millimeters, resolved per session from its pixel scale.

Camera distance can differ between sessions of one project, so a zone drawn in
pixels covers a different physical area in each.  A size in mm keeps the drawn
position and takes the pixel size from each session's own calibration.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from abel.services.roi_service import ROIService, clear_roi_config_cache
from abel.utils import roi_geometry


@pytest.fixture
def project(tmp_path: Path) -> Path:
    clear_roi_config_cache()
    manifest = {
        "videos": [{"asset_id": "v3", "pixels_per_mm": 4.0}],
        "linked_sessions": [
            {"session_id": "s1", "pixels_per_mm": 2.0},
            {"session_id": "s2", "pixels_per_mm": 3.0},
            {"session_id": "s3", "video_asset_id": "v3"},
            {"session_id": "s4"},
        ],
    }
    path = tmp_path / "derived" / "review_tables" / "import_manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


def test_resize_keeps_the_center_for_each_shape() -> None:
    rect = roi_geometry.resize_roi({"x": 100, "y": 100, "w": 40, "h": 20}, 80, 60)
    assert (rect["x"], rect["y"], rect["w"], rect["h"]) == (80, 80, 80, 60)

    keep = roi_geometry.resize_roi({"x": 100, "y": 100, "w": 40, "h": 20}, 80)
    assert (keep["w"], keep["h"]) == (80, 40)

    circle = roi_geometry.resize_roi({"shape": "circle", "cx": 50, "cy": 60, "r": 5}, 30)
    assert (circle["cx"], circle["cy"], circle["r"]) == (50, 60, 15)

    poly = roi_geometry.resize_roi(
        {"shape": "polygon", "points": [[0, 0], [10, 0], [10, 10], [0, 10]]}, 20, 40,
    )
    pts = np.asarray(poly["points"])
    assert pts.min(axis=0).tolist() == [-5, -15]
    assert pts.max(axis=0).tolist() == [15, 25]


def test_resize_leaves_an_empty_zone_or_zero_size_alone() -> None:
    assert roi_geometry.resize_roi({"x": 0, "y": 0, "w": 0, "h": 0}, 50)["w"] == 0
    assert roi_geometry.resize_roi({"x": 5, "y": 5, "w": 10, "h": 10}, 0)["w"] == 10


def test_zone_follows_each_sessions_pixel_scale(project: Path) -> None:
    svc = ROIService()
    cfg = svc.load(project)
    cfg["project_rois"]["target_zones"] = [{"x": 100, "y": 100, "w": 50, "h": 50}]
    svc.save(project, cfg)
    assert svc.set_zone_size_mm(project, 0, 100.0, 50.0) is True
    assert svc.set_zone_size_mm(project, 0, 100.0, 50.0) is False

    sizes = {
        sid: (roi["w"], roi["h"])
        for sid in ("s1", "s2", "s3", "s4")
        for roi in svc.resolve_target_rois(project, f"m::{sid}")
    }
    assert sizes == {
        "s1": (200, 100),   # 2 px/mm
        "s2": (300, 150),   # 3 px/mm
        "s3": (400, 200),   # scale stored on the video
        "s4": (50, 50),     # no scale: the drawn size
    }
    for sid in ("s1", "s2", "s3"):
        roi = svc.resolve_target_rois(project, f"m::{sid}")[0]
        assert roi_geometry.roi_center(roi) == (125.0, 125.0)
    # A bare subject key names no session, so there is no scale to apply.
    assert svc.resolve_target_rois(project, "m")[0]["w"] == 50
    assert svc.sessions_missing_scale(project, ["m::s1", "m::s4"]) == ["m::s4"]


def test_subject_override_keeps_its_position(project: Path) -> None:
    svc = ROIService()
    cfg = svc.load(project)
    cfg["subject_rois"]["m::s1"] = {
        "target_zones": [{"shape": "circle", "cx": 300, "cy": 200, "r": 10}],
    }
    svc.save(project, cfg)
    svc.set_zone_size_mm(project, 0, 60.0)

    roi = svc.resolve_target_rois(project, "m::s1")[0]
    assert (roi["cx"], roi["cy"], roi["r"]) == (300, 200, 60.0)


def test_file_is_unchanged_until_a_size_is_set(project: Path) -> None:
    svc = ROIService()
    svc.save(project, svc.load(project))
    path = project / ROIService.ROI_FILE
    before = path.read_text(encoding="utf-8")
    assert "zone_size_mm" not in before

    svc.set_zone_size_mm(project, 0, 25.0)
    assert "zone_size_mm" in path.read_text(encoding="utf-8")
    svc.set_zone_size_mm(project, 0, 0.0)
    assert path.read_text(encoding="utf-8") == before
