"""Pose smoothing covers the same seconds at every frame rate.

The smoothing settings used to be frame counts, so a 5-frame window was
0.17 s at 30 fps and 0.83 s at 6 fps.  The longer window cut corners off the
track and shortened path length, which biased distance and speed by frame
rate.  The settings are now seconds, converted at each session's own fps.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from abel.models.schemas import PoseFeaturePreset, PoseSmoothingSettings
from abel.services.feature_prep_service import FeaturePrepService, PrepConfig
from abel.services.pose_processing_service import PoseData, PoseProcessingService

# Three minutes of a real 30 fps open-field track (DR24, ABEL position export).
TRACK = Path(__file__).parent / "data" / "dr24_position_30fps.csv"


def _pose(x: np.ndarray, y: np.ndarray) -> PoseData:
    n = len(x)
    return PoseData(
        body_parts=["body"],
        x=pd.DataFrame({"body": x}, index=range(n), dtype=float),
        y=pd.DataFrame({"body": y}, index=range(n), dtype=float),
        likelihood=pd.DataFrame({"body": np.ones(n)}, index=range(n), dtype=float),
        centroid_x=np.asarray(x, dtype=float),
        centroid_y=np.asarray(y, dtype=float),
        n_frames=n,
    )


def _path_length(pose: PoseData) -> float:
    cx = np.asarray(pose.centroid_x, dtype=float)
    cy = np.asarray(pose.centroid_y, dtype=float)
    return float(np.hypot(np.diff(cx), np.diff(cy)).sum())


def _track_at(fps: int) -> PoseData:
    """The same motion as a camera at *fps* would record it."""
    df = pd.read_csv(TRACK)
    step = 30 // fps
    return _pose(df["X"].to_numpy()[::step], df["Y"].to_numpy()[::step])


# ── The acceptance test: same motion, same path length ────────────────────

def test_same_motion_gives_the_same_path_length_at_6_15_and_30_fps() -> None:
    svc = PoseProcessingService()
    settings = PoseSmoothingSettings()
    lengths = {
        fps: _path_length(svc.clean_pose(_track_at(fps), **settings.clean_kwargs(fps)))
        for fps in (30, 15, 6)
    }
    for fps in (15, 6):
        assert lengths[fps] == pytest.approx(lengths[30], rel=0.05), lengths


def test_a_fixed_frame_window_would_fail_the_same_check() -> None:
    # Guards the test above: the old behavior (5 frames whatever the rate)
    # loses more than a tenth of the path at 6 fps on this track.
    svc = PoseProcessingService()
    at_30 = _path_length(svc.clean_pose(_track_at(30), smoothing_window=5))
    at_6 = _path_length(svc.clean_pose(_track_at(6), smoothing_window=5))
    assert at_6 < 0.9 * at_30


# ── Seconds to frames ─────────────────────────────────────────────────────

@pytest.mark.parametrize(
    ("fps", "expected"),
    [(30.0, (5, 10, 30)), (29.97, (5, 10, 30)), (15.0, (3, 5, 15)),
     (6.0, (1, 2, 6)), (60.0, (10, 20, 60)), (None, (5, 10, 30)), (0.0, (5, 10, 30))],
)
def test_default_durations_in_frames(fps, expected) -> None:
    assert PoseSmoothingSettings().frames_signature(fps) == expected


def test_zero_durations_stay_off_at_every_rate() -> None:
    s = PoseSmoothingSettings(smoothing_window_s=0, interpolate_max_gap_s=0, absence_max_fill_s=0)
    for fps in (6, 30, 120):
        assert s.frames_signature(fps) == (1, 0, 0)
    # A short but nonzero bound never rounds down to "off".
    assert PoseSmoothingSettings(absence_max_fill_s=0.05).absence_max_fill_frames(6) == 1


def test_load_and_clean_converts_at_the_session_fps(tmp_path: Path, monkeypatch) -> None:
    svc = PoseProcessingService()
    seen: list[dict] = []
    monkeypatch.setattr(svc, "load", lambda path, keypoint_aliases=None: _track_at(6))
    monkeypatch.setattr(svc, "clean_pose", lambda pose, **kw: seen.append(kw) or pose)
    svc.load_and_clean(tmp_path / "p.h5", PoseSmoothingSettings(), fps=6.0)
    svc.load_and_clean(tmp_path / "p.h5", PoseSmoothingSettings())
    assert [(k["smoothing_window"], k["interpolate_max_gap"], k["absence_max_fill_frames"])
            for k in seen] == [(1, 2, 6), (5, 10, 30)]


# ── Migration from frame counts ───────────────────────────────────────────

@pytest.mark.parametrize("window", [1, 2, 3, 4, 5, 7, 9, 15, 31])
def test_old_frame_settings_give_the_same_frames_at_30_fps(window: int) -> None:
    old = PoseSmoothingSettings(
        smoothing_window=window, interpolate_max_gap=7, absence_max_fill_frames=45,
    )
    assert old.frames_signature(30.0) == (window, 7, 45)


def test_old_project_yaml_and_manifest_load(tmp_path: Path) -> None:
    (tmp_path / "project.yaml").write_text(
        yaml.safe_dump({"feature_extraction": {"smoothing_window": 3}}), encoding="utf-8",
    )
    s = PoseSmoothingSettings.load_from_project(tmp_path)
    assert s.smoothing_window_s == pytest.approx(0.1)
    assert s.frames_signature(30.0) == (3, 10, 30)
    assert s.frames_signature(6.0) == (1, 2, 6)

    # import_manifest.json stores the whole settings block.
    stored = json.loads(json.dumps({
        "likelihood_threshold": 0.2, "interpolate_dropouts": True,
        "interpolate_max_gap": 10, "smoothing_window": 5, "absence_max_fill_frames": 0,
    }))
    assert PoseSmoothingSettings(**stored).frames_signature(30.0) == (5, 10, 0)


def test_seconds_win_over_a_leftover_frame_key() -> None:
    s = PoseSmoothingSettings(smoothing_window=9, smoothing_window_s=0.1)
    assert s.smoothing_window_frames(30.0) == 3


def test_saved_tab_value_rounded_to_4_places_is_still_the_default() -> None:
    # The tab saves 5/30 s as 0.1667.  That must not look like a changed
    # setting, or every project would rebuild its caches on the first save.
    s = PoseSmoothingSettings(smoothing_window_s=0.1667)
    assert s.cache_signature() == {}
    assert s.smoothing_window_frames(30.0) == 5


def test_cache_signature_keeps_the_old_keys() -> None:
    assert PoseSmoothingSettings(smoothing_window=3).cache_signature() == {"smoothing_window": 3}
    assert PoseSmoothingSettings(smoothing_window_s=0.25).cache_signature() == {
        "smoothing_window_s": 0.25
    }


def test_old_preset_migrates() -> None:
    old = PoseFeaturePreset(preset_id="p", name="p", smoothing_window=5)
    assert old.smoothing_window_frames() == 5
    assert old.model_copy(update={"source_fps": 6.0}).smoothing_window_frames() == 1
    assert PoseFeaturePreset(preset_id="p", name="p").smoothing_window_frames() == 3


# ── Cache invalidation ────────────────────────────────────────────────────

def _project(root: Path, rates: dict[str, float], source_fps: float) -> None:
    (root / "derived" / "review_tables").mkdir(parents=True, exist_ok=True)
    (root / "derived" / "review_tables" / "import_manifest.json").write_text(
        json.dumps({
            "videos": [{"asset_id": f"v_{sid}", "fps": fps} for sid, fps in rates.items()],
            "linked_sessions": [
                {"session_id": sid, "video_asset_id": f"v_{sid}"} for sid in rates
            ],
        }),
        encoding="utf-8",
    )
    (root / "project.yaml").write_text(
        yaml.safe_dump({"feature_extraction": {"source_fps": source_fps, "smoothing_window": 5}}),
        encoding="utf-8",
    )


def _legacy_signatures(root: Path, monkeypatch) -> None:
    """Write the signatures a pre-0.38 build would have written."""
    with monkeypatch.context() as m:
        m.setattr(
            FeaturePrepService, "_smoothing_signature",
            staticmethod(lambda project_root: {}),
        )
        FeaturePrepService._write_signatures(root, {}, PrepConfig())


def test_30_fps_project_keeps_its_caches(tmp_path: Path, monkeypatch) -> None:
    _project(tmp_path, {"a": 30.0, "b": 29.97}, source_fps=30.0)
    _legacy_signatures(tmp_path, monkeypatch)
    assert FeaturePrepService._pose_changed(tmp_path, {}) is False
    assert FeaturePrepService._context_changed(tmp_path, {}, PrepConfig()) is False


@pytest.mark.parametrize(
    ("rates", "source_fps"),
    [({"a": 6.0, "b": 6.0}, 6.0), ({"a": 30.0, "b": 15.0, "c": 6.0}, 30.0)],
)
def test_other_rates_rebuild_once(tmp_path: Path, monkeypatch, rates, source_fps) -> None:
    _project(tmp_path, rates, source_fps=source_fps)
    _legacy_signatures(tmp_path, monkeypatch)
    assert FeaturePrepService._pose_changed(tmp_path, {}) is True
    FeaturePrepService._write_signatures(tmp_path, {}, PrepConfig())
    assert FeaturePrepService._pose_changed(tmp_path, {}) is False
