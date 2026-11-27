"""Bout cleanup of a multi-behavior trace uses each behavior's saved settings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from abel.temporal_refinement.temporal_refinement_service import (
    TemporalRefinementConfig,
    TemporalRefinementService,
)

FREEZE = "aaaa1111-0000-0000-0000-000000000001"
SCAN = "bbbb2222-0000-0000-0000-000000000002"
REAR = "cccc3333-0000-0000-0000-000000000003"


def _project(tmp_path: Path, by_behavior: dict) -> Path:
    root = tmp_path / "proj"
    concept = root / "derived" / "temporal_refinement" / "target_behavior"
    inf = concept / "inference_x"
    inf.mkdir(parents=True)
    (root / "config").mkdir()

    n = 400
    freeze = np.zeros(n, dtype=np.float32)
    freeze[50:90] = 0.9  # two 40-frame runs split by a 30-frame pause
    freeze[120:160] = 0.9
    scan = np.zeros(n, dtype=np.float32)
    scan[200:214] = 0.9  # one 14-frame head scan
    rear = np.zeros(n, dtype=np.float32)
    rear[300:320] = 0.9  # one 20-frame rear, no saved settings
    trace = pd.DataFrame(
        {
            "frame": np.arange(n),
            "probability": np.maximum.reduce([freeze, scan, rear]),
            f"prob_{FREEZE}": freeze,
            f"prob_{SCAN}": scan,
            f"prob_{REAR}": rear,
        }
    )
    trace_path = inf / "s1_trace.parquet"
    trace.to_parquet(trace_path, index=False)
    (inf / "inference_manifest.json").write_text(
        json.dumps({"window_frames": 15, "trace_paths": {"s1": str(trace_path)}}),
        encoding="utf-8",
    )
    (concept / "latest.json").write_text(
        json.dumps({"inference_dir": str(inf)}), encoding="utf-8"
    )
    (root / "config" / "temporal_review_settings.json").write_text(
        json.dumps({"__all__": {}, "by_behavior": by_behavior}), encoding="utf-8"
    )
    return root


def _run(root: Path, monkeypatch) -> tuple[dict[str, list[tuple[int, int]]], dict]:
    service = TemporalRefinementService()
    service.set_project(root)
    monkeypatch.setattr(service._imports, "load_manifest", lambda _root: None)
    cfg = TemporalRefinementConfig(
        smoothing_window=1,
        onset_threshold=0.5,
        min_bout_duration_frames=30,
        merge_gap_frames=6,
    )
    result = service.run_temporal_refinement_postprocess("target_behavior", config=cfg)
    post = Path(result["postprocess_dir"])
    bouts = {}
    for bid in (FREEZE, SCAN, REAR):
        df = pd.read_parquet(post / "bout_outputs" / f"{bid}__s1_bouts.parquet")
        bouts[bid] = list(zip(df["start_frame"].tolist(), df["end_frame"].tolist()))
    manifest = json.loads((post / "postprocess_manifest.json").read_text(encoding="utf-8"))
    return bouts, manifest


def test_each_behavior_uses_its_own_saved_settings(tmp_path, monkeypatch):
    root = _project(
        tmp_path,
        {
            # The shared control state is not a behavior and must not leak in.
            "target_behavior": {"min_bout_duration_frames": 300},
            FREEZE: {"merge_gap_frames": 60},
            SCAN: {"min_bout_duration_frames": 8},
        },
    )
    bouts, manifest = _run(root, monkeypatch)

    assert bouts[FREEZE] == [(50, 159)]  # 30-frame pause merged by its 60-frame gap
    assert bouts[SCAN] == [(200, 213)]  # kept by its 8-frame minimum
    assert bouts[REAR] == []  # no saved settings: the passed 30-frame minimum applies
    assert manifest["postprocess_by_behavior"][FREEZE]["merge_gap_frames"] == 60
    assert manifest["postprocess_by_behavior"][SCAN]["min_bout_duration_frames"] == 8
    assert REAR not in manifest["postprocess_by_behavior"]


def test_without_saved_settings_the_passed_config_applies(tmp_path, monkeypatch):
    root = _project(tmp_path, {})
    bouts, manifest = _run(root, monkeypatch)

    assert bouts[FREEZE] == [(50, 89), (120, 159)]
    assert bouts[SCAN] == []
    assert manifest["postprocess_by_behavior"] == {}


def test_changed_behavior_settings_give_a_new_run(tmp_path, monkeypatch):
    root = _project(tmp_path, {SCAN: {"min_bout_duration_frames": 8}})
    service = TemporalRefinementService()
    service.set_project(root)
    monkeypatch.setattr(service._imports, "load_manifest", lambda _root: None)
    cfg = TemporalRefinementConfig(smoothing_window=1, onset_threshold=0.5)
    first = service.run_temporal_refinement_postprocess("target_behavior", config=cfg)

    settings = root / "config" / "temporal_review_settings.json"
    settings.write_text(
        json.dumps({"by_behavior": {SCAN: {"min_bout_duration_frames": 20}}}),
        encoding="utf-8",
    )
    second = service.run_temporal_refinement_postprocess("target_behavior", config=cfg)

    assert second["status"] == "ok"
    assert second["postprocess_dir"] != first["postprocess_dir"]
