from abel.models.schemas import CandidateWindow, ReviewDecision, ReviewDecisionType
from abel.services.export_service import ExportService


def test_accepted_behavior_intervals_use_adjusted_bounds() -> None:
    candidates = [
        CandidateWindow(window_id="a", session_id="s1", start_frame=10, end_frame=30, behavior_id="groom"),
        CandidateWindow(window_id="b", session_id="s1", start_frame=40, end_frame=80, behavior_id="rear"),
    ]
    decisions = [
        ReviewDecision(
            decision_id="d1",
            clip_id="a",
            reviewer="r",
            old_status="unscored",
            new_status="reviewed",
            decision=ReviewDecisionType.ACCEPT,
            adjusted_start_frame=12,
            adjusted_end_frame=25,
        ),
        ReviewDecision(
            decision_id="d2",
            clip_id="b",
            reviewer="r",
            old_status="unscored",
            new_status="reviewed",
            decision=ReviewDecisionType.REJECT,
        ),
    ]

    service = ExportService()
    intervals = service._accepted_behavior_intervals_by_session(candidates, decisions)

    assert intervals == {"s1": {"groom": [(12, 25)]}}


def test_accepted_behavior_intervals_prefer_decision_behavior_label() -> None:
    candidates = [
        CandidateWindow(window_id="a", session_id="s1", start_frame=10, end_frame=30, behavior_id="groom"),
    ]
    decisions = [
        ReviewDecision(
            decision_id="d1",
            clip_id="a",
            reviewer="r",
            old_status="unscored",
            new_status="reviewed",
            decision=ReviewDecisionType.ACCEPT,
            behavior_label="dig",
        ),
    ]

    service = ExportService()
    intervals = service._accepted_behavior_intervals_by_session(candidates, decisions)

    assert intervals == {"s1": {"dig": [(10, 30)]}}


def test_active_behaviors_for_frame() -> None:
    behavior_intervals = {
        "groom": [(10, 20)],
        "rear": [(15, 18), (30, 35)],
    }

    assert service_active(behavior_intervals, 9) == []
    assert service_active(behavior_intervals, 16) == ["groom", "rear"]
    assert service_active(behavior_intervals, 33) == ["rear"]


def service_active(behavior_intervals: dict[str, list[tuple[int, int]]], frame: int) -> list[str]:
    return ExportService._active_behaviors_for_frame(behavior_intervals, frame)


def test_overlay_supersample_scale_prefers_small_videos() -> None:
    assert ExportService._overlay_supersample_scale(480) == 3
    assert ExportService._overlay_supersample_scale(720) == 2
    assert ExportService._overlay_supersample_scale(1080) == 1


def test_overlay_supersample_scale_honors_explicit_override() -> None:
    assert ExportService._overlay_supersample_scale(360, {"overlay_supersample_scale": 4}) == 4
    assert ExportService._overlay_supersample_scale(360, {"overlay_supersample_scale": 99}) == 4
    assert ExportService._overlay_supersample_scale(360, {"overlay_supersample_scale": -1}) == 3


def test_multi_animal_intervals_credit_each_animal(tmp_path) -> None:
    """Each animal gets its own trace bouts; reviewed clips fill behaviors the
    traces do not score, keyed by the animal in the segment id."""
    import json

    import numpy as np
    import pandas as pd

    frames = np.arange(200)
    inf = tmp_path / "derived" / "temporal_refinement" / "target_behavior" / "inf"
    inf.mkdir(parents=True)
    paths = {}
    for aid, lo in (("green", 20), ("S1:track_1", 120)):
        p = inf / f"{aid.replace(':', '_')}.parquet"
        pd.DataFrame({
            "frame": frames,
            "prob_sniff": np.where((frames >= lo) & (frames < lo + 40), 0.95, 0.01),
        }).to_parquet(p)
        paths[aid] = str(p)
    (inf / "inference_manifest.json").write_text(json.dumps({"animal_trace_paths": {"s1": paths}}))
    (inf.parent / "latest.json").write_text(json.dumps({"inference_dir": str(inf)}))

    candidates = [CandidateWindow(
        window_id="seg_S1:track_1_s1_150_170", session_id="s1",
        start_frame=150, end_frame=170, behavior_id="groom",
    )]
    decisions = [ReviewDecision(
        decision_id="d", clip_id="seg_S1:track_1_s1_150_170", reviewer="r",
        old_status="unscored", new_status="reviewed", decision=ReviewDecisionType.ACCEPT,
    )]

    service = ExportService()
    service.set_project(tmp_path)
    out = service._animal_intervals_by_session(candidates, decisions, {"s1"})

    green = out["s1"]["green"]["sniff"]
    other = out["s1"]["S1:track_1"]["sniff"]
    assert green and all(s < 100 for s, _ in green)
    assert other and all(s >= 100 for s, _ in other)
    assert out["s1"]["S1:track_1"]["groom"] == [(150, 170)]
    assert "groom" not in out["s1"]["green"]


def test_top_right_label_multiline_grows_box() -> None:
    import numpy as np

    one = np.zeros((480, 640, 3), dtype=np.uint8)
    two = one.copy()
    ExportService._draw_top_right_label(one, "a: x")
    ExportService._draw_top_right_label(two, "a: x\nb: y", line_colors=[(0, 0, 255), None])
    rows_one = np.flatnonzero(one.any(axis=(1, 2)))
    rows_two = np.flatnonzero(two.any(axis=(1, 2)))
    assert rows_two.max() > rows_one.max()
    assert (two[..., 2] > two[..., 1] + 60).any()  # first line drawn red
