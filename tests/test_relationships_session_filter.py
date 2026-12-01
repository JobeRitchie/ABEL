"""The Relationships panel can run its analyses on one level of a factor."""

from __future__ import annotations

from types import SimpleNamespace

from abel.services import behavioral_motif_service as bms
from abel.services.behavioral_motif_service import MotifSettings
from abel.ui.tabs.behavior_analytics_tab import _BehaviorMotifWidget as W


def _panel(session_filter: dict[str, str]) -> SimpleNamespace:
    session_factors = {
        "M1 cond": {"Phase": "Conditioning", "Sex": "F"},
        "M1 ext": {"Phase": "Extinction", "Sex": "F"},
        "M2 cond": {"Phase": "Conditioning", "Sex": "M"},
        "M2 ext": {"Phase": "Extinction", "Sex": "M"},
    }

    def levels() -> dict[str, list[str]]:
        return {
            "Phase": ["Conditioning", "Extinction"],
            "Sex": ["F", "M"],
        }

    host = SimpleNamespace(
        _session_factors=session_factors,
        _levels_by_factor=levels,
        _summary_tab=SimpleNamespace(_checked_subjects=lambda: set(session_factors)),
        _project_fps=lambda: 30.0,
        _session_fps=lambda _sid: 30.0,
        _fps_by_session=lambda: {},
        _raw_bouts=[1],
        _session_label_by_session={
            "s1": "M1 cond", "s2": "M1 ext", "s3": "M2 cond", "s4": "M2 ext",
        },
    )
    settings = MotifSettings(session_filter=session_filter)
    p = SimpleNamespace(_host=host, _settings=settings)
    p._session_filter = lambda: W._session_filter(p)
    p._session_passes_filter = lambda lbl, flt=None: W._session_passes_filter(p, lbl, flt)
    p._get_behavior_ids_and_names = lambda: (["b"], ["B"], {"b": "B"})
    return p


def _sessions(p, monkeypatch) -> set[str]:
    monkeypatch.setattr(
        bms, "build_sequences",
        lambda *_a, **_k: {s: [(0.0, 1.0, "b")] for s in ("s1", "s2", "s3", "s4")},
    )
    return set(W._get_sequences_for_analysis(p))


def test_no_filter_keeps_every_checked_session(monkeypatch) -> None:
    assert _sessions(_panel({}), monkeypatch) == {"s1", "s2", "s3", "s4"}


def test_one_level_keeps_only_those_sessions(monkeypatch) -> None:
    p = _panel({"Phase": "Conditioning"})
    assert _sessions(p, monkeypatch) == {"s1", "s3"}


def test_filters_on_two_factors_combine(monkeypatch) -> None:
    p = _panel({"Phase": "Extinction", "Sex": "M"})
    assert _sessions(p, monkeypatch) == {"s4"}


def test_stale_level_is_ignored_not_excluding_everything(monkeypatch) -> None:
    p = _panel({"Phase": "Renamed level", "Gone factor": "x"})
    assert W._session_filter(p) == {}
    assert _sessions(p, monkeypatch) == {"s1", "s2", "s3", "s4"}


def test_filter_round_trips_through_settings_json(tmp_path) -> None:
    bms.save_motif_settings(tmp_path, MotifSettings(session_filter={"Phase": "Conditioning"}))
    assert bms.load_motif_settings(tmp_path).session_filter == {"Phase": "Conditioning"}


def test_groups_survive_a_graphs_level_filter_on_another_level() -> None:
    """Graphs filtered to one Phase must not ungroup the panel's other Phase."""
    from abel.ui.tabs.behavior_analytics_tab import (
        FACET_COMBINE, FACET_SPLIT, facet_session_labels,
    )

    p = _panel({"Phase": "Extinction"})
    host = p._host
    factors = ["Phase", "Sex"]
    host._facet_controls = {"Phase": "Conditioning", "Sex": FACET_SPLIT}
    host._session_groups_for_controls = lambda c: facet_session_labels(
        host._session_factors, factors, c
    )[0]
    # What the panel used to read: only the Graphs-filtered (Conditioning) rows.
    host._session_groups = host._session_groups_for_controls(host._facet_controls)
    assert set(host._session_groups) == {"M1 cond", "M2 cond"}

    p._panel_session_groups = lambda: W._panel_session_groups(p)
    assert W._build_session_group_map(p, {"s2": [], "s4": []}) == {"s2": "F", "s4": "M"}

    # Split and combine choices on the Graphs tab still carry over.
    host._facet_controls = {"Phase": FACET_COMBINE, "Sex": FACET_COMBINE}
    assert W._build_session_group_map(p, {"s2": [], "s4": []}) == {"s2": "All", "s4": "All"}


def test_hmm_fit_is_regrouped_in_place_by_its_own_group_by_row() -> None:
    """Changing the HMM grouping rewrites the group layer, never the fit."""
    from abel.ui.tabs.behavior_analytics_tab import (
        FACET_COMBINE, FACET_SPLIT, facet_session_labels,
    )

    p = _panel({})
    host = p._host
    factors = ["Phase", "Sex"]
    host._facet_controls = {"Phase": FACET_COMBINE, "Sex": FACET_SPLIT}
    host._session_groups_for_controls = lambda c: facet_session_labels(
        host._session_factors, factors, c
    )[0]
    host._split_factors_for_controls = lambda c: [f for f in factors if c.get(f) == FACET_SPLIT]
    host._ordered_group_list = lambda avail, _split=None: sorted(avail)
    for name in ("_hmm_group_controls", "_hmm_session_groups", "_hmm_group_map",
                 "_hmm_group_order", "_apply_hmm_groups"):
        setattr(p, name, (lambda n: lambda *a: getattr(W, n)(p, *a))(name))
    p._settings.n_permutations = 50
    fit = {"n_states": 2, "transition_matrix": [[0.9, 0.1], [0.2, 0.8]],
           "session_occupancy": {"s1": [0.9, 0.1], "s2": [0.6, 0.4],
                                 "s3": [0.3, 0.7], "s4": [0.2, 0.8]}}
    p._hmm_result = dict(fit)

    # Untouched, the row follows the Graphs tab's split (Sex).
    assert p._apply_hmm_groups() is True
    assert p._hmm_result["groups"] == ["F", "M"]
    assert p._apply_hmm_groups() is False, "same grouping is not recomputed"

    # The panel's own choice wins over Graphs, and can keep one level only.
    p._settings.hmm_group_controls = {"Phase": FACET_SPLIT, "Sex": "F"}
    assert p._apply_hmm_groups() is True
    assert p._hmm_result["groups"] == ["Conditioning", "Extinction"]
    assert p._hmm_result["session_groups"] == {"s1": "Conditioning", "s2": "Extinction"}
    assert p._hmm_result["group_occ_mean"]["Extinction"] == [0.6, 0.4]
    assert list(p._hmm_result["pval_occ"]) == ["('Conditioning', 'Extinction')"]
    for key, val in fit.items():
        assert p._hmm_result[key] == val, "the fit itself is untouched"
