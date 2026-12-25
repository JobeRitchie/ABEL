"""The Relationships panel can leave chosen behaviors out of its analyses."""

from __future__ import annotations

from types import SimpleNamespace

from abel.services import behavioral_motif_service as bms
from abel.services.behavioral_motif_service import MotifSettings
from abel.ui.tabs.behavior_analytics_tab import _BehaviorMotifWidget as W


def _panel(excluded: list[str], filter_checked: set[str] | None = None) -> SimpleNamespace:
    behaviors = [
        SimpleNamespace(behavior_id="a", name="Rear"),
        SimpleNamespace(behavior_id="b", name="Groom"),
        SimpleNamespace(behavior_id="c", name="Dig"),
    ]
    checked = {"a", "b", "c"} if filter_checked is None else filter_checked
    host = SimpleNamespace(
        _behaviors=SimpleNamespace(behaviors=behaviors),
        _selected_behavior_ids=lambda: checked,
    )
    p = SimpleNamespace(
        _host=host, _settings=MotifSettings(excluded_behavior_ids=excluded),
    )
    p._available_behaviors = lambda: W._available_behaviors(p)
    p._excluded_behavior_ids = lambda: W._excluded_behavior_ids(p)
    return p


def test_nothing_excluded_uses_every_behavior() -> None:
    bids, names, mapping = W._get_behavior_ids_and_names(_panel([]))
    assert bids == ["a", "b", "c"]
    assert names == ["Rear", "Groom", "Dig"]
    assert mapping == {"a": "Rear", "b": "Groom", "c": "Dig"}


def test_excluded_behavior_is_left_out() -> None:
    bids, names, _ = W._get_behavior_ids_and_names(_panel(["b"]))
    assert bids == ["a", "c"]
    assert names == ["Rear", "Dig"]


def test_analytics_filter_still_applies_on_top() -> None:
    bids, _, _ = W._get_behavior_ids_and_names(_panel(["b"], filter_checked={"a", "b"}))
    assert bids == ["a"]


def test_exclusion_of_a_deleted_behavior_is_harmless() -> None:
    bids, _, _ = W._get_behavior_ids_and_names(_panel(["gone"]))
    assert bids == ["a", "b", "c"]


def test_exclusions_round_trip_through_settings_json(tmp_path) -> None:
    bms.save_motif_settings(tmp_path, MotifSettings(excluded_behavior_ids=["b"]))
    assert bms.load_motif_settings(tmp_path).excluded_behavior_ids == ["b"]


def test_excluding_a_behavior_changes_the_hmm_fingerprint() -> None:
    seqs = {"s1": [(0.0, 1.0, "a"), (1.0, 2.0, "c")]}
    s = MotifSettings()
    assert bms.hmm_input_fingerprint(seqs, ["a", "b", "c"], s) != (
        bms.hmm_input_fingerprint(seqs, ["a", "c"], s)
    )
