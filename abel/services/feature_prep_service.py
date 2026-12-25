"""Shared, Qt-free preparation of the cacheable Active-Learning inputs.

The supervised pipeline needs three derived artefacts before any model can be
trained:

1. **frame-pose features** (parquet, per session): :class:`PoseProcessingService`
2. **frame-context features** (optical flow etc., only when video is enabled),
   :class:`ContextFeatureService`
3. **frame/segment representations** built from (1)+(2),
   :class:`BehaviorRepresentationService`

Historically all three were produced inside the Active Learning tab's pipeline,
so the first training run paid the full (often multi-minute) cost.  This service
extracts that work into one reusable place so it can be **pre-built during
feature extraction** (the Features tab) and merely *consumed* by Active Learning.

Everything here is content/config-cached: a session whose per-session parquet
already exists is skipped, and the representation build is keyed on a content +
config signature, so re-running is cheap and only genuinely-changed inputs (new
clips, changed window/stride) trigger a rebuild.

The module is intentionally free of any Qt dependency so it is unit-testable and
can run headless.  Progress is reported through the small :class:`PrepObserver`
protocol; the GUI binds it to a live timeline/ETA panel.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from abel.services.behavior_representation_service import (
    BehaviorRepresentationService,
    RepresentationConfig,
)
from abel.services.context_feature_service import (
    ContextFeatureConfig,
    ContextFeatureService,
)
from abel.services.pose_processing_service import PoseProcessingService
from abel.storage.file_store import atomic_write_parquet, read_json, write_json
from abel.utils.cancellation import (
    OperationCancelled,
    cancel_scope,
    cancellable,
    wait_if_paused,
)

logger = logging.getLogger("abel")

# Stage keys: shared with the UI timeline so labels/ETA line up across tabs.
STAGE_PREPROCESS = "preprocess"
STAGE_CONSOLIDATE = "consolidate"
STAGE_REPRESENTATIONS = "representations"


class PrepCancelledError(OperationCancelled):
    """Raised when a caller's cancel flag is set mid-prep."""


class PrepInputError(RuntimeError):
    """Raised up front when session inputs (pose/video files) are unreadable."""


class PrepObserver(Protocol):
    """Sink for structured progress.  All methods are optional no-ops."""

    def stage_start(self, key: str, label: str, total_units: int) -> None: ...
    def stage_advance(self, key: str, done_units: float, message: str) -> None: ...
    def stage_done(self, key: str) -> None: ...
    def stage_skip(self, key: str, message: str) -> None: ...
    def log(self, message: str) -> None: ...


class _NullObserver:
    def stage_start(self, key: str, label: str, total_units: int) -> None: ...
    def stage_advance(self, key: str, done_units: float, message: str) -> None: ...
    def stage_done(self, key: str) -> None: ...
    def stage_skip(self, key: str, message: str) -> None: ...
    def log(self, message: str) -> None: ...


@dataclass
class SessionJob:
    session_id: str
    subject_id: str
    pose_path: Path
    video_path: Path | None
    fps: float
    individuals: list[str] = field(default_factory=list)
    """Detected individuals in a multi-animal pose file.  Empty ⇒ legacy
    single-animal extraction path."""
    individual_subject_map: dict[str, str] = field(default_factory=dict)
    """Maps each individual to a real subject identity used as its ``animal_id``."""
    identity_corrections: list[dict] = field(default_factory=list)
    """Identity-swap corrections applied on load (see LinkedSession)."""
    subject_key: str | None = None
    """Frozen id token (``LinkedSession.subject_key``) written as ``animal_id``
    and into segment ids.  ``subject_id`` stays the current display name, used
    for ROI lookup.  Falls back to ``subject_id`` when unset."""


@dataclass
class PrepConfig:
    use_video_features: bool = False
    use_r3d_features: bool = True
    flow_temporal_stride: int = 10
    segment_window_frames: int = 60
    segment_stride_frames: int = 15
    excluded_feature_cols: frozenset[str] = frozenset()
    reuse_cached: bool = True
    advanced_roi_features: bool = True


@dataclass
class WorkerPlan:
    max_workers: int
    intra_session_workers: int
    source: str


@dataclass
class PrepResult:
    n_sessions_processed: int = 0
    n_sessions_reused: int = 0
    n_sessions_skipped: int = 0
    frame_pose_path: Path | None = None
    frame_context_path: Path | None = None
    n_frame_rows: int = 0
    n_segment_rows: int = 0
    gpu_warnings: list[str] = field(default_factory=list)
    short_pose_sessions: list[dict] = field(default_factory=list)
    """Sessions whose pose file is too short to give usable features.  One
    dict per session: ``session_id``, ``subject_id``, ``pose_path``,
    ``n_frames``, ``min_frames``, ``fps``."""
    timings: dict[str, float] = field(default_factory=dict)


def plan_session_workers(
    n_jobs: int,
    *,
    gpu_info: dict | None,
    cpu_count: int | None = None,
    env_workers: str | None = None,
) -> WorkerPlan:
    """Decide session/intra-session worker counts (pure, testable).

    Mirrors the Active Learning pipeline's GPU-aware policy: when GPU optical
    flow is active every session worker serializes on a single GPU lock, so
    spawning one-per-core is wasteful, we cap parallelism to what the hardware
    can actually sustain and spread the remaining cores across intra-session
    frame chunks.
    """
    n_jobs = max(1, int(n_jobs))
    cpu_cap = max(1, (cpu_count if cpu_count is not None else (os.cpu_count() or 1)) - 1)

    requested = 0
    if env_workers:
        try:
            requested = max(1, int(env_workers))
        except ValueError:
            requested = 0

    gpu_info = gpu_info or {}
    gpu_total_mb = float(gpu_info.get("total_mb", 0) or 0)
    gpu_name = gpu_info.get("name", "(none)")
    gpu_backend = gpu_info.get("backend", "cpu")
    uses_gpu_flow = gpu_backend in ("torch", "cv2_cuda")

    if not requested and uses_gpu_flow:
        if gpu_total_mb > 0:
            if gpu_total_mb <= 2048:
                cap = 1
            elif gpu_total_mb <= 4096:
                cap = 2
            elif gpu_total_mb <= 8192:
                cap = min(4, cpu_cap)
            elif gpu_total_mb <= 12288:
                cap = min(6, cpu_cap)
            else:
                cap = min(8, cpu_cap)
            source = f"GPU-adaptive ({gpu_name}, {gpu_total_mb:.0f} MB → {cap} session cap)"
        else:
            cap = min(2, cpu_cap)
            source = f"GPU-safe fallback ({gpu_name}, VRAM unknown → {cap} session cap)"
        max_workers = min(n_jobs, cap)
    elif requested:
        max_workers = min(n_jobs, requested)
        source = "environment override"
    else:
        max_workers = min(n_jobs, cpu_cap)
        source = f"auto (cpu_count-1={cpu_cap})"

    # Ceiling division so no core is left idle to rounding.
    intra = max(1, -(-cpu_cap // max(1, max_workers)))
    return WorkerPlan(max_workers=max_workers, intra_session_workers=intra, source=source)


class FeaturePrepService:
    """Build & cache pose/context/representation artefacts for a project."""

    def __init__(self) -> None:
        self._pose = PoseProcessingService()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def keypoint_aliases(project_root: Path) -> dict[str, str]:
        data = read_json(project_root / "config" / "keypoint_aliases.json", {})
        return {str(k): str(v) for k, v in data.items() if str(k) and str(v)}

    # ── Feature-cache invalidation ────────────────────────────────────
    # The per-session caches embed the inputs they were built from, so they go
    # stale when those inputs change and must be rebuilt, otherwise re-running
    # feature extraction silently reuses the old result:
    #   • pose features depend on the body-part rename map and the pose
    #     smoothing settings (Pose & Features tab).
    #   • context features additionally depend on the ROI config (target zones,
    #     subject crop, local-motion radius) and the flow stride.
    # We record a signature for each so a change to either is detected and only
    # the affected cache is rebuilt.
    # Bump when the pose feature *schema* (column names / formulas) changes so
    # existing caches are rebuilt into the new, cross-project-compatible format.
    #   v2: canonical (order-independent, sorted) pairwise-distance column names.
    #   v3: optional multi-animal interaction (social_*) columns.
    #   v4: social heading-alignment, directed radial-velocity-toward, and
    #       contact-state (in_contact + duration) columns.
    #   v5: spine_curvature on by default (single-animal extraction always uses
    #       the schema defaults, so every such project gains the column).
    #   v6: animals absent from the arena are no longer back-filled with a
    #       frozen copy of their entry pose, and the table gains the
    #       pose_present / partner_present bookkeeping columns.
    _POSE_SCHEMA_VERSION = "6"
    # Same, for context-feature *formulas* (values change, columns may not).
    #   v2: local surface-motion windows are a fixed size (edge-replicated), so
    #       MOG2 no longer resets to 100% foreground near the frame edge.
    #   v3: the local motion window follows a NaN (absent) position instead of
    #       the phantom back-filled one, so its values change wherever an
    #       animal was untracked.
    _CONTEXT_SCHEMA_VERSION = "3"

    @staticmethod
    def _hash(obj: object) -> str:
        payload = json.dumps(obj, sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    @classmethod
    def _alias_signature(cls, aliases: dict[str, str]) -> str:
        return cls._hash(aliases or {})

    @classmethod
    def _pose_signature(cls, project_root: Path, aliases: dict[str, str]) -> str:
        # Fold the social-feature toggle in so enabling/disabling interaction
        # features rebuilds the pose cache (the column set changes), while solo
        # single-animal projects keep the same signature regardless of the flag.
        social = False
        spine = False
        try:
            from abel.models.schemas import InvariantFeatureConfig  # noqa: PLC0415
            inv = InvariantFeatureConfig.load_from_project(project_root)
            social = bool(inv.enable_social_features)
            spine = bool(inv.enable_spine_curvature)
        except Exception:
            social = False
            spine = False
        # Spine curvature adds a column too, so toggling it must rebuild the
        # cache or old and new sessions would disagree on the schema.
        sig = {
            "v": cls._POSE_SCHEMA_VERSION,
            "aliases": aliases or {},
            "social": social,
            "spine": spine,
        }
        smoothing = cls._smoothing_signature(project_root)
        if smoothing:
            sig["smoothing"] = smoothing
            # With the ROI keypoint mask on, the zones decide which keypoints
            # survive, so redrawing them must rebuild the pose cache too.
            if smoothing.get("roi_keypoint_mask"):
                roi_path = project_root / "config" / "environment_rois.yaml"
                try:
                    sig["roi_mask_zones"] = roi_path.read_text(encoding="utf-8") if roi_path.exists() else ""
                except Exception:
                    sig["roi_mask_zones"] = ""
                scales = cls._roi_mm_scale_signature(project_root)
                if scales:
                    sig["roi_mm_scales"] = scales
        return cls._hash(sig)

    @staticmethod
    def _roi_mm_scale_signature(project_root: Path) -> dict:
        """Session pixel scales, when ROI sizes are given in millimeters.

        Such a zone's pixel size follows each session's calibration, so
        recalibrating a session changes its ROI without touching the ROI file.
        Empty for a project with pixel-sized zones, so its caches stay valid.
        """
        from abel.services.roi_service import ROIService, session_pixel_scales  # noqa: PLC0415

        try:
            if not ROIService().uses_mm_sizes(project_root):
                return {}
            return {
                sid: round(float(ppm), 6)
                for sid, ppm in sorted(session_pixel_scales(project_root).items())
            }
        except Exception:
            return {}

    @staticmethod
    def _smoothing_signature(project_root: Path) -> dict:
        """Pose smoothing settings that differ from the defaults.

        Only added to a signature when non-empty: every cache built before
        extraction honored these settings was built at the defaults, so those
        caches stay valid and only a real change triggers a rebuild.
        """
        from abel.models.schemas import PoseSmoothingSettings  # noqa: PLC0415
        from abel.utils.session_fps import reference_fps, session_fps_scales  # noqa: PLC0415

        settings = PoseSmoothingSettings.load_from_project(project_root)
        sig = settings.cache_signature()
        # The settings are durations, turned into frames at each session's fps.
        # Caches built while they were frame counts used the 30 fps frame
        # counts for every session, so they are stale only for a session whose
        # rate now gives different counts.  A 30 fps project adds nothing here.
        try:
            ref = reference_fps(project_root)
            rates = {ref, *(ref * scale for scale in session_fps_scales(project_root).values())}
            legacy = settings.frames_signature(None)
            by_fps = {
                f"{fps:g}": list(settings.frames_signature(fps))
                for fps in sorted(rates)
                if settings.frames_signature(fps) != legacy
            }
        except Exception:
            by_fps = {}
        if by_fps:
            sig["frames_by_fps"] = by_fps
        return sig

    @classmethod
    def _context_signature(
        cls, project_root: Path, aliases: dict[str, str], config: "PrepConfig",
    ) -> str:
        roi_path = project_root / "config" / "environment_rois.yaml"
        try:
            roi_blob = roi_path.read_text(encoding="utf-8") if roi_path.exists() else ""
        except Exception:
            roi_blob = ""
        sig = {
            "v": cls._CONTEXT_SCHEMA_VERSION,
            "aliases": aliases or {},
            "roi": roi_blob,
            "flow_temporal_stride": int(getattr(config, "flow_temporal_stride", 0) or 0),
            # Toggling advanced ROI features changes the context column set, so
            # it must invalidate the cache: otherwise enabling it would leave
            # the new columns missing until an unrelated ROI edit forced a rebuild.
            "advanced_roi": bool(getattr(config, "advanced_roi_features", True)),
        }
        # ROI occupancy and the local motion window follow the smoothed pose.
        smoothing = cls._smoothing_signature(project_root)
        if smoothing:
            sig["smoothing"] = smoothing
        scales = cls._roi_mm_scale_signature(project_root)
        if scales:
            sig["roi_mm_scales"] = scales
        return cls._hash(sig)

    @staticmethod
    def _alias_sig_path(project_root: Path) -> Path:
        return (
            project_root / "derived" / "pose_features"
            / ".keypoint_alias_signature.json"
        )

    @classmethod
    def _pose_changed(cls, project_root: Path, aliases: dict[str, str]) -> bool:
        """True when the cached pose features were built from a different rename map."""
        # Content check first: if the cached features still carry a body-part
        # name that the current aliases should have renamed, they were built
        # before the rename map was set and are stale: regardless of any
        # recorded signature.  This is the case where aliases were added after
        # the features were first extracted.
        if cls._pose_cache_has_unapplied_aliases(project_root, aliases):
            return True
        path = cls._alias_sig_path(project_root)
        if not path.exists():
            # No record of how the cache was built.  If a pose cache already
            # exists it predates schema tracking and may use the old feature
            # format (e.g. order-dependent distance names), so rebuild once to
            # guarantee a consistent, cross-project-compatible schema.  If there
            # is no cache yet, there's nothing to rebuild.
            return bool(cls.cached_pose_sessions(project_root))
        prev = read_json(path, {}) or {}
        # ``signature`` is the legacy (pose-only) key; it lacks the schema
        # version, so a legacy project's stored value won't match the current
        # signature and will (correctly) trigger a one-time rebuild.
        stored = prev.get("pose", prev.get("signature", ""))
        return str(stored) != cls._pose_signature(project_root, aliases)

    @classmethod
    def _pose_cache_has_unapplied_aliases(
        cls, project_root: Path, aliases: dict[str, str],
    ) -> bool:
        """True when ``frame_pose.parquet`` still contains a keypoint that the
        current alias map renames (i.e. the rename was never applied)."""
        if not aliases:
            return False
        fp = project_root / "derived" / "pose_features" / "frame_pose.parquet"
        if not fp.exists():
            return False
        try:
            import pyarrow.parquet as pq
            cols = set(pq.read_schema(fp).names)
        except Exception:
            return False
        suffix = "_velocity_x"
        kps = {c[: -len(suffix)] for c in cols if c.endswith(suffix)}
        from abel.services.pose_processing_service import normalize_bodypart_name
        norm_kps = {normalize_bodypart_name(k) for k in kps}
        for src, dst in aliases.items():
            ns, nd = normalize_bodypart_name(src), normalize_bodypart_name(dst)
            if ns != nd and ns in norm_kps:
                return True
        return False

    @classmethod
    def _context_changed(
        cls, project_root: Path, aliases: dict[str, str], config: "PrepConfig",
    ) -> bool:
        """True when cached context features were built from different ROIs,
        renames or context-formula version."""
        path = cls._alias_sig_path(project_root)
        prev = (read_json(path, {}) or {}) if path.exists() else {}
        if "context" not in prev:
            # No record of how the cache was built (no signature file, or a
            # legacy pose-only one).  Every such cache predates the current
            # context formulas, so rebuild it once if there is one.
            return bool(cls.cached_context_sessions(project_root))
        return str(prev.get("context", "")) != cls._context_signature(
            project_root, aliases, config
        )

    @classmethod
    def _write_signatures(
        cls, project_root: Path, aliases: dict[str, str], config: "PrepConfig",
    ) -> None:
        path = cls._alias_sig_path(project_root)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {
            "pose": cls._pose_signature(project_root, aliases),
            "context": cls._context_signature(project_root, aliases, config),
        })

    @classmethod
    def pose_cache_stale(cls, project_root: Path) -> bool:
        """True when cached pose features predate the current pose schema/settings."""
        return cls._pose_changed(project_root, cls.keypoint_aliases(project_root))

    @classmethod
    def record_pose_signature(cls, project_root: Path) -> None:
        """Mark the pose cache current, leaving the context signature untouched.

        For callers outside :meth:`prepare` (the Active Learning pipeline) that
        rebuild every session's pose features but not necessarily context.
        """
        path = cls._alias_sig_path(project_root)
        prev = (read_json(path, {}) or {}) if path.exists() else {}
        prev.pop("signature", None)
        prev["pose"] = cls._pose_signature(project_root, cls.keypoint_aliases(project_root))
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, prev)

    @classmethod
    def invalidate_caches(cls, project_root: Path) -> None:
        """Mark the feature caches stale so the next ``prepare`` rebuilds them.

        Called when body parts are renamed (which affects both pose and context
        features).  Writes sentinel signatures that can never equal a real one,
        forcing a full re-extraction without destroying any files up front.
        """
        path = cls._alias_sig_path(project_root)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {"pose": "stale", "context": "stale"})

    @classmethod
    def invalidate_sessions(cls, project_root: Path, session_ids: "list[str] | set[str]") -> dict:
        """Drop the cached features of specific sessions, leaving the rest alone.

        For fixing one session, a corrected identity swap, a re-exported pose
        file, where re-extracting the whole project would be hours of work for
        a few minutes of change.  Deletes that session's per-session pose and
        context parquet (which is exactly what marks it "needs extraction"), its
        kinematic window cache and its R3D embeddings, then drops the
        representation manifest.

        The manifest matters: the representation cache is keyed on the row count
        and columns of the monolithic feature files, and re-extracting a session
        changes neither, so without this the segment features would silently keep
        the values built from the old tracking.

        Returns ``{"sessions": n, "files": n}``.
        """
        derived = project_root / "derived"
        removed = 0
        sids = [str(s) for s in (session_ids or []) if str(s)]
        for sid in sids:
            candidates = [
                derived / "pose_features" / "sessions" / f"{sid}.parquet",
                derived / "context_features" / "sessions" / f"{sid}.parquet",
                derived / "pose_features" / f"{sid}.npz",
                derived / "pose_cache" / f"{sid}_frame_features.npz",
                derived / "pose_clean" / f"{sid}.parquet",
                derived / "r3d_features" / f"{sid}.parquet",
                derived / "rn18_features" / f"{sid}.parquet",
            ]
            for emb_dir in ("r3d_features", "rn18_features"):
                dense = derived / emb_dir / "dense_anchors"
                if dense.exists():
                    candidates.extend(dense.glob(f"{sid}__w*.parquet"))
                    candidates.extend(dense.glob(f"{sid}__w*.json"))
            for path in candidates:
                try:
                    if path.exists():
                        path.unlink()
                        removed += 1
                except OSError as exc:  # pragma: no cover - locked file
                    logger.warning("Could not remove %s: %s", path, exc)
        if sids:
            try:
                (derived / "representations" / "representations.manifest.json").unlink(
                    missing_ok=True
                )
            except OSError as exc:  # pragma: no cover - locked file
                logger.warning("Could not drop the representation manifest: %s", exc)
        return {"sessions": len(sids), "files": removed}

    @classmethod
    def invalidate_replaced_pose(cls, project_root: Path, session_ids: "list[str] | set[str]") -> dict:
        """Forget everything computed from sessions' old pose files.

        :meth:`invalidate_sessions` plus the feature *rows* copied out of those
        caches: the training set and the enrichment cache keep a row per
        labeled window, and a retrain before re-extraction would otherwise
        train on the old tracking.  The rows come back, rebuilt from the new
        file, the next time the training set is assembled.  Labels themselves
        are untouched.
        """
        import pandas as pd  # noqa: PLC0415

        sids = {str(s) for s in (session_ids or []) if str(s)}
        out = cls.invalidate_sessions(project_root, sids)
        out["rows"] = 0
        if not sids:
            return out
        rep = project_root / "derived" / "representations"
        for path in (
            project_root / "derived" / "training_sets" / "training_set.parquet",
            rep / "enriched_segments.parquet",
        ):
            if not path.exists():
                continue
            try:
                df = pd.read_parquet(path)
                if "session_id" in df.columns:
                    drop = df["session_id"].astype(str).isin(sids)
                elif "segment_id" in df.columns:
                    drop = df["segment_id"].astype(str).map(
                        lambda seg: any(f"_{sid}_" in seg for sid in sids)
                    )
                else:
                    continue
                if drop.any():
                    atomic_write_parquet(df.loc[~drop].reset_index(drop=True), path, index=False)
                    out["rows"] += int(drop.sum())
            except Exception as exc:  # pragma: no cover - locked/corrupt file
                logger.warning("Could not drop replaced-pose rows from %s: %s", path, exc)
        # Windows that yielded no features from the old file may from the new one.
        skip_path = rep / "enriched_segments_skipped.json"
        if skip_path.exists():
            blob = read_json(skip_path, {}) or {}
            ids = [str(s) for s in blob.get("segment_ids", [])]
            kept = [seg for seg in ids if not any(f"_{sid}_" in seg for sid in sids)]
            if len(kept) != len(ids):
                write_json(skip_path, {**blob, "segment_ids": kept})
        return out

    @classmethod
    def sessions_needing_extraction(
        cls, project_root: Path, session_ids: "list[str]", *, use_video_features: bool = True
    ) -> "list[str]":
        """Which of ``session_ids`` have no usable feature cache right now.

        Used to offer "re-extract just what changed" after a tracking fix.
        """
        pose_ok = cls.cached_pose_sessions(project_root)
        ctx_ok = cls.cached_context_sessions(project_root)
        stale_all = cls._pose_changed(project_root, cls.keypoint_aliases(project_root))
        out = []
        for sid in session_ids:
            sid = str(sid)
            if stale_all or sid not in pose_ok or (use_video_features and sid not in ctx_ok):
                out.append(sid)
        return out

    # Directories under ``derived/`` that hold *only* generated feature caches.
    # Deleting them forces the next ``prepare`` to rebuild every stage from the
    # source pose/video: the nuclear option when stale caches are being reused.
    _CACHE_DIRS = ("pose_features", "context_features", "representations")

    @classmethod
    def clear_feature_caches(cls, project_root: Path) -> dict[str, object]:
        """Delete all cached feature artefacts so the next run rebuilds from scratch.

        Removes the pose-feature (.npz kinematic windows, per-session and
        monolithic parquet, summaries, alias signature), context-feature, and
        representation caches.  Source pose/video files and project config are
        untouched.  Returns a summary dict with the directories removed, the
        number of files deleted, and total bytes freed.
        """
        import shutil  # noqa: PLC0415

        derived = project_root / "derived"
        removed: list[str] = []
        n_files = 0
        n_bytes = 0
        for name in cls._CACHE_DIRS:
            d = derived / name
            if not d.exists():
                continue
            for f in d.rglob("*"):
                if f.is_file():
                    n_files += 1
                    try:
                        n_bytes += f.stat().st_size
                    except OSError:
                        pass
            try:
                shutil.rmtree(d)
                removed.append(name)
            except OSError as exc:
                logger.warning("Failed to remove cache dir %s: %s", d, exc)
        return {"removed": removed, "n_files": n_files, "n_bytes": n_bytes}

    @staticmethod
    def _parquet_rows(path: Path) -> int:
        """Row count from the parquet footer only (no data read)."""
        if not path.exists():
            return 0
        try:
            import pyarrow.parquet as pq
            return int(pq.ParquetFile(path).metadata.num_rows)
        except Exception:
            try:
                import pandas as pd
                return int(len(pd.read_parquet(path, columns=[])))
            except Exception:
                return 0

    @classmethod
    def find_short_pose_sessions(
        cls, project_root: Path, jobs: "list[SessionJob]", config: "PrepConfig",
    ) -> list[dict]:
        """Sessions whose pose file is shorter than one second or one segment
        window.  Such a file extracts, but its windowed features (oscillation
        energy, rhythm frequency) are meaningless and it yields at most a
        window or two.  It is almost always a truncated or wrong pose file.
        """
        sessions_dir = project_root / "derived" / "pose_features" / "sessions"
        out: list[dict] = []
        for job in jobs:
            rows = cls._parquet_rows(sessions_dir / f"{job.session_id}.parquet")
            if rows <= 0:
                continue
            # The frame table holds one row per (frame, animal).
            n_frames = rows // max(1, len(job.individuals or []))
            fps = float(job.fps or 0.0)
            min_frames = max(int(round(fps)), int(config.segment_window_frames), 1)
            if n_frames < min_frames:
                out.append({
                    "session_id": str(job.session_id),
                    "subject_id": str(job.subject_id or ""),
                    "pose_path": str(job.pose_path),
                    "n_frames": int(n_frames),
                    "min_frames": int(min_frames),
                    "fps": fps,
                })
        return out

    @staticmethod
    def cached_pose_sessions(project_root: Path) -> set[str]:
        d = project_root / "derived" / "pose_features" / "sessions"
        return {f.stem for f in d.glob("*.parquet")} if d.exists() else set()

    @staticmethod
    def cached_context_sessions(project_root: Path) -> set[str]:
        d = project_root / "derived" / "context_features" / "sessions"
        return {f.stem for f in d.glob("*.parquet")} if d.exists() else set()

    @staticmethod
    def _preflight_inputs(jobs: list[SessionJob], config: PrepConfig) -> None:
        """Fail fast when a session's source files are gone.

        Extraction opens each pose/video file deep inside a worker thread, so a
        single missing file used to surface as an opaque mid-run crash after the
        other sessions had already been processed.  Videos in particular are the
        common casualty: projects registered against an external drive keep
        working until the cache is cleared, because pose features only ever read
        the (project-local) pose file.  Check everything before doing any work
        and report the whole list at once.
        """
        missing: list[str] = []
        for job in jobs:
            label = f"{job.subject_id or '?'} ({job.session_id})"
            if not job.pose_path or not Path(job.pose_path).exists():
                missing.append(f"  {label}: pose file not found, {job.pose_path}")
            if config.use_video_features:
                if not job.video_path:
                    missing.append(f"  {label}: no video linked (video context is ON)")
                elif not Path(job.video_path).exists():
                    missing.append(f"  {label}: video not found, {job.video_path}")
        if not missing:
            return
        raise PrepInputError(
            f"{len(missing)} session input file(s) are missing, so feature "
            f"preparation cannot run:\n" + "\n".join(missing) +
            "\n\nRe-link or restore these files (Data Import → session list), or "
            "deselect the affected sessions. If the videos live on an external "
            "drive, make sure it is connected."
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prepare(
        self,
        project_root: Path,
        jobs: list[SessionJob],
        config: PrepConfig,
        *,
        observer: PrepObserver | None = None,
        cancel_flag: list[bool] | None = None,
    ) -> PrepResult:
        """Ensure pose/context/representation caches exist for ``jobs``.

        Sessions whose per-session feature parquet already exists are skipped
        when ``config.reuse_cached`` is set.  Returns a :class:`PrepResult` with
        counts, output paths and per-stage timings.
        """
        obs: PrepObserver = observer or _NullObserver()
        result = PrepResult()
        aliases = self.keypoint_aliases(project_root)

        def _check_cancel() -> None:
            wait_if_paused(cancel_flag)
            if cancel_flag and cancel_flag[0]:
                raise PrepCancelledError("PREP_CANCELLED_BY_USER")

        # Lets the chunk worker processes follow a pause (see context_chunk_pool).
        _check_cancel.flag = cancel_flag  # type: ignore[attr-defined]

        # ── Decide which sessions actually need (re)building ──────────────
        # Pose features go stale when body parts are renamed; context features
        # additionally go stale when the ROI config changes.  Discard only the
        # cache whose inputs changed so an ROI edit doesn't force a (needless)
        # full pose re-extraction, and vice-versa.
        pose_changed = self._pose_changed(project_root, aliases)
        ctx_changed = self._context_changed(project_root, aliases, config)
        reuse = config.reuse_cached
        if reuse and pose_changed:
            obs.log(
                "Pose feature inputs changed (body-part renames, pose smoothing "
                "or an updated feature format): rebuilding pose features."
            )
        if reuse and ctx_changed:
            obs.log(
                "Context feature inputs changed (ROIs or pose smoothing): "
                "rebuilding context features."
            )
        if reuse and (pose_changed or ctx_changed):
            # The representation cache is keyed on row counts and columns, and
            # e.g. a smoothing change alters values without changing either, so
            # drop its manifest or the old segment features would be reused.
            try:
                (project_root / "derived" / "representations"
                 / "representations.manifest.json").unlink(missing_ok=True)
            except OSError as exc:  # pragma: no cover - locked file
                logger.warning("Could not drop the representation manifest: %s", exc)
        cached_pose = (
            self.cached_pose_sessions(project_root) if reuse and not pose_changed else set()
        )
        cached_ctx = (
            self.cached_context_sessions(project_root) if reuse and not ctx_changed else set()
        )

        pending: list[SessionJob] = []
        for job in jobs:
            sid = str(job.session_id)
            pose_ok = sid in cached_pose
            ctx_ok = (not config.use_video_features) or sid in cached_ctx
            if pose_ok and ctx_ok:
                result.n_sessions_reused += 1
            else:
                pending.append(job)

        # ── Stage 1: per-session pose (+ context) extraction ─────────────
        feat_label = "pose + context features" if config.use_video_features else "pose features"
        if pending:
            self._preflight_inputs(pending, config)
            obs.stage_start(STAGE_PREPROCESS, f"Extract {feat_label}", len(pending))
            t0 = time.monotonic()
            try:
                self._extract_sessions(
                    project_root, pending, config, aliases, obs, result, _check_cancel,
                    cached_pose=cached_pose, cached_ctx=cached_ctx,
                )
            finally:
                # Frees the chunk workers' GPU memory before the R3D stage.
                from abel.services import context_chunk_pool  # noqa: PLC0415

                context_chunk_pool.shutdown()
            result.timings["preprocess"] = time.monotonic() - t0
            obs.stage_done(STAGE_PREPROCESS)
        else:
            obs.stage_skip(STAGE_PREPROCESS, f"All {len(jobs)} session(s) already cached.")

        # Checked for every session in the run, cached ones included, so the
        # warning does not vanish on the second run.
        result.short_pose_sessions = self.find_short_pose_sessions(project_root, jobs, config)
        for item in result.short_pose_sessions:
            obs.log(
                f"⚠ {item['session_id']}: pose file has only {item['n_frames']} frame(s) "
                f"(needs at least {item['min_frames']}): {item['pose_path']}"
            )

        _check_cancel()

        # ── Stage 2: consolidate per-session parquet into monolithic ─────
        obs.stage_start(STAGE_CONSOLIDATE, "Consolidate feature caches", 1)
        t0 = time.monotonic()
        pose_mono = project_root / "derived" / "pose_features" / "frame_pose.parquet"
        ctx_mono = project_root / "derived" / "context_features" / "frame_context.parquet"
        # A merged file is rebuilt only when a per-session file (or the merged
        # file itself) changed since the last merge.  Rewriting it unchanged
        # cost time and, by bumping its timestamp, made every cache keyed on
        # that timestamp look stale.
        n_merged = int(self._consolidate_if_changed(
            pose_mono, PoseProcessingService.consolidate_session_files, project_root
        ))
        if config.use_video_features:
            n_merged += int(self._consolidate_if_changed(
                ctx_mono, ContextFeatureService.consolidate_session_files, project_root
            ))
        result.timings["consolidate"] = time.monotonic() - t0
        obs.stage_advance(
            STAGE_CONSOLIDATE, 1,
            "Feature caches consolidated." if n_merged
            else "Feature caches already up to date.",
        )
        obs.stage_done(STAGE_CONSOLIDATE)

        result.frame_pose_path = pose_mono
        # Only treat context as available when the monolithic file actually
        # exists: e.g. video was enabled but no selected session had a video.
        result.frame_context_path = (
            ctx_mono if (config.use_video_features and ctx_mono.exists()) else None
        )

        _check_cancel()

        # ── Stage 3: build (or reuse) frame/segment representations ───────
        obs.stage_start(STAGE_REPRESENTATIONS, "Build representations", 1)
        t0 = time.monotonic()
        repr_svc = BehaviorRepresentationService()
        # Build the full project-wide cache (session_ids=None).  ``ensure_only``
        # avoids re-reading the multi-GB cache just to hand back dataframes the
        # prep step does not need: we read row counts from the parquet footers.
        # Every progress message, and every R3D decode batch, is a cancel point.
        with cancel_scope(cancel_flag, PrepCancelledError):
            frame_df, segment_df = repr_svc.build(
                project_root=project_root,
                frame_pose_path=pose_mono,
                frame_context_path=result.frame_context_path,
                config=RepresentationConfig(
                    window_size_frames=int(config.segment_window_frames),
                    window_stride_frames=int(config.segment_stride_frames),
                    excluded_feature_cols=frozenset(config.excluded_feature_cols),
                    use_r3d_features=bool(config.use_r3d_features),
                ),
                session_ids=None,
                progress_cb=cancellable(lambda msg: obs.log(msg), cancel_flag, PrepCancelledError),
                ensure_only=True,
            )
        repr_dir = project_root / "derived" / "representations"
        result.n_frame_rows = (
            int(len(frame_df)) if len(frame_df)
            else self._parquet_rows(repr_dir / "frame_features.parquet")
        )
        result.n_segment_rows = (
            int(len(segment_df)) if len(segment_df)
            else self._parquet_rows(repr_dir / "segment_features.parquet")
        )
        result.timings["representations"] = time.monotonic() - t0
        obs.stage_advance(
            STAGE_REPRESENTATIONS, 1,
            f"Representations ready: {result.n_segment_rows} segment row(s).",
        )
        obs.stage_done(STAGE_REPRESENTATIONS)

        # Record the inputs these caches were built from so a later rename or
        # ROI edit is detected and triggers a targeted rebuild.
        self._write_signatures(project_root, aliases, config)

        return result

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    _CONSOLIDATE_STAMP = "consolidated.stamp.json"

    @staticmethod
    def _consolidation_state(mono_path: Path) -> dict[str, list[int]] | None:
        """Size and mtime of the merged file and of every per-session file."""
        try:
            files = [mono_path, *sorted((mono_path.parent / "sessions").glob("*.parquet"))]
            state: dict[str, list[int]] = {}
            for f in files:
                st = f.stat()
                state[f.name] = [int(st.st_size), int(st.st_mtime_ns)]
            return state
        except OSError:
            return None

    @classmethod
    def _consolidate_if_changed(
        cls, mono_path: Path, consolidate: Callable[[Path], Path | None], project_root: Path
    ) -> bool:
        """Merge the per-session files unless the merged file is already current.

        The merge is a pure function of the per-session files and the existing
        merged file, so when none of them changed since the last merge the
        result would be the same bytes.  Returns True when a merge ran.
        """
        stamp_path = mono_path.parent / cls._CONSOLIDATE_STAMP
        if mono_path.exists():
            try:
                recorded = json.loads(stamp_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                recorded = None
            if recorded and recorded == cls._consolidation_state(mono_path):
                return False
        consolidate(project_root)
        state = cls._consolidation_state(mono_path) if mono_path.exists() else None
        try:
            if state is None:
                stamp_path.unlink(missing_ok=True)
            else:
                stamp_path.write_text(json.dumps(state), encoding="utf-8")
        except OSError as exc:  # pragma: no cover - read-only project
            logger.debug("Could not record the consolidation stamp: %s", exc)
        return True

    # Starting the chunk worker processes costs roughly 15-20 s once per run
    # (each imports the app and opens a GPU context).  Below about a minute of
    # thread-path video work that start-up is not repaid.
    _CHUNK_PROCESS_MIN_FRAMES = 150_000

    @classmethod
    def _worth_chunk_processes(
        cls, jobs: list[SessionJob], config: PrepConfig, cached_ctx: set[str]
    ) -> bool:
        """True when the pending video work is long enough for worker processes."""
        if not config.use_video_features:
            return False
        total = 0
        try:
            import cv2  # noqa: PLC0415

            for job in jobs:
                if job.video_path is None or str(job.session_id) in cached_ctx:
                    continue
                cap = cv2.VideoCapture(str(job.video_path))
                try:
                    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                finally:
                    cap.release()
                # Multi-animal sessions make one pass over the video per animal.
                total += frames * max(1, len(job.individuals))
                if total >= cls._CHUNK_PROCESS_MIN_FRAMES:
                    return True
        except Exception as exc:  # pragma: no cover - probe is best-effort
            logger.debug("Chunk-process probe failed: %s", exc)
        return False

    def _extract_sessions(
        self,
        project_root: Path,
        jobs: list[SessionJob],
        config: PrepConfig,
        aliases: dict[str, str],
        obs: PrepObserver,
        result: PrepResult,
        check_cancel,
        *,
        cached_pose: set[str] | None = None,
        cached_ctx: set[str] | None = None,
    ) -> None:
        # A session lands here when *either* its pose or context cache is stale.
        # Skip the part that is still valid so e.g. an ROI-only change rebuilds
        # context without re-running the (unaffected) pose extraction.
        cached_pose = cached_pose or set()
        cached_ctx = cached_ctx or set()
        gpu_info: dict = {}
        try:
            from abel.utils.gpu_optical_flow import gpu_summary
            gpu_info = gpu_summary()
        except Exception as exc:  # pragma: no cover - probe is best-effort
            logger.warning("GPU summary probe failed: %s", exc)

        plan = plan_session_workers(
            len(jobs),
            gpu_info=gpu_info,
            env_workers=os.environ.get("ABEL_PREPROCESS_WORKERS", "").strip() or None,
        )
        obs.log(
            f"Preprocessing {len(jobs)} session(s): {plan.max_workers} session worker(s) "
            f"× {plan.intra_session_workers} chunk worker(s), {plan.source}."
        )

        warn_lock = threading.Lock()
        use_chunk_processes = self._worth_chunk_processes(jobs, config, cached_ctx)
        if use_chunk_processes:
            obs.log("Video features: frame chunks run in worker processes for this run.")

        # Project-level invariance/social toggles.  Loaded once here (not baked
        # into the per-frame default) so multi-animal jobs honor the social flag.
        # The single-animal path keeps its existing default-config behavior.
        from abel.models.schemas import InvariantFeatureConfig  # noqa: PLC0415
        invariant_cfg = InvariantFeatureConfig.load_from_project(project_root)

        def _collect_warning(msg: str) -> None:
            with warn_lock:
                result.gpu_warnings.append(msg)

        # Per-session fraction of video chunks finished, so a long session
        # advances the stage (and its ETA) chunk by chunk instead of sitting at
        # 0/N until the whole video is decoded.
        progress_lock = threading.Lock()
        chunk_fracs: dict[str, float] = {}
        sessions_done = [0]

        def _chunk_progress_for(sid: str):
            def _cb(chunks_done: int, chunks_total: int, msg: str) -> None:
                if chunks_done <= 0:
                    # A chunk *starting* is noise next to its completion, but
                    # one-off setup notes (drive / downsample) are worth showing.
                    if chunks_total == 1:
                        obs.log(f"  {sid}: {msg}")
                    return
                with progress_lock:
                    chunk_fracs[sid] = chunks_done / max(1, chunks_total)
                    done_units = sessions_done[0] + sum(chunk_fracs.values())
                obs.stage_advance(STAGE_PREPROCESS, done_units, f"  {sid}: context {msg}")
            return _cb

        def _process_one(job: SessionJob) -> str:
            check_cancel()
            sid = str(job.session_id)
            animal_key = job.subject_key or job.subject_id or sid
            # Per-individual animal_id mapping (used by BOTH pose and context so
            # their frame tables share join keys). Empty for single-animal jobs.
            animal_ids = {
                ind: (job.individual_subject_map.get(ind) or f"{animal_key}:{ind}")
                for ind in job.individuals
            } if job.individuals else {}
            if sid not in cached_pose:
                if job.individuals:
                    # Multi-animal: one row-set per individual (distinct animal_id),
                    # plus inter-animal social_* columns when enabled.
                    self._pose.extract_and_save_frame_pose_features_multi(
                        project_root=project_root,
                        pose_path=job.pose_path,
                        fps=job.fps,
                        session_id=job.session_id,
                        video_id=job.session_id,
                        individual_animal_ids=animal_ids,
                        invariant_config=invariant_cfg,
                        keypoint_aliases=aliases,
                        enable_social_features=invariant_cfg.enable_social_features,
                        identity_corrections=list(job.identity_corrections or []),
                    )
                else:
                    self._pose.extract_and_save_frame_pose_features(
                        project_root=project_root,
                        pose_path=job.pose_path,
                        fps=job.fps,
                        animal_id=animal_key,
                        session_id=job.session_id,
                        video_id=job.session_id,
                        keypoint_aliases=aliases,
                        roi_subject_id=job.subject_id,
                    )
            check_cancel()
            if (
                config.use_video_features
                and job.video_path is not None
                and sid not in cached_ctx
            ):
                ctx_cfg = ContextFeatureConfig(
                    flow_temporal_stride=int(config.flow_temporal_stride),
                    advanced_roi_features=bool(config.advanced_roi_features),
                )
                if job.individuals:
                    # Per-individual context so animal_id matches the pose table.
                    ContextFeatureService().compute_frame_context_multi(
                        project_root=project_root,
                        video_path=job.video_path,
                        pose_path=job.pose_path,
                        individual_animal_ids=animal_ids,
                        session_id=job.session_id,
                        roi_subject_id=job.subject_id,
                        config=ctx_cfg,
                        progress_cb=_chunk_progress_for(sid),
                        intra_session_workers=plan.intra_session_workers,
                        warning_cb=_collect_warning,
                        keypoint_aliases=aliases,
                        identity_corrections=list(job.identity_corrections or []),
                        cancel_check=check_cancel,
                        use_chunk_processes=use_chunk_processes,
                        fps=job.fps,
                    )
                else:
                    ContextFeatureService().compute_frame_context(
                        project_root=project_root,
                        video_path=job.video_path,
                        pose_path=job.pose_path,
                        animal_id=animal_key,
                        session_id=job.session_id,
                        roi_subject_id=job.subject_id,
                        config=ctx_cfg,
                        progress_cb=_chunk_progress_for(sid),
                        intra_session_workers=plan.intra_session_workers,
                        warning_cb=_collect_warning,
                        keypoint_aliases=aliases,
                        cancel_check=check_cancel,
                        use_chunk_processes=use_chunk_processes,
                        fps=job.fps,
                    )
            return str(job.session_id)

        done = 0
        with cf.ThreadPoolExecutor(max_workers=plan.max_workers) as executor:
            futures = {executor.submit(_process_one, job): job for job in jobs}
            try:
                for future in cf.as_completed(futures):
                    check_cancel()
                    sid = future.result()
                    done += 1
                    result.n_sessions_processed += 1
                    with progress_lock:
                        chunk_fracs.pop(sid, None)
                        sessions_done[0] = done
                        done_units = done + sum(chunk_fracs.values())
                    obs.stage_advance(
                        STAGE_PREPROCESS, done_units,
                        f"Processed session {done}/{len(jobs)}: {sid}.",
                    )
            except PrepCancelledError:
                for fut in futures:
                    fut.cancel()
                raise

        if result.gpu_warnings:
            n_oom = sum(1 for w in result.gpu_warnings if "OOM" in w)
            n_timeout = sum(1 for w in result.gpu_warnings if "timed out" in w)
            parts = []
            if n_oom:
                parts.append(f"{n_oom} GPU out-of-memory event(s), fell back to CPU")
            if n_timeout:
                parts.append(f"{n_timeout} GPU lock timeout(s), fell back to CPU")
            obs.log("⚠ " + ("; ".join(parts) or f"{len(result.gpu_warnings)} GPU issue(s)") +
                    ". Results are valid (CPU fallback) but slower than expected.")
