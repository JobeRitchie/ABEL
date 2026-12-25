"""Behavior definition CRUD with project YAML persistence."""

from __future__ import annotations

import logging
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from abel.core.constants import GLOBAL_CONFIG_DIR
from abel.models.schemas import BehaviorDefinition
from abel.storage.file_store import atomic_write_parquet, read_json, read_yaml, write_json, write_yaml


logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from abel.services.no_behavior_repair import NoBehaviorConflict

NO_BEHAVIOR_ID = "no_behavior"
NO_BEHAVIOR_NAME = "No Behavior"
NO_BEHAVIOR_SHORT_NAME = "none"

# Every downstream trainer/scorer decides "is this row a negative?" by
# normalizing the stored label and testing it against these tokens (see
# ``abel.services.behavior_representation_service.is_no_behavior_label``).  That
# makes both the reserved id *and* the reserved name part of the data format:
# renaming the built-in behavior, or adding a second one called "No Behavior",
# silently aliases a real behavior onto the universal negative class.  The
# guards below keep that identity unforgeable; the local copy of the token set
# avoids importing the pandas/numpy-heavy representation service here.
_NO_BEHAVIOR_NAME_TOKENS = frozenset({
    "no_behavior", "no_behaviour", "nobehavior", "nobehaviour",
})


def normalize_behavior_token(value: object) -> str:
    """Lower-case, punctuation-collapsed form of a behavior name/label."""
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


def is_no_behavior_name(value: object) -> bool:
    """True if *value* reads as the reserved universal-negative label."""
    return normalize_behavior_token(value) in _NO_BEHAVIOR_NAME_TOKENS


def split_co_occurring(review_label: object) -> list[str]:
    """The behavior ids a review label names.

    Co-occurring labels are stored pipe-joined on one animal-segment
    (``"allogroom|rear"``) because one animal really can do two things at once.
    Every consumer that asks "is this row a positive for behavior X?" has to
    look inside the pipe rather than compare the whole string, or a genuine
    positive is silently counted as a negative.
    """
    return [part.strip() for part in str(review_label or "").split("|") if part.strip()]


def label_names_behavior(review_label: object, behavior_id: str) -> bool:
    """True if *review_label* names *behavior_id*, pipe-joined or alone."""
    target = str(behavior_id or "").strip()
    return bool(target) and target in split_co_occurring(review_label)


class ReservedBehaviorError(ValueError):
    """Raised when an edit would repurpose the reserved ``No Behavior`` label."""


class DuplicateShortcutError(ValueError):
    """Raised when a keyboard shortcut is already assigned to another behavior."""


_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
)


def _looks_like_uuid(value: str) -> bool:
    return bool(_UUID_RE.match(str(value).strip()))


def behavior_label(behavior_id: str | None, name_map: dict[str, str] | None = None) -> str:
    """Resolve a behavior ID to text safe to show the user.

    Behavior IDs are UUIDs and must never surface in the interface. Callers that
    already hold a ``{behavior_id: name}`` map pass it as *name_map*; anything the
    map cannot resolve degrades to a labeled short prefix instead of the full
    opaque token, so distinct unknowns stay distinguishable in a plot or table.
    """
    bid = str(behavior_id or "").strip()
    if not bid:
        return "-"
    if name_map:
        name = str(name_map.get(bid, "") or "").strip()
        if name:
            return name
    if _looks_like_uuid(bid):
        return f"Unknown behavior ({bid[:8]})"
    return bid

# ---------------------------------------------------------------------------
# Behavior presets
# ---------------------------------------------------------------------------
# Presets are named starting sets of behavior definitions. The built-in ones are
# composed from a shared library so that a behavior common to several assays
# (rear/groom/walk) carries the same operational definition everywhere, labels
# stay comparable when a lab runs more than one assay. User-defined presets are
# saved to GLOBAL_CONFIG_DIR so they are available in every project.

USER_PRESETS_PATH = GLOBAL_CONFIG_DIR / "behavior_presets.yaml"

_BEHAVIOR_LIBRARY: dict[str, dict] = {
    "rear": {
        "name": "Rear", "short_name": "rear",
        "description": "Vertical exploratory posture.",
        "operational_definition": (
            "Animal raises its forebody so both forelimbs leave the substrate and the "
            "trunk approaches vertical, pivoting over the hindlimbs."
        ),
        "inclusion_criteria": "Both forelimbs off the floor; trunk elevated toward vertical; wall-supported rears included.",
        "exclusion_criteria": "Brief stumbles or head-lifts with forepaws still down; grooming in an upright crouch.",
        "min_duration_sec": 0.2, "color": "#7ED321", "keyboard_shortcut": "r", "review_priority": 2,
    },
    "groom": {
        "name": "Groom", "short_name": "groom",
        "description": "Self-directed grooming.",
        "operational_definition": (
            "Repetitive forepaw strokes directed at the face, head, or body, or licking/nibbling "
            "of the flank, tail, or genitals, typically from a stationary crouched posture."
        ),
        "inclusion_criteria": "Rhythmic forepaw-to-face strokes or sustained licking of own fur; body largely stationary.",
        "exclusion_criteria": "Single paw shake or wipe; hindlimb scratching; wet-dog shakes; grooming-like motion while walking.",
        "min_duration_sec": 0.5, "color": "#4A90E2", "keyboard_shortcut": "g", "review_priority": 1,
    },
    "walk": {
        "name": "Walk", "short_name": "walk",
        "description": "Ambulation across the arena.",
        "operational_definition": (
            "Coordinated stepping that translates the body forward, with the centroid moving "
            "continuously in a consistent heading."
        ),
        "inclusion_criteria": "Sustained forward translation of the centroid with stepping gait.",
        "exclusion_criteria": "In-place pivoting or head scanning; postural shifts; rearing; being displaced without stepping.",
        "min_duration_sec": 0.5, "color": "#F5A623", "keyboard_shortcut": "w", "review_priority": 3,
    },
    "head_dip": {
        "name": "Head Dip", "short_name": "hdip",
        "description": "Head dip over an arm edge (elevated plus maze).",
        "operational_definition": (
            "From an arm of the maze, the animal extends its head over the platform edge and "
            "lowers the nose below platform level, scanning the space beneath."
        ),
        "inclusion_criteria": "Nose crosses the platform edge and drops below platform level; shoulders remain on the arm.",
        "exclusion_criteria": "Nose past the edge without dropping below platform level; head lowered on the platform surface; slips or falls.",
        "min_duration_sec": 0.2, "color": "#50E3C2", "keyboard_shortcut": "h", "review_priority": 1,
    },
    "protected_head_dip": {
        "name": "Protected Head Dip", "short_name": "phdip",
        "description": "Head dip performed from the center or a closed arm.",
        "operational_definition": (
            "A head dip (nose over the edge and below platform level) performed while the body "
            "remains in the center square or a closed arm, i.e. from cover."
        ),
        "inclusion_criteria": "Head-dip criteria met with the trunk in the center platform or a closed arm.",
        "exclusion_criteria": "Dips with the trunk on an open arm (those are unprotected head dips).",
        "min_duration_sec": 0.2, "color": "#00838F", "keyboard_shortcut": "p", "review_priority": 1,
    },
    "stretch_attend": {
        "name": "Stretch Attend", "short_name": "sap",
        "description": "Stretch-attend posture: risk assessment.",
        "operational_definition": (
            "The animal elongates its body forward with the hindpaws planted, keeping the trunk "
            "low, then holds or withdraws without ambulating forward."
        ),
        "inclusion_criteria": "Body markedly elongated and flattened; forward head extension with stationary hindquarters.",
        "exclusion_criteria": "Stretching that continues into ambulation; ordinary sniffing without body elongation; grooming stretches.",
        "min_duration_sec": 0.3, "color": "#BD10E0", "keyboard_shortcut": "s", "review_priority": 1,
    },
    "freeze": {
        "name": "Freeze", "short_name": "freeze",
        "description": "Fear-related immobility.",
        "operational_definition": (
            "Complete absence of movement apart from respiration, held in a tense posture; "
            "all tracked keypoints stay below the movement threshold."
        ),
        "inclusion_criteria": "No locomotion, head, or limb movement for at least the minimum duration; respiration only.",
        "exclusion_criteria": "Brief pauses between bouts of locomotion; immobility while grooming, eating, or sleeping.",
        "min_duration_sec": 1.0, "color": "#9013FE", "keyboard_shortcut": "z", "review_priority": 1,
    },
    "dart": {
        "name": "Dart", "short_name": "dart",
        "description": "Darting: brief high-velocity forward burst.",
        "operational_definition": (
            "A short, abrupt forward acceleration well above the animal's ordinary locomotor "
            "speed, beginning and ending within roughly a second."
        ),
        "inclusion_criteria": "Sharp velocity spike from a slow or immobile state; brief, ballistic forward run.",
        "exclusion_criteria": "Steady ambulation at normal speed; jumps and escape climbing; startle without translation.",
        "min_duration_sec": 0.1, "color": "#D0021B", "keyboard_shortcut": "d", "review_priority": 1,
    },
    "approach": {
        "name": "Approach", "short_name": "appr",
        "description": "Directed approach to the food source.",
        "operational_definition": (
            "Oriented locomotion that reduces the distance to the food/novel stimulus, ending "
            "with the nose near it, without consumption beginning."
        ),
        "inclusion_criteria": "Head oriented toward the food source while distance decreases; terminates in proximity or investigation.",
        "exclusion_criteria": "Passing by without orientation; contact that begins feeding (score as Eat); retreat from the source.",
        "min_duration_sec": 0.3, "color": "#F8B500", "keyboard_shortcut": "a", "review_priority": 1,
    },
    "eat": {
        "name": "Eat", "short_name": "eat",
        "description": "Feeding on the pellet.",
        "operational_definition": (
            "The animal holds or contacts the food with mouth and/or forepaws and makes sustained "
            "biting/chewing movements."
        ),
        "inclusion_criteria": "Mouth on food with visible chewing or gnawing; pellet held in forepaws.",
        "exclusion_criteria": "Sniffing or touching the pellet without biting; carrying without chewing; grooming beside the food.",
        "min_duration_sec": 0.5, "color": "#C0392B", "keyboard_shortcut": "e", "review_priority": 1,
    },
    "explore": {
        "name": "Explore", "short_name": "expl",
        "description": "Locomotion and scanning of the arena.",
        "operational_definition": (
            "The animal moves through the arena or scans it with head and body movements, without rearing, grooming or freezing."
        ),
        "inclusion_criteria": "Walking, turning or head scanning with all four paws on the floor.",
        "exclusion_criteria": "Rearing; grooming; freezing; digging; contact with a scored object.",
        "min_duration_sec": 0.5, "color": "#F5A623", "keyboard_shortcut": "x", "review_priority": 3,
    },
    "supported_rear": {
        "name": "Supported Rear", "short_name": "srear",
        "description": "Rear with the forepaws on a wall.",
        "operational_definition": (
            "The animal raises its forebody with one or both forepaws braced against the arena wall."
        ),
        "inclusion_criteria": "Forepaws off the floor and at least one on the wall; trunk raised.",
        "exclusion_criteria": "Rears away from the wall with no forepaw contact (score as Unsupported Rear); sniffing the wall with forepaws down.",
        "min_duration_sec": 0.5, "color": "#7ED321", "keyboard_shortcut": "r", "review_priority": 2,
    },
    "unsupported_rear": {
        "name": "Unsupported Rear", "short_name": "urear",
        "description": "Free-standing rear away from the walls.",
        "operational_definition": (
            "The animal raises its forebody on its hindlimbs with both forepaws in the air and no contact with a wall."
        ),
        "inclusion_criteria": "Both forepaws off the floor and touching nothing; trunk raised toward vertical.",
        "exclusion_criteria": "Any forepaw contact with a wall (score as Supported Rear); upright grooming.",
        "min_duration_sec": 0.5, "color": "#417505", "keyboard_shortcut": "u", "review_priority": 1,
    },
    "rear_wall": {
        "name": "Rear Wall", "short_name": "rwall",
        "description": "Rear against a chamber wall.",
        "operational_definition": (
            "The animal raises its forebody with the forepaws on a chamber wall, away from the cups."
        ),
        "inclusion_criteria": "Forepaws off the floor and on a wall; trunk raised.",
        "exclusion_criteria": "Forepaws on a cup (score as Climb); sniffing a cup.",
        "min_duration_sec": 0.5, "color": "#7ED321", "keyboard_shortcut": "r", "review_priority": 2,
    },
    "escape_jump": {
        "name": "Escape Jump", "short_name": "ejump",
        "description": "Jump directed at the top of the arena wall.",
        "operational_definition": (
            "The animal launches upward with all four paws off the floor, usually at a wall or corner, as if to leave the arena."
        ),
        "inclusion_criteria": "All four paws leave the floor in a vertical leap.",
        "exclusion_criteria": "Rearing with hindpaws down; startle hops with no upward launch.",
        "min_duration_sec": 0.5, "color": "#D0021B", "keyboard_shortcut": "j", "review_priority": 1,
    },
    "protected_stretch_attend": {
        "name": "Protected Stretch Attend", "short_name": "psap",
        "description": "Stretch-attend posture from the center or a closed arm.",
        "operational_definition": (
            "A stretch-attend posture (body elongated and low, hindpaws planted) held while the hindquarters remain in the center square or a closed arm."
        ),
        "inclusion_criteria": "Stretch-attend criteria met with the hindquarters in the center platform or a closed arm.",
        "exclusion_criteria": "Stretch attends with the hindquarters on an open arm.",
        "min_duration_sec": 0.3, "color": "#7B1FA2", "keyboard_shortcut": "t", "review_priority": 1,
    },
    "shocked": {
        "name": "Shocked", "short_name": "shock",
        "description": "Response during footshock.",
        "operational_definition": (
            "The burst of running, jumping or flinching that occurs while the footshock is delivered."
        ),
        "inclusion_criteria": "Vigorous movement that starts with shock onset and ends shortly after shock offset.",
        "exclusion_criteria": "Darting or running outside the shock period.",
        "min_duration_sec": 0.5, "color": "#FF6F00", "keyboard_shortcut": "k", "review_priority": 1,
    },
    "sniff": {
        "name": "Sniff", "short_name": "sniff",
        "description": "Sniffing the food or stimulus.",
        "operational_definition": (
            "The nose is directed at and close to the food or stimulus, with visible sniffing, without biting."
        ),
        "inclusion_criteria": "Nose within about a head length of the food or stimulus and pointed at it.",
        "exclusion_criteria": "Biting or chewing (score as Eat); sniffing the floor or walls away from the stimulus.",
        "min_duration_sec": 0.5, "color": "#00ACC1", "keyboard_shortcut": "s", "review_priority": 1,
    },
    "approach_familiar": {
        "name": "Approach Familiar", "short_name": "appf",
        "description": "Directed approach to the familiar object.",
        "operational_definition": (
            "Oriented locomotion that reduces the distance to the familiar object and ends near it."
        ),
        "inclusion_criteria": "Head pointed at the familiar object while the distance to it falls.",
        "exclusion_criteria": "Passing the object without orienting to it; sniffing once at the object (score as Sniff Familiar).",
        "min_duration_sec": 0.5, "color": "#F8B500", "keyboard_shortcut": "a", "review_priority": 1,
    },
    "approach_novel": {
        "name": "Approach Novel", "short_name": "appn",
        "description": "Directed approach to the novel object.",
        "operational_definition": (
            "Oriented locomotion that reduces the distance to the novel object and ends near it."
        ),
        "inclusion_criteria": "Head pointed at the novel object while the distance to it falls.",
        "exclusion_criteria": "Passing the object without orienting to it; sniffing once at the object (score as Sniff Novel).",
        "min_duration_sec": 0.5, "color": "#FF7043", "keyboard_shortcut": "q", "review_priority": 1,
    },
    "sniff_familiar": {
        "name": "Sniff Familiar", "short_name": "snf",
        "description": "Investigation of the familiar object.",
        "operational_definition": (
            "The nose is directed at the familiar object and within about a head length of it."
        ),
        "inclusion_criteria": "Nose pointed at and close to the familiar object, with or without contact.",
        "exclusion_criteria": "Sitting or climbing on the object without the nose directed at it; rearing against it while looking elsewhere.",
        "min_duration_sec": 0.5, "color": "#00ACC1", "keyboard_shortcut": "f", "review_priority": 1,
    },
    "sniff_novel": {
        "name": "Sniff Novel", "short_name": "snn",
        "description": "Investigation of the novel object.",
        "operational_definition": (
            "The nose is directed at the novel object and within about a head length of it."
        ),
        "inclusion_criteria": "Nose pointed at and close to the novel object, with or without contact.",
        "exclusion_criteria": "Sitting or climbing on the object without the nose directed at it; rearing against it while looking elsewhere.",
        "min_duration_sec": 0.5, "color": "#EC407A", "keyboard_shortcut": "n", "review_priority": 1,
    },
    "sniff_left_cup": {
        "name": "Sniff Left Cup", "short_name": "snl",
        "description": "Investigation of the left cup.",
        "operational_definition": (
            "The nose is directed at the left cup and within about a head length of it, with all paws off the cup."
        ),
        "inclusion_criteria": "Nose pointed at and close to the left cup.",
        "exclusion_criteria": "Paws on the cup (score as Climb Left Cup); passing the cup without orienting to it.",
        "min_duration_sec": 0.5, "color": "#00ACC1", "keyboard_shortcut": "a", "review_priority": 1,
    },
    "sniff_right_cup": {
        "name": "Sniff Right Cup", "short_name": "snr",
        "description": "Investigation of the right cup.",
        "operational_definition": (
            "The nose is directed at the right cup and within about a head length of it, with all paws off the cup."
        ),
        "inclusion_criteria": "Nose pointed at and close to the right cup.",
        "exclusion_criteria": "Paws on the cup (score as Climb Right Cup); passing the cup without orienting to it.",
        "min_duration_sec": 0.5, "color": "#EC407A", "keyboard_shortcut": "d", "review_priority": 1,
    },
    "climb_left_cup": {
        "name": "Climb Left Cup", "short_name": "cll",
        "description": "Climbing on the left cup.",
        "operational_definition": (
            "The animal has two or more paws on the left cup or is on top of it."
        ),
        "inclusion_criteria": "At least two paws on the left cup.",
        "exclusion_criteria": "Sniffing the cup with all paws on the floor.",
        "min_duration_sec": 0.5, "color": "#1565C0", "keyboard_shortcut": "q", "review_priority": 1,
    },
    "climb_right_cup": {
        "name": "Climb Right Cup", "short_name": "clr",
        "description": "Climbing on the right cup.",
        "operational_definition": (
            "The animal has two or more paws on the right cup or is on top of it."
        ),
        "inclusion_criteria": "At least two paws on the right cup.",
        "exclusion_criteria": "Sniffing the cup with all paws on the floor.",
        "min_duration_sec": 0.5, "color": "#AD1457", "keyboard_shortcut": "e", "review_priority": 1,
    },
    "allogroom": {
        "name": "Allogroom", "short_name": "allo",
        "description": "Grooming of the other animal.",
        "operational_definition": (
            "The animal licks or nibbles the fur of the other animal, usually at the head, neck or back."
        ),
        "inclusion_criteria": "Mouth on the other animal's fur with rhythmic licking or nibbling.",
        "exclusion_criteria": "Sniffing without licking; self-grooming; biting attacks.",
        "min_duration_sec": 0.5, "color": "#4DD0E1", "keyboard_shortcut": "l", "review_priority": 1,
    },
    "chase": {
        "name": "Chase", "short_name": "chase",
        "description": "Pursuit of the other animal.",
        "operational_definition": (
            "The animal runs after the other animal while it moves away, keeping a short following distance."
        ),
        "inclusion_criteria": "Both animals moving, with this animal following the other's path at speed.",
        "exclusion_criteria": "Following at a walk with sniffing; both animals running with no leader.",
        "min_duration_sec": 0.5, "color": "#E65100", "keyboard_shortcut": "c", "review_priority": 1,
    },
    "sniff_nose": {
        "name": "Sniff Nose", "short_name": "snose",
        "description": "Nose-to-nose or facial investigation.",
        "operational_definition": (
            "The nose is directed at and close to the other animal's nose, face or head."
        ),
        "inclusion_criteria": "Nose within about a head length of the other animal's head.",
        "exclusion_criteria": "Sniffing the trunk or the anogenital region; allogrooming.",
        "min_duration_sec": 0.5, "color": "#00ACC1", "keyboard_shortcut": "n", "review_priority": 1,
    },
    "sniff_body": {
        "name": "Sniff Body", "short_name": "sbody",
        "description": "Investigation of the other animal's trunk.",
        "operational_definition": (
            "The nose is directed at and close to the other animal's flank, back or belly."
        ),
        "inclusion_criteria": "Nose within about a head length of the other animal's trunk.",
        "exclusion_criteria": "Sniffing the head or the anogenital region; allogrooming.",
        "min_duration_sec": 0.5, "color": "#26A69A", "keyboard_shortcut": "b", "review_priority": 1,
    },
    "sniff_anogenital": {
        "name": "Sniff Anogenital", "short_name": "sano",
        "description": "Investigation of the other animal's anogenital region.",
        "operational_definition": (
            "The nose is directed at and close to the other animal's tail base or anogenital region."
        ),
        "inclusion_criteria": "Nose within about a head length of the other animal's tail base.",
        "exclusion_criteria": "Sniffing the head or trunk; following from a distance.",
        "min_duration_sec": 0.5, "color": "#5C6BC0", "keyboard_shortcut": "v", "review_priority": 1,
    },
    "attack": {
        "name": "Attack", "short_name": "attack",
        "description": "Biting attack on the other animal.",
        "operational_definition": (
            "A fast lunge at the other animal with biting, often followed by tumbling or wrestling."
        ),
        "inclusion_criteria": "Lunge with bite or bite attempt; wrestling that follows a bite.",
        "exclusion_criteria": "Chasing without contact; upright boxing without a bite; allogrooming.",
        "min_duration_sec": 0.5, "color": "#B71C1C", "keyboard_shortcut": "k", "review_priority": 1,
    },
    "boxing": {
        "name": "Boxing", "short_name": "box",
        "description": "Upright mutual sparring.",
        "operational_definition": (
            "Both animals stand upright on their hindlimbs facing each other and push or strike with the forepaws."
        ),
        "inclusion_criteria": "Both animals upright and facing, with forepaw contact.",
        "exclusion_criteria": "One animal rearing alone; biting attacks.",
        "min_duration_sec": 0.5, "color": "#8E24AA", "keyboard_shortcut": "x", "review_priority": 1,
    },
    "escape": {
        "name": "Escape", "short_name": "esc",
        "description": "Attempt to leave the cage.",
        "operational_definition": (
            "The animal jumps or climbs at the cage wall or lid as if to leave the cage."
        ),
        "inclusion_criteria": "Jumping at the wall or lid; climbing the cage wall.",
        "exclusion_criteria": "Rearing against the wall; running from the other animal along the floor (score as Flee).",
        "min_duration_sec": 0.5, "color": "#FF8F00", "keyboard_shortcut": "j", "review_priority": 1,
    },
    "dig": {
        "name": "Dig", "short_name": "dig",
        "description": "Digging in the bedding.",
        "operational_definition": (
            "The animal moves bedding with rapid alternating forepaw strokes, or kicks it back with the hindpaws."
        ),
        "inclusion_criteria": "Repeated forepaw or hindpaw strokes that move bedding.",
        "exclusion_criteria": "Walking over bedding; sniffing the bedding with no paw strokes.",
        "min_duration_sec": 0.5, "color": "#8B572A", "keyboard_shortcut": "i", "review_priority": 1,
    },
    "social_approach": {
        "name": "Approach", "short_name": "appr",
        "description": "Directed approach to the other animal.",
        "operational_definition": (
            "Oriented locomotion that reduces the distance to the other animal and ends near it."
        ),
        "inclusion_criteria": "Head pointed at the other animal while the distance to it falls.",
        "exclusion_criteria": "Chasing a fleeing animal; passing by without orienting.",
        "min_duration_sec": 0.5, "color": "#F8B500", "keyboard_shortcut": "a", "review_priority": 1,
    },
    "flee": {
        "name": "Flee", "short_name": "flee",
        "description": "Rapid retreat from the other animal.",
        "operational_definition": (
            "The animal runs away from the other animal, usually right after contact or an attack."
        ),
        "inclusion_criteria": "Fast locomotion that increases the distance to the other animal.",
        "exclusion_criteria": "Walking away at ordinary speed; jumping at the cage wall or lid (score as Escape).",
        "min_duration_sec": 0.5, "color": "#FBC02D", "keyboard_shortcut": "f", "review_priority": 1,
    },
    "sniff_tmt": {
        "name": "Sniff TMT", "short_name": "stmt",
        "description": "Investigation of the odor source.",
        "operational_definition": (
            "The nose is directed at and close to the TMT odor source."
        ),
        "inclusion_criteria": "Nose pointed at and within about a head length of the odor source.",
        "exclusion_criteria": "Passing the source without orienting to it; freezing near it.",
        "min_duration_sec": 0.5, "color": "#00ACC1", "keyboard_shortcut": "s", "review_priority": 1,
    },
    "wet_dog_shake": {
        "name": "Wet Dog Shake", "short_name": "wds",
        "description": "Rapid rotational shake of the head and trunk.",
        "operational_definition": (
            "A brief, fast side-to-side rotation of the head, neck and trunk, as a wet dog shakes."
        ),
        "inclusion_criteria": "Whole-trunk rotational shake lasting a fraction of a second.",
        "exclusion_criteria": "Head shakes without trunk rotation; grooming strokes; scratching.",
        "min_duration_sec": 0.1, "color": "#3949AB", "keyboard_shortcut": "o", "review_priority": 1,
    },
    "lick_paw": {
        "name": "Lick Paw", "short_name": "lick",
        "description": "Licking of the stimulated paw.",
        "operational_definition": (
            "The animal brings the stimulated paw to its mouth and licks or bites it."
        ),
        "inclusion_criteria": "Mouth in contact with the stimulated paw.",
        "exclusion_criteria": "Face grooming with the forepaws; licking of other body parts.",
        "min_duration_sec": 0.5, "color": "#00ACC1", "keyboard_shortcut": "l", "review_priority": 1,
    },
    "paw_flick": {
        "name": "Paw Flick", "short_name": "flick",
        "description": "Fast withdrawal of the paw.",
        "operational_definition": (
            "A single rapid lift or flick of the stimulated paw away from the surface or stimulus."
        ),
        "inclusion_criteria": "Abrupt withdrawal of the paw, returning within about a second.",
        "exclusion_criteria": "Lifting the paw to step; repeated shaking (score as Paw Shake).",
        "min_duration_sec": 0.1, "color": "#F5A623", "keyboard_shortcut": "f", "review_priority": 1,
    },
    "paw_guarding": {
        "name": "Paw Guarding", "short_name": "guard",
        "description": "Holding the paw off the surface.",
        "operational_definition": (
            "The animal holds the stimulated paw raised or tucked against the body, bearing no weight on it."
        ),
        "inclusion_criteria": "Paw kept off the surface while the animal is otherwise still or moving on three limbs.",
        "exclusion_criteria": "The swing phase of a normal step; licking the paw.",
        "min_duration_sec": 0.5, "color": "#7B1FA2", "keyboard_shortcut": "u", "review_priority": 1,
    },
    "jump": {
        "name": "Jump", "short_name": "jump",
        "description": "Jump with all paws off the surface.",
        "operational_definition": (
            "The animal launches off the surface with all four paws in the air."
        ),
        "inclusion_criteria": "All four paws leave the surface.",
        "exclusion_criteria": "Rearing with the hindpaws down; a single paw flick.",
        "min_duration_sec": 0.1, "color": "#D0021B", "keyboard_shortcut": "j", "review_priority": 1,
    },
    "shudder": {
        "name": "Shudder", "short_name": "shud",
        "description": "Brief whole-body tremor.",
        "operational_definition": (
            "A short, fast tremor of the trunk without the rotation of a wet dog shake."
        ),
        "inclusion_criteria": "Visible whole-body tremor lasting a fraction of a second.",
        "exclusion_criteria": "Rotational wet dog shakes; tremor limited to one paw.",
        "min_duration_sec": 0.1, "color": "#3949AB", "keyboard_shortcut": "d", "review_priority": 1,
    },
    "stimulus_hand": {
        "name": "Stimulus (hand in frame)", "short_name": "stim",
        "description": "The experimenter's hand or stimulus is in view.",
        "operational_definition": (
            "The experimenter's hand or the stimulus applicator is visible in the frame."
        ),
        "inclusion_criteria": "Any part of the hand or applicator in the frame.",
        "exclusion_criteria": "Shadows or reflections with no hand in the frame.",
        "min_duration_sec": 0.1, "color": "#9E9E9E", "keyboard_shortcut": "h", "review_priority": 3,
    },
    "paw_shake": {
        "name": "Paw Shake", "short_name": "pshake",
        "description": "Repeated shaking of the paw.",
        "operational_definition": (
            "The animal shakes the stimulated paw in the air several times in quick succession."
        ),
        "inclusion_criteria": "Two or more rapid shakes of the raised paw.",
        "exclusion_criteria": "A single withdrawal (score as Paw Flick); tremor with the paw resting on the surface.",
        "min_duration_sec": 0.1, "color": "#FF7043", "keyboard_shortcut": "s", "review_priority": 1,
    },
    "front_paw_tremor": {
        "name": "Front Paw Tremor", "short_name": "fpt",
        "description": "Fine tremor of the forepaws.",
        "operational_definition": (
            "Fast, low-amplitude trembling of one or both forepaws, in the air or resting on the surface."
        ),
        "inclusion_criteria": "Visible fine oscillation of a forepaw.",
        "exclusion_criteria": "Grooming strokes; deliberate paw shakes.",
        "min_duration_sec": 0.1, "color": "#8D6E63", "keyboard_shortcut": "t", "review_priority": 1,
    },
    "ambulate": {
        "name": "Ambulate", "short_name": "amb",
        "description": "Ambulation across the arena.",
        "operational_definition": (
            "Coordinated stepping that moves the body across the arena."
        ),
        "inclusion_criteria": "Sustained translation of the centroid with a stepping gait.",
        "exclusion_criteria": "Turning in place; rearing; darting at high speed.",
        "min_duration_sec": 0.5, "color": "#F5A623", "keyboard_shortcut": "w", "review_priority": 3,
    },
    "scruffed": {
        "name": "Scruffed", "short_name": "scruff",
        "description": "The animal is held by the scruff.",
        "operational_definition": (
            "The experimenter holds the animal by the skin of the neck, from the grip to the release."
        ),
        "inclusion_criteria": "Hand closed on the scruff with the animal restrained or lifted.",
        "exclusion_criteria": "The hand in the frame without a grip; tail pinch.",
        "min_duration_sec": 0.1, "color": "#6D4C41", "keyboard_shortcut": "c", "review_priority": 1,
    },
    "pinched": {
        "name": "Pinched", "short_name": "pinch",
        "description": "The tail pinch is applied.",
        "operational_definition": (
            "The pinch is on the animal's tail, from application to release."
        ),
        "inclusion_criteria": "The pinch device or fingers closed on the tail.",
        "exclusion_criteria": "The hand in the frame without tail contact; scruffing.",
        "min_duration_sec": 0.1, "color": "#C62828", "keyboard_shortcut": "p", "review_priority": 1,
    },
    "struggle": {
        "name": "Struggle", "short_name": "strug",
        "description": "Vigorous movement against restraint.",
        "operational_definition": (
            "Twisting, kicking or pulling of the trunk and limbs while the animal is held or pinched."
        ),
        "inclusion_criteria": "Forceful trunk or limb movement during restraint.",
        "exclusion_criteria": "Hanging still while held; running after release.",
        "min_duration_sec": 0.1, "color": "#EF6C00", "keyboard_shortcut": "s", "review_priority": 1,
    },
    "escape_attempt": {
        "name": "Escape Attempt", "short_name": "eatt",
        "description": "Attempt to leave the arena.",
        "operational_definition": (
            "The animal jumps or climbs at the arena wall as if to leave the arena."
        ),
        "inclusion_criteria": "Jumping at the wall; climbing with the hindpaws off the floor.",
        "exclusion_criteria": "Rearing against the wall with the hindpaws down.",
        "min_duration_sec": 0.1, "color": "#FF8F00", "keyboard_shortcut": "e", "review_priority": 1,
    },
    "splash": {
        "name": "Splash", "short_name": "splash",
        "description": "The splash is delivered.",
        "operational_definition": (
            "The moment the liquid is sprayed onto the animal's coat."
        ),
        "inclusion_criteria": "The spray visible on or reaching the animal.",
        "exclusion_criteria": "Grooming that follows the splash (score as Groom).",
        "min_duration_sec": 0.1, "color": "#0288D1", "keyboard_shortcut": "l", "review_priority": 1,
    },
}

_BUILTIN_PRESETS: dict[str, list[str]] = {
    "Standard Rodent": ["rear", "groom", "walk"],
    "Open Field": [
        "walk", "supported_rear", "unsupported_rear", "groom", "freeze", "escape_jump",
    ],
    "Elevated Plus Maze": [
        "rear", "groom", "walk", "head_dip", "protected_head_dip", "stretch_attend",
        "protected_stretch_attend", "freeze",
    ],
    "Fear Conditioning": ["rear", "groom", "walk", "freeze", "shocked", "dart"],
    "Novelty Suppressed Feeding": [
        "rear", "groom", "walk", "approach", "sniff", "eat", "freeze",
    ],
    "Novel Object Recognition": [
        "approach_familiar", "approach_novel", "sniff_familiar", "sniff_novel",
        "rear", "groom", "explore",
    ],
    "Three-Chamber Social": [
        "sniff_left_cup", "sniff_right_cup", "climb_left_cup", "climb_right_cup",
        "groom", "rear_wall",
    ],
    "Social Interaction": [
        "allogroom", "groom", "chase", "sniff_nose", "sniff_body", "sniff_anogenital",
        "attack", "rear", "boxing", "escape", "dig", "social_approach", "flee", "freeze",
    ],
    "Predator Odor (TMT)": [
        "rear", "groom", "dig", "freeze", "sniff_tmt", "explore", "wet_dog_shake",
    ],
    "Home Cage": ["rear", "groom", "dig", "wet_dog_shake"],
    "Paw Nociception": [
        "rear", "lick_paw", "paw_flick", "paw_guarding", "groom", "jump", "shudder",
        "stimulus_hand", "paw_shake", "front_paw_tremor",
    ],
    "Scruff, Pinch and Splash": [
        "rear", "dig", "groom", "dart", "ambulate", "freeze", "wet_dog_shake",
        "scruffed", "pinched", "struggle", "escape_attempt", "splash",
    ],
}


def builtin_preset_definitions(preset_name: str) -> list[dict]:
    """Return the behavior definition dicts for a built-in preset."""
    keys = _BUILTIN_PRESETS.get(preset_name, [])
    return [dict(_BEHAVIOR_LIBRARY[k]) for k in keys]


class BehaviorService:
    """CRUD service for behavior definitions, persisted to project config YAML."""

    def __init__(self) -> None:
        self._behaviors: list[BehaviorDefinition] = []
        self._project_root: Path | None = None

    # ------------------------------------------------------------------
    # Project binding
    # ------------------------------------------------------------------

    def set_project(self, project_root: Path) -> None:
        self._project_root = project_root
        self._load()

    @property
    def project_root(self) -> Path | None:
        return self._project_root

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def behaviors(self) -> list[BehaviorDefinition]:
        return list(self._behaviors)

    # ------------------------------------------------------------------
    # Multi-animal structured labels
    # ------------------------------------------------------------------

    def get(self, behavior_id: str) -> "BehaviorDefinition | None":
        """Return the behavior definition for ``behavior_id``, or ``None``."""
        bid = str(behavior_id or "")
        return next((b for b in self._behaviors if str(b.behavior_id) == bid), None)

    def is_social(self, behavior_id: str) -> bool:
        b = self.get(behavior_id)
        return bool(b and b.is_social)

    def display_name(self, behavior_id: str | None, *, short: bool = False) -> str:
        """Return the human-readable name for ``behavior_id``.

        Behavior IDs are UUIDs, which must never reach the user. Anything the
        user reads, status text, run logs, dialogs, plot labels, goes through
        here. Unresolvable UUIDs degrade to a labeled short prefix rather than
        the full opaque token, so two unknowns stay distinguishable.
        """
        bid = str(behavior_id or "").strip()
        b = self.get(bid) if bid else None
        if b is not None:
            return str(b.short_name or b.name) if short else str(b.name)
        return behavior_label(bid)

    def label_animal_fields(
        self,
        behavior_id: str,
        focal_animal_id: str | None,
        partner_animal_id: str | None = None,
    ) -> dict:
        """Derive the structured-label animal/role fields for a behavior.

        Returns a dict ready to splat into ``ReviewerLabelRecord`` / ``SeedExample``:

        * **solo** behavior -> ``social_role='none'``, no partner (matches legacy
          single-animal labels, so single-animal projects are unaffected).
        * **directed** social -> ``focal`` is the ``actor``; ``partner`` the recipient.
        * **mutual** social -> ``social_role='mutual'`` for the unordered pair.

        The *training label* stays the behavior id itself (identity-agnostic), so
        instances pool across animals ("a mouse is a mouse"); the animal fields
        only tell downstream feature extraction *which* animal(s) to use.
        """
        b = self.get(behavior_id)
        if b is None or not b.is_social:
            return {
                "focal_animal_id": focal_animal_id,
                "partner_animal_id": None,
                "social_role": "none",
            }
        role = "actor" if b.directionality == "directed" else "mutual"
        return {
            "focal_animal_id": focal_animal_id,
            "partner_animal_id": partner_animal_id,
            "social_role": role,
        }

    def aggregate_clip_labels(
        self,
        labels: "list[dict]",
        session_id: str,
        start_frame: int,
        end_frame: int,
    ) -> list[dict]:
        """Fan out per-clip structured labels to per-animal-segment records.

        ``labels`` is a list of ``{behavior_id, focal_animal_id,
        partner_animal_id}`` (as emitted by the soundboard). Each label is keyed
        to its focal animal's own segment (``seg_{animal}_{session}_{start}_{end}``)
        so instances pool by identity-agnostic behavior id at training time
        ("a mouse is a mouse"). Semantics:

        * **solo** -> labels the focal animal's segment.
        * **directed social** -> labels only the *actor*'s segment.
        * **mutual social** -> labels *both* animals' segments (both exhibit it).

        Multiple behaviors landing on the same animal-segment are merged into one
        pipe-joined ``review_label`` (the co-occurring convention the trainer
        expands), so they aren't collapsed to ``ambiguous`` and dropped.

        Returns a list of ``{segment_id, review_label, fields}`` dicts, where
        ``fields`` carries the structured animal/role columns for a single-behavior
        segment (empty for a merged, multi-behavior segment).
        """
        by_segment: dict[str, dict] = {}

        def _apply(bid: str, focal: str, partner: "str | None") -> None:
            if not bid or not focal:
                return
            fields = self.label_animal_fields(bid, focal, partner)
            seg_id = f"seg_{focal}_{session_id}_{int(start_frame)}_{int(end_frame)}"
            entry = by_segment.setdefault(seg_id, {"bids": [], "fields": []})
            if bid not in entry["bids"]:
                entry["bids"].append(bid)
                entry["fields"].append(fields)

        for lab in labels:
            bid = str(lab.get("behavior_id") or "")
            focal = lab.get("focal_animal_id")
            partner = lab.get("partner_animal_id")
            _apply(bid, focal, partner)
            b = self.get(bid)
            if partner and b and b.is_social and str(b.directionality) == "mutual":
                _apply(bid, partner, focal)

        def _merge_fields(field_list: list[dict]) -> dict:
            """Structured columns for a segment carrying several behaviors.

            The focal animal is never ambiguous (the segment is keyed by it), so
            it is always kept. The partner and role are only kept when every
            social behavior on the segment agrees on them, otherwise there is no
            single honest value for a one-value column.
            """
            if len(field_list) == 1:
                return field_list[0]
            merged = {
                "focal_animal_id": field_list[0].get("focal_animal_id"),
                "partner_animal_id": None,
                "social_role": "none",
            }
            social = [f for f in field_list if f.get("social_role", "none") != "none"]
            partners = {f.get("partner_animal_id") for f in social}
            roles = {f.get("social_role") for f in social}
            if len(partners) == 1 and len(roles) == 1:
                merged["partner_animal_id"] = partners.pop()
                merged["social_role"] = roles.pop()
            return merged

        out: list[dict] = []
        for seg_id, entry in by_segment.items():
            order = sorted(range(len(entry["bids"])), key=lambda i: entry["bids"][i])
            bids = [entry["bids"][i] for i in order]
            out.append({
                "segment_id": seg_id,
                "review_label": "|".join(bids),
                "fields": _merge_fields([entry["fields"][i] for i in order]),
            })
        return out

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _config_path(self) -> Path:
        assert self._project_root is not None
        return self._project_root / "config" / "behavior_definitions.yaml"

    def _load(self) -> None:
        raw = read_yaml(self._config_path(), {})
        self._behaviors = []
        for item in raw.get("behaviors", []):
            try:
                self._behaviors.append(BehaviorDefinition.model_validate(item))
            except Exception:
                pass
        if self._ensure_system_behaviors() and self._project_root:
            self.save()

    @staticmethod
    def system_no_behavior_definition() -> BehaviorDefinition:
        """The built-in universal-negative label every project carries."""
        return BehaviorDefinition(
            behavior_id=NO_BEHAVIOR_ID,
            name=NO_BEHAVIOR_NAME,
            short_name=NO_BEHAVIOR_SHORT_NAME,
            description="Universal negative label indicating none of the defined behaviors.",
            operational_definition=(
                "Use when the clip does not contain any behavior currently defined in this project."
            ),
            inclusion_criteria="No defined target behavior is present.",
            exclusion_criteria="Any clip where a defined behavior is clearly present.",
            min_duration_sec=0.0,
            review_priority=999,
            color="#90A4AE",
            keyboard_shortcut="n",
        )

    def _ensure_system_behaviors(self) -> bool:
        """Ensure required built-in behavior labels exist in every project."""
        if any(str(b.behavior_id).strip() == NO_BEHAVIOR_ID for b in self._behaviors):
            return False
        self._behaviors.append(self.system_no_behavior_definition())
        return True

    def no_behavior_conflict(self) -> "NoBehaviorConflict | None":
        """Describe a repurposed ``No Behavior`` label, or ``None`` when healthy.

        Projects created before the reserved-name guard could rename the built-in
        negative into a real behavior (and add a second one called
        "No Behavior"), which makes the ``no_behavior`` token mean two different
        things at once.  The UI surfaces this so the user can repair it.
        """
        from abel.services.no_behavior_repair import detect_no_behavior_conflict  # noqa: PLC0415

        return detect_no_behavior_conflict(self._behaviors)

    def save(self) -> None:
        if not self._project_root:
            return
        write_yaml(
            self._config_path(),
            {"behaviors": [b.model_dump(mode="json") for b in self._behaviors]},
        )

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def add(self, behavior: BehaviorDefinition) -> BehaviorDefinition:
        self._guard_reserved_name(behavior.behavior_id, behavior.name)
        self._guard_shortcut(behavior.behavior_id, behavior.keyboard_shortcut)
        if not behavior.behavior_id:
            behavior = behavior.model_copy(update={"behavior_id": str(uuid.uuid4())})
        self._behaviors.append(behavior)
        self.save()
        return behavior

    def _guard_reserved_name(self, behavior_id: object, name: object) -> None:
        """Reject any behavior that claims the reserved negative identity.

        ``No Behavior`` is the universal negative class: training collapses every
        alternate label onto it, so a second behavior wearing that name (or the
        built-in one renamed to something else) makes the same token mean both a
        positive and a negative and quietly corrupts every model trained after.
        """
        if str(behavior_id or "").strip() == NO_BEHAVIOR_ID:
            return
        if is_no_behavior_name(name):
            raise ReservedBehaviorError(
                f"'{NO_BEHAVIOR_NAME}' is reserved for the built-in negative label "
                "and cannot be used as a behavior name. Every project already has "
                "one; pick a different name."
            )

    def shortcut_owner(
        self, key: object, exclude_id: object = None
    ) -> BehaviorDefinition | None:
        """The behavior already using keyboard shortcut *key*, ignoring *exclude_id*.

        Keys compare case-insensitively, matching how the Review tab binds them.
        """
        key_norm = str(key or "").strip().lower()
        if not key_norm:
            return None
        skip = str(exclude_id or "").strip()
        for b in self._behaviors:
            if skip and str(b.behavior_id).strip() == skip:
                continue
            if str(b.keyboard_shortcut or "").strip().lower() == key_norm:
                return b
        return None

    def _guard_shortcut(self, behavior_id: object, key: object) -> None:
        """Reject a shortcut another behavior already holds.

        The Review tab binds one key to one behavior, so a second behavior on the
        same key is silently unreachable from the keyboard.
        """
        owner = self.shortcut_owner(key, exclude_id=behavior_id)
        if owner is not None:
            raise DuplicateShortcutError(
                f"The shortcut '{str(key).strip()}' is already used by "
                f"'{owner.name}'. Pick a different key or clear that one first."
            )

    def update(self, behavior_id: str, updated: BehaviorDefinition) -> bool:
        current = self.get(behavior_id)
        renamed = current is None or normalize_behavior_token(
            current.name
        ) != normalize_behavior_token(updated.name)
        if str(behavior_id).strip() == NO_BEHAVIOR_ID:
            # A project that already repurposed the label (made before this guard)
            # is left alone here: blocking its edits would only break unrelated
            # dialogs that re-save every definition. The Behaviors tab offers the
            # repair instead: see :mod:`abel.services.no_behavior_repair`.
            if current is not None and is_no_behavior_name(current.name):
                if renamed:
                    raise ReservedBehaviorError(
                        f"The built-in '{NO_BEHAVIOR_NAME}' label cannot be renamed, it is "
                        "the universal negative every model is trained against. Add a new "
                        "behavior instead."
                    )
                # Pin the stored identity even when the name only differs
                # cosmetically ("no behavior", "No_Behavior"), so name-based
                # lookups stay exact.
                updated = updated.model_copy(update={
                    "name": NO_BEHAVIOR_NAME,
                    "short_name": NO_BEHAVIOR_SHORT_NAME,
                })
        elif renamed:
            self._guard_reserved_name(behavior_id, updated.name)
        self._guard_shortcut(behavior_id, updated.keyboard_shortcut)
        for i, b in enumerate(self._behaviors):
            if b.behavior_id == behavior_id:
                history = list(b.version_history) + [
                    {"timestamp": datetime.utcnow().isoformat(), "snapshot": b.model_dump(mode="json")}
                ]
                self._behaviors[i] = updated.model_copy(
                    update={"behavior_id": behavior_id, "version_history": history}
                )
                self.save()
                return True
        return False

    def delete(self, behavior_id: str) -> bool:
        if str(behavior_id).strip() == NO_BEHAVIOR_ID:
            return False
        before = len(self._behaviors)
        self._behaviors = [b for b in self._behaviors if b.behavior_id != behavior_id]
        if len(self._behaviors) < before:
            self.save()
            self._purge_trained_models(behavior_id)
            self._purge_behavior_references(behavior_id)
            return True
        return False

    def _purge_trained_models(self, behavior_id: str) -> list[str]:
        """Remove trained-model directories bound to a deleted behavior.

        Downstream tools (unified UMAP, behavior analytics, apply-models)
        discover behaviors by scanning ``derived/models`` for
        ``behavior_model_*`` directories. A leftover directory keeps a removed
        behavior visible everywhere, so we delete every model whose
        ``run_settings.json`` target behavior matches the id being removed.
        Directory names are unreliable (custom names vs. behavior ids), so we
        match on the recorded target behavior id rather than the folder name.

        Returns the list of removed directory names.
        """
        removed: list[str] = []
        if self._project_root is None:
            return removed
        models_root = self._project_root / "derived" / "models"
        if not models_root.exists():
            return removed
        bid = str(behavior_id).strip()
        if not bid:
            return removed
        for p in sorted(models_root.iterdir()):
            if not (p.is_dir() and p.name.startswith("behavior_model_")):
                continue
            settings = read_json(p / "run_settings.json", {})
            tb = str(
                settings.get("target_behavior")
                or settings.get("target_behavior_id")
                or ""
            ).strip()
            if tb and tb == bid:
                try:
                    shutil.rmtree(p)
                    removed.append(p.name)
                    logger.info("Removed orphaned model directory %s for deleted behavior %s", p.name, bid)
                except OSError:
                    logger.warning("Failed to remove model directory %s", p, exc_info=True)
                    continue
                # Also drop the matching per-model evaluation output, which is
                # keyed by the model directory name and otherwise lingers in
                # analytics/evaluation views for the removed behavior.
                eval_dir = self._project_root / "derived" / "evaluation" / "by_model" / p.name
                if eval_dir.exists():
                    try:
                        shutil.rmtree(eval_dir)
                    except OSError:
                        logger.warning("Failed to remove evaluation directory %s", eval_dir, exc_info=True)
        return removed

    @staticmethod
    def _strip_label(raw_label: str, dead_id: str) -> str | None:
        """Remove *dead_id* from a (possibly pipe-joined) behavior label.

        Returns the remaining label, or ``None`` if nothing survives (the row
        referenced only the deleted behavior and should be dropped).
        """
        parts = [p.strip() for p in str(raw_label).split("|") if p.strip()]
        kept = [p for p in parts if p != dead_id]
        if not kept:
            return None
        return "|".join(kept)

    def _purge_behavior_references(self, behavior_id: str) -> dict[str, int]:
        """Cleanse a deleted behavior from all review/candidate/label stores.

        A deleted behavior otherwise lingers in the review-tab filter dropdown
        and in training data because candidate windows, review decisions, and
        reviewer labels still carry its id.  This mirrors
        :meth:`_purge_trained_models`: once a behavior is gone from the
        definitions it must be gone everywhere.  Pipe-joined multi-labels have
        only the deleted constituent stripped; rows that referenced the deleted
        behavior exclusively are removed.
        """
        counts = {
            "candidates": 0,
            "decisions": 0,
            "labels": 0,
            "soundboard": 0,
            "training_rows": 0,
            "settings": 0,
            "bouts": 0,
        }
        if self._project_root is None:
            return counts
        dead = str(behavior_id).strip()
        if not dead:
            return counts
        root = self._project_root

        # 1. Candidate queues + clip manifest (behavior_id field).
        for rel, key in (
            ("derived/review_tables/external_window_candidates.json", "candidates"),
            ("derived/review_tables/candidate_segments.json", "candidates"),
            ("derived/review_tables/candidate_windows.json", "candidates"),
            ("derived/review_tables/clip_manifest.json", "clips"),
        ):
            path = root / rel
            if not path.exists():
                continue
            raw = read_json(path, {})
            rows = raw.get(key)
            if not isinstance(rows, list):
                continue
            kept = []
            for row in rows:
                if not isinstance(row, dict):
                    kept.append(row)
                    continue
                new_label = self._strip_label(row.get("behavior_id", ""), dead)
                if new_label is None:
                    counts["candidates"] += 1
                    continue
                if new_label != str(row.get("behavior_id", "")):
                    row = {**row, "behavior_id": new_label}
                ids = row.get("behavior_ids")
                if isinstance(ids, list) and dead in ids:
                    row = {**row, "behavior_ids": [i for i in ids if i != dead]}
                kept.append(row)
            if kept != rows:
                write_json(path, {**raw, key: kept})

        # 2. Review decisions (behavior_label field).
        dec_path = root / "derived" / "review_tables" / "review_decisions.json"
        if dec_path.exists():
            raw = read_json(dec_path, {})
            rows = raw.get("decisions")
            if isinstance(rows, list):
                kept = []
                for row in rows:
                    if not isinstance(row, dict):
                        kept.append(row)
                        continue
                    new_label = self._strip_label(row.get("behavior_label", ""), dead)
                    if new_label is None:
                        counts["decisions"] += 1
                        continue
                    if new_label != str(row.get("behavior_label", "")):
                        row = {**row, "behavior_label": new_label}
                    kept.append(row)
                if len(kept) != len(rows):
                    write_json(dec_path, {**raw, "decisions": kept})

        # 3. Reviewer labels parquet (review_label column: training source).
        lbl_path = root / "derived" / "review_labels" / "reviewer_labels.parquet"
        if lbl_path.exists():
            try:
                import pandas as pd

                df = pd.read_parquet(lbl_path)
                if "review_label" in df.columns and not df.empty:
                    original = df["review_label"]
                    stripped = original.map(
                        lambda v: self._strip_label(v, dead) if v is not None else v
                    )
                    drop_mask = stripped.isna() & original.notna()
                    counts["labels"] = int(drop_mask.sum())
                    changed = counts["labels"] > 0 or bool(
                        (stripped.notna() & (stripped != original)).any()
                    )
                    if changed:
                        df = df.assign(review_label=stripped)[~drop_mask].copy()
                        atomic_write_parquet(df, lbl_path, index=False)
            except Exception:
                logger.warning("Failed to purge reviewer labels for %s", dead, exc_info=True)

        # 4. Soundboard store. The soundboard re-shows these entries and
        #    re-saves them into reviewer labels, which would resurrect the label.
        sb_path = root / "derived" / "review_labels" / "soundboard_labels.json"
        if sb_path.exists():
            raw = read_json(sb_path, {"windows": {}})
            windows = raw.get("windows")
            if isinstance(windows, dict):
                new_windows: dict = {}
                for wid, entries in windows.items():
                    if not isinstance(entries, list):
                        new_windows[wid] = entries
                        continue
                    kept_entries = [
                        e for e in entries
                        if not (isinstance(e, dict) and str(e.get("behavior_id", "")).strip() == dead)
                    ]
                    counts["soundboard"] += len(entries) - len(kept_entries)
                    if kept_entries:
                        new_windows[wid] = kept_entries
                if counts["soundboard"]:
                    write_json(sb_path, {**raw, "windows": new_windows})

        # 5. Training set. It accumulates across runs (merge keeps old rows), so
        #    rows labelled with the deleted behavior would otherwise train forever.
        ts_path = root / "derived" / "training_sets" / "training_set.parquet"
        if ts_path.exists():
            try:
                import pandas as pd

                df = pd.read_parquet(ts_path)
                if "label" in df.columns and not df.empty:
                    original = df["label"]
                    stripped = original.map(
                        lambda v: self._strip_label(v, dead) if v is not None else v
                    )
                    drop_mask = stripped.isna() & original.notna()
                    counts["training_rows"] = int(drop_mask.sum())
                    if counts["training_rows"] or bool((stripped.notna() & (stripped != original)).any()):
                        atomic_write_parquet(df.assign(label=stripped)[~drop_mask], ts_path, index=False)
            except Exception:
                logger.warning("Failed to purge training set rows for %s", dead, exc_info=True)

        # 6. Per-behavior settings keyed by behavior id (thresholds, model picks,
        #    suppression matrix).
        for rel in (
            "config/temporal_review_settings.json",
            "config/temporal_refinement_settings.json",
        ):
            path = root / rel
            if not path.exists():
                continue
            raw = read_json(path, {})
            removed = [0]
            cleaned = self._drop_behavior_keys(raw, dead, removed)
            if removed[0]:
                counts["settings"] += removed[0]
                write_json(path, cleaned)

        # 7. Bout tables named after the behavior.
        for path in (
            root / "derived" / "behavior_bouts" / f"{dead}_bouts.parquet",
            *(root / "derived" / "analytics_cache").rglob(f"bouts_{dead}.parquet"),
        ):
            if path.exists():
                try:
                    path.unlink()
                    counts["bouts"] += 1
                except OSError:
                    logger.warning("Failed to remove %s", path, exc_info=True)
        refinement_dir = root / "derived" / "temporal_refinement" / dead
        if refinement_dir.is_dir():
            shutil.rmtree(refinement_dir, ignore_errors=True)

        if any(counts.values()):
            logger.info("Purged deleted behavior %s: %s", dead, counts)
        return counts

    @classmethod
    def _drop_behavior_keys(cls, value: Any, dead: str, removed: list[int]) -> Any:
        """Remove *dead* wherever it appears as a dict key or list item, at any depth."""
        if isinstance(value, dict):
            out = {}
            for key, sub in value.items():
                if key == dead:
                    removed[0] += 1
                    continue
                out[key] = cls._drop_behavior_keys(sub, dead, removed)
            return out
        if isinstance(value, list):
            out_list = []
            for item in value:
                if item == dead:
                    removed[0] += 1
                    continue
                out_list.append(cls._drop_behavior_keys(item, dead, removed))
            return out_list
        return value

    def get(self, behavior_id: str) -> BehaviorDefinition | None:
        return next((b for b in self._behaviors if b.behavior_id == behavior_id), None)

    def reorder(self, from_idx: int, to_idx: int) -> None:
        if 0 <= from_idx < len(self._behaviors) and 0 <= to_idx < len(self._behaviors):
            b = self._behaviors.pop(from_idx)
            self._behaviors.insert(to_idx, b)
            self.save()

    # ------------------------------------------------------------------
    # Presets
    # ------------------------------------------------------------------

    @staticmethod
    def is_builtin_preset(preset_name: str) -> bool:
        return str(preset_name) in _BUILTIN_PRESETS

    @staticmethod
    def _load_user_presets() -> dict[str, list[dict]]:
        raw = read_yaml(USER_PRESETS_PATH, {})
        presets = raw.get("presets") or {}
        if not isinstance(presets, dict):
            return {}
        out: dict[str, list[dict]] = {}
        for name, items in presets.items():
            if isinstance(items, list):
                out[str(name)] = [i for i in items if isinstance(i, dict)]
        return out

    @staticmethod
    def _write_user_presets(presets: dict[str, list[dict]]) -> None:
        write_yaml(USER_PRESETS_PATH, {"presets": presets})

    def preset_names(self) -> list[str]:
        """Built-in preset names first, then the user's saved presets."""
        return list(_BUILTIN_PRESETS.keys()) + sorted(
            self._load_user_presets().keys(), key=str.lower
        )

    def preset_definitions(self, preset_name: str) -> list[dict]:
        """Behavior definition dicts for a built-in or user preset."""
        if self.is_builtin_preset(preset_name):
            return builtin_preset_definitions(preset_name)
        return [dict(item) for item in self._load_user_presets().get(str(preset_name), [])]

    def apply_preset(self, preset_name: str, skip_existing: bool = True) -> int:
        """Append a preset's behaviors to the project. Returns the count added.

        Behaviors whose name already exists are skipped, so applying a second
        preset that shares rear/groom/walk does not duplicate them. A keyboard
        shortcut already claimed by an existing behavior is dropped rather than
        duplicated, two behaviors on one key make the soundboard ambiguous.
        """
        items = self.preset_definitions(preset_name)
        existing_names = {b.name.strip().lower() for b in self._behaviors}
        taken_keys = {
            str(b.keyboard_shortcut).lower() for b in self._behaviors if b.keyboard_shortcut
        }
        added = 0
        for raw in items:
            name = str(raw.get("name", "")).strip()
            if not name:
                continue
            if is_no_behavior_name(name):
                # Every project already has the built-in negative label.
                continue
            if skip_existing and name.lower() in existing_names:
                continue
            fields = {k: v for k, v in raw.items() if k not in ("behavior_id", "version_history")}
            key = str(fields.get("keyboard_shortcut") or "").lower()
            if key and key in taken_keys:
                fields["keyboard_shortcut"] = None
            try:
                behavior = BehaviorDefinition.model_validate(
                    {**fields, "behavior_id": str(uuid.uuid4())}
                )
            except Exception:
                logger.warning("Skipped invalid behavior in preset %s: %s", preset_name, name)
                continue
            self._behaviors.append(behavior)
            existing_names.add(name.lower())
            if behavior.keyboard_shortcut:
                taken_keys.add(str(behavior.keyboard_shortcut).lower())
            added += 1
        if added:
            self.save()
        return added

    def save_preset(self, preset_name: str, overwrite: bool = False) -> int:
        """Save the project's current behaviors as a named user preset.

        The system ``No Behavior`` label is excluded (every project gets its own),
        as are ids and version history, so the preset carries only the reusable
        definition. Returns the number of behaviors stored.
        """
        name = str(preset_name).strip()
        if not name:
            raise ValueError("Preset name is required.")
        if self.is_builtin_preset(name):
            raise ValueError(f"'{name}' is a built-in preset and cannot be overwritten.")
        presets = self._load_user_presets()
        if name in presets and not overwrite:
            raise ValueError(f"A preset named '{name}' already exists.")

        items: list[dict] = []
        for b in self._behaviors:
            if str(b.behavior_id).strip() == NO_BEHAVIOR_ID:
                continue
            data = b.model_dump(mode="json")
            data.pop("behavior_id", None)
            data.pop("version_history", None)
            items.append(data)
        if not items:
            raise ValueError("There are no behaviors to save as a preset.")

        presets[name] = items
        self._write_user_presets(presets)
        logger.info("Saved behavior preset '%s' with %d behavior(s)", name, len(items))
        return len(items)

    def delete_preset(self, preset_name: str) -> bool:
        """Delete a user preset. Built-in presets cannot be deleted."""
        name = str(preset_name).strip()
        if self.is_builtin_preset(name):
            return False
        presets = self._load_user_presets()
        if name not in presets:
            return False
        presets.pop(name)
        self._write_user_presets(presets)
        logger.info("Deleted behavior preset '%s'", name)
        return True

    # ------------------------------------------------------------------
    # Export / Import
    # ------------------------------------------------------------------

    def export_definitions(self, path: Path) -> None:
        write_yaml(path, {"behaviors": [b.model_dump(mode="json") for b in self._behaviors]})

    def import_definitions(self, path: Path) -> int:
        raw = read_yaml(path, {})
        existing_ids = {b.behavior_id for b in self._behaviors}
        added = 0
        for item in raw.get("behaviors", []):
            try:
                b = BehaviorDefinition.model_validate(item)
                if is_no_behavior_name(b.name) or str(b.behavior_id).strip() == NO_BEHAVIOR_ID:
                    # The reserved negative label is per-project and always
                    # present; importing another copy would alias two ids onto it.
                    continue
                if b.behavior_id in existing_ids:
                    b = b.model_copy(update={"behavior_id": str(uuid.uuid4())})
                if self.shortcut_owner(b.keyboard_shortcut) is not None:
                    b = b.model_copy(update={"keyboard_shortcut": None})
                self._behaviors.append(b)
                added += 1
            except Exception:
                pass
        if added:
            self.save()
        return added
