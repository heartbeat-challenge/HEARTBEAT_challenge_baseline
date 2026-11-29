# Adapted from RuixiangZhao/OmniPro (MIT). See the repository root NOTICE.
"""OmniPro task categories and greedy temporal matcher used by the Video scorer."""
from typing import Dict, List, Tuple

TASK_CONTENT_KIND = {
    # Alert tasks — content is not evaluated; any time-matched emit is correct.
    "instant_event_alert":         "time_only",
    "semantic_condition_alert":    "time_only",
    # Grounding and counting use semantic judgments with binary grades.
    "explicit_target_grounding":   "position",
    "snapshot_counting":      "count",
    "cumulative_counting":         "count",
    "dedup_counting":              "count",
    # State changes and narration use graded semantic judgments.
    "realtime_state_monitor":      "state",
    "event_narration":             "gpt_judge",
    "sequential_step_instruction": "gpt_judge",
}

def _mmss_to_sec(s):
    if isinstance(s, (int, float)):
        return float(s)
    if not s:
        return 0.0
    parts = str(s).split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + int(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    return float(s)

def _gt_trigger_sec(gt: Dict) -> float:
    if "trigger_time_sec" in gt:
        return float(gt["trigger_time_sec"])
    return _mmss_to_sec(gt.get("trigger_time", "00:00"))

def match_emits_to_gt(
    emits: List[Dict],
    gts: List[Dict],
    tolerance: float = 3.0,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """Greedy 1-to-1 matching: repeatedly pick the globally closest (emit, gt)
    pair with |Δt| <= tolerance, remove both, continue.

    Returns:
        matches: list of (emit_idx, gt_idx, abs_dt)
        unmatched_emits: list of emit_idx (false positives)
        unmatched_gts:   list of gt_idx   (false negatives)
    """
    emit_times = [float(e["t_sec"]) for e in emits]
    gt_times = [_gt_trigger_sec(g) for g in gts]

    pairs = []
    for i, et in enumerate(emit_times):
        for j, gt in enumerate(gt_times):
            dt = abs(et - gt)
            if dt <= tolerance:
                pairs.append((dt, i, j))
    pairs.sort()

    used_e, used_g = set(), set()
    matches = []
    for dt, i, j in pairs:
        if i in used_e or j in used_g:
            continue
        matches.append((i, j, dt))
        used_e.add(i)
        used_g.add(j)

    unmatched_emits = [i for i in range(len(emits)) if i not in used_e]
    unmatched_gts = [j for j in range(len(gts)) if j not in used_g]
    return matches, unmatched_emits, unmatched_gts
