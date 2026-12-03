"""Per-chunk alignment evidence; missing alignment never proves silence."""

import math


def chunk_evidence(local, offset, duration):
    """Validate after clipping; retain raw timestamps for auditing."""
    words = []
    previous_end = -math.inf
    ok = bool(local)
    for q in local:
        start, end = q['start_s'], q['end_s']
        good = (math.isfinite(start) and math.isfinite(end)
                and -0.1 <= start < end <= duration + 0.1
                and start >= previous_end)
        clipped_start = min(duration, max(0, start)) if math.isfinite(start) else 0
        clipped_end = min(duration, max(0, end)) if math.isfinite(end) else 0
        good = good and clipped_start < clipped_end
        ok = ok and good
        words.append(dict(text=q['text'], start_s=offset + clipped_start,
                          end_s=offset + clipped_end,
                          raw_start_s=start if math.isfinite(start) else None,
                          raw_end_s=end if math.isfinite(end) else None))
        previous_end = end
    for w in words:
        w['valid'] = bool(ok)
    chunk = dict(start_s=offset, end_s=offset + duration, valid=bool(ok),
                 reason=None if ok else 'empty_or_invalid_timestamps')
    return words, chunk


def output_evidence(run, acoustic):
    words, gaps = [], []
    for turn in acoustic['turns']:
        alignment = turn['alignment']
        tid = turn['turn_id']
        words.extend(dict(w, turn_id=tid) for w in alignment['words'] if w.get('valid') is True)
        gaps.extend(dict(c, turn_id=tid) for c in alignment['chunks'] if not c['valid'])
    return sorted(words, key=lambda w: w['start_s']), gaps


def overlaps(gaps, lo, hi):
    return any(g['start_s'] <= hi and g['end_s'] >= lo for g in gaps)
