"""Time edits of a motion: trim, and speed up / slow down parts of it.

An edit is stored in ORIGINAL time (seconds of the retargeted motion):
    {"trim": [a, b] | None, "speed": [{"t0": .., "t1": .., "factor": ..}, ...]}      factor 2 = twice as fast, 0.5 = half speed
The edited motion plays the kept stretches one after another, each at its own speed. This module turns an edit into
segments and converts times between the edited and the original timeline. Pure Python: used by the web app and the scripts.
"""

MIN_F, MAX_F = 0.25, 4.0


def clean(edit, duration):
    """Validate an edit against the motion's length; returns a tidy dict ({} when nothing is edited)."""
    edit = edit or {}
    out = {}
    tr = edit.get("trim")
    if tr and len(tr) == 2:
        a, b = max(0.0, float(tr[0])), min(float(duration), float(tr[1]))
        if b - a >= 0.5 and (a > 0.01 or b < duration - 0.01):
            out["trim"] = [round(a, 3), round(b, 3)]
    sp = []
    for s in edit.get("speed") or []:
        try:
            t0, t1, f = float(s["t0"]), float(s["t1"]), float(s["factor"])
        except (KeyError, TypeError, ValueError):
            continue
        t0, t1 = max(0.0, t0), min(float(duration), t1)
        f = min(MAX_F, max(MIN_F, f))
        if t1 - t0 >= 0.1 and abs(f - 1.0) > 1e-3:
            sp.append({"t0": round(t0, 3), "t1": round(t1, 3), "factor": round(f, 3)})
    if sp:
        out["speed"] = sp
    return out


def segments(edit, duration):
    """[(orig_start, orig_end, factor), ...] in play order. Later speed entries win where they overlap."""
    edit = clean(edit, duration)
    a, b = (edit.get("trim") or [0.0, float(duration)])
    cuts = {a, b}
    for s in edit.get("speed", []):
        for t in (s["t0"], s["t1"]):
            if a < t < b:
                cuts.add(t)
    pts = sorted(cuts)
    segs = []
    for x, y in zip(pts, pts[1:]):
        mid = (x + y) / 2
        f = 1.0
        for s in edit.get("speed", []):
            if s["t0"] <= mid <= s["t1"]:
                f = s["factor"]
        segs.append((x, y, f))
    return segs


def edited_duration(edit, duration):
    return sum((y - x) / f for x, y, f in segments(edit, duration))


def to_original(t, edit, duration):
    """Edited time -> original time (None if outside the edited motion)."""
    acc = 0.0
    for x, y, f in segments(edit, duration):
        span = (y - x) / f
        if t <= acc + span + 1e-9:
            return x + (t - acc) * f
        acc += span
    return None


def to_edited(t, edit, duration):
    """Original time -> edited time (None if that moment was trimmed away)."""
    acc = 0.0
    for x, y, f in segments(edit, duration):
        if x - 1e-9 <= t <= y + 1e-9:
            return acc + (t - x) / f
        acc += (y - x) / f
    return None


def remap_fixes(fixes, old_edit, new_edit, duration):
    """Fix times are in edited time. After the edit changes, move each fix to the same moment of the motion in the new
    timeline; fixes whose moment was trimmed away are dropped."""
    out = []
    for f in fixes:
        a = to_original(f["t0"], old_edit, duration)
        b = to_original(f["t1"], old_edit, duration)
        if a is None or b is None:
            continue
        na, nb = to_edited(a, new_edit, duration), to_edited(b, new_edit, duration)
        if na is None or nb is None:
            continue
        g = dict(f); g["t0"], g["t1"] = round(min(na, nb), 3), round(max(na, nb), 3)
        out.append(g)
    return out
