"""Drawing helpers: overlay the inspection result on the aligned image."""
from __future__ import annotations

import cv2

GREEN = (60, 200, 60)
RED = (40, 40, 230)
GREY = (160, 160, 160)


def annotate(inspector, verdict):
    """Return a BGR image with every checked region drawn (red = defect, green = OK)."""
    base = verdict.meas.aligned if verdict.meas.aligned is not None else inspector.ref
    img = base.copy()
    bad = {(d["type"], d["name"]) for d in verdict.defects}
    no_board = verdict.result == "NO_BOARD"

    for c in inspector.components:
        x, y, w, h = c.rect
        col = GREY if no_board else (RED if ("missing", c.name) in bad else GREEN)
        cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
        cv2.putText(img, c.name, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    for g in inspector.groups:
        x, y, w, h = g.gap
        col = GREY if no_board else (RED if ("bridge", g.name) in bad else GREEN)
        cv2.rectangle(img, (x - 1, y - 1), (x + w + 1, y + h + 1), col, 1)
        if ("bridge", g.name) in bad:
            cv2.putText(img, g.name, (x - 10, max(12, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, RED, 1, cv2.LINE_AA)

    banner = verdict.summary()
    color = GREEN if verdict.result == "PASS" else (RED if verdict.result == "REJECT" else GREY)
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, banner[:110], (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return img
