"""Export a sounding in the text format read by WRF's idealized cases (``input_sounding``).

WRF is not bundled and has not been run by this project.  The file lets a user with a WRF build
(Linux or WSL) repeat a case in an independently validated model, e.g. test/em_quarter_ss.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .constants import CPD, P00, RD


def write_input_sounding(prof: dict, dest: Path) -> Path:
    th = prof["T"] * (P00 / prof["p"]) ** (RD / CPD)
    q = prof["q"] * 1000.0
    rows = [f"{prof['p'][0] / 100:10.2f} {th[0]:10.3f} {q[0]:10.4f}"]
    m = prof["z"] > 0
    rows += [f"{z:10.1f} {t:10.3f} {w:10.4f} {u:10.3f} {v:10.3f}"
             for z, t, w, u, v in np.column_stack([prof["z"], th, q, prof["u"], prof["v"]])[m]]
    Path(dest).write_text("\n".join(rows) + "\n", encoding="ascii")
    return Path(dest)
