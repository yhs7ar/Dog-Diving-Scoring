"""``test_bench.deselection`` — the pre-bake deselection stage (PLAN-autodeselection.md).

Public surface (``§5.1`` of the plan):

* :mod:`.geometry` — px ↔ water-plane via the clip's plane document; edge/region helpers.
* :mod:`.runs` — the M0 run-chaining/classification, moved here so the audit and the
  features share one implementation.
* :mod:`.features` — F1–F11, one row per detection record (D1, descriptive).

Nothing in this package is allowed to write a score-time filter: deselection is baked into
``detections.json`` as ``accepted:false`` and every consumer already honours it
(``dog_diving.trajectory._point_from_record``).  ``deselected`` is the technician's and is
never written, cleared or flipped here; auto decisions carry their own ``auto`` block.

``RULE_SENTENCES`` is the one place a rule's physics sentence is stored verbatim, so the
record it writes and the plan it came from cannot drift.  It is populated as the rules land
(D2: B, D3: C, with A from the D1 signature study); a rule id present in a config but missing
here is a defect, not a default.
"""
from __future__ import annotations

from . import features, geometry, runs

#: ``rule id -> the one physics/geometry sentence stored verbatim in every decision``.
RULE_SENTENCES: dict[str, str] = {}

__all__ = ["features", "geometry", "runs", "RULE_SENTENCES"]
