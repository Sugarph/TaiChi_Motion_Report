"""Experiment 5B -- segmentation method comparison and review preparation.

This package is deliberately independent of the alignment work.  It imports
Experiment 5's boundary detectors (which it extends) and nothing from
Experiments 6, 7 or 8: no DTW, no TCC embeddings, no deviation analysis.  The
point of Experiment 5B is segmentation evidence that owes nothing to the
correspondence machinery, so that the two can later be checked against each
other rather than having quietly shared assumptions.

Everything this package emits is a **candidate boundary**.  A change point in a
signal is not a Tai Chi phase, an action boundary, or a semantic segment, and
no module here assigns one.  Naming a boundary is a human review step that
happens outside this code, against a review packet that starts entirely
``pending``.
"""

from __future__ import annotations

__all__ = ["SEGMENTATION_INTERPRETATION"]

SEGMENTATION_INTERPRETATION = (
    "boundaries are candidate segmentation proposals; they are not Tai Chi "
    "phases, action boundaries, or semantic segments until a human reviews them"
)
