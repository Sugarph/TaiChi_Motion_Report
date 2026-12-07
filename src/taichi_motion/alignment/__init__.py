"""Cross-recording temporal alignment and aligned deviation analysis.

This package holds Experiments 5 to 8.  It sits strictly downstream of the
published measurement stack: Experiment 1 selected the representation,
Experiment 2 measured per-recording kinematics in native sensor time, and
Experiment 3 probed within-recording temporal structure.  Nothing here reruns
pose extraction or conditioning, and nothing here rewrites an earlier
generation.

One boundary is worth stating at the package level, because every module in it
depends on the distinction.  The two complete recordings are **accepted
reference demonstrations**.  ``reference`` and ``query`` are computational
roles assigned per comparison, not judgements about the performances.  A
measured difference between them is observed reference-to-reference variation,
which may come from execution variation, alignment error, 2-D projection, or
measurement noise.  No module in this package labels such a difference an
error, and none of them computes a quality score.
"""

from __future__ import annotations

__all__ = ["ALIGNMENT_INTERPRETATION"]

ALIGNMENT_INTERPRETATION = (
    "reference and query are computational roles over two accepted reference "
    "demonstrations; measured differences are observed variation, not errors"
)
