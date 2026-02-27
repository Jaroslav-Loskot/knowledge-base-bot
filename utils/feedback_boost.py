"""Feedback-driven result boosting for RAG search results.

Re-ranks search results based on historical user feedback.  Results
that repeatedly received "helpful" votes get a small similarity boost;
results with "not_helpful" votes get a small penalty.  The effect is
intentionally subtle to avoid overriding semantic relevance.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("kb.feedback_boost")


def apply_feedback_boost(
    results: list[dict[str, Any]],
    db: Any,
    boost_weight: float = 0.02,
    penalty_weight: float = 0.04,
    feedback_window_days: int = 90,
) -> list[dict[str, Any]]:
    """Re-rank search results based on historical feedback scores.

    Args:
        results: Search results from the RPC function, each with
            ``id`` and ``similarity``.
        db: SupabaseDB client instance.
        boost_weight: Score added per net-positive feedback point
            (capped at +0.06).
        penalty_weight: Score subtracted per net-negative feedback
            point (capped at -0.12).
        feedback_window_days: Only consider feedback from this many
            days ago.

    Returns:
        Results list re-sorted by adjusted similarity score.
    """
    if not results:
        return results

    result_ids = [r["id"] for r in results if r.get("id")]
    if not result_ids:
        return results

    try:
        from datetime import datetime, timedelta, timezone

        since = datetime.now(timezone.utc) - timedelta(days=feedback_window_days)

        scores = db.call_rpc("kb_feedback_scores", {
            "p_result_ids": result_ids,
            "p_since": since.isoformat(),
        })
    except Exception as exc:
        logger.warning("Failed to fetch feedback scores, skipping boost: %s", exc)
        try:
            from .metrics import FEEDBACK_BOOST_SKIPPED
            FEEDBACK_BOOST_SKIPPED.inc()
        except Exception:
            pass
        return results

    if not scores:
        try:
            from .metrics import FEEDBACK_BOOST_SKIPPED
            FEEDBACK_BOOST_SKIPPED.inc()
        except Exception:
            pass
        return results

    # Build lookup: result_id → net_score
    score_map = {row["result_id"]: row["net_score"] for row in scores}

    # Adjust similarity scores
    boost_cap = 0.06
    penalty_cap = 0.12

    for result in results:
        rid = result.get("id")
        if rid and rid in score_map:
            net = score_map[rid]
            if net > 0:
                adjustment = min(net * boost_weight, boost_cap)
                result["similarity"] = min(result["similarity"] + adjustment, 1.0)
            elif net < 0:
                adjustment = min(abs(net) * penalty_weight, penalty_cap)
                result["similarity"] = max(result["similarity"] - adjustment, 0.0)

            logger.debug(
                "Feedback boost for %s: net=%d, adjusted similarity=%.4f",
                rid, net, result["similarity"],
            )

    # Re-sort by adjusted similarity
    results.sort(key=lambda r: r.get("similarity", 0), reverse=True)

    try:
        from .metrics import FEEDBACK_BOOST_APPLIED
        FEEDBACK_BOOST_APPLIED.inc()
    except Exception:
        pass

    return results
