"""Trace a daily spike back to observed changes in topic counts."""

import pandas as pd


def explain_day(frame, day, *, filters=None):
    """Summarize one day and its prior calendar day under identical filters."""
    day = pd.Timestamp(day).normalize()
    previous = day - pd.Timedelta(days=1)
    end = day + pd.Timedelta(days=1)
    dates = frame["日期"]
    first, last = dates.min(), dates.max()
    if pd.isna(day) or pd.isna(first) or day < first.normalize() or day > last.normalize():
        return None

    rows = frame.loc[(dates >= previous) & (dates < end)]
    for column, value in (filters or {}).items():
        rows = rows.loc[rows[column].eq(value)]
    current = rows.loc[rows["日期"] >= day]
    prior = rows.loc[rows["日期"] < day]
    comparable = first.normalize() <= previous
    current_counts = current["话题"].value_counts()
    prior_counts = prior["话题"].value_counts()
    topics = []
    for topic in current_counts.index.union(prior_counts.index):
        count = int(current_counts.get(topic, 0))
        baseline = int(prior_counts.get(topic, 0)) if comparable else None
        topics.append({
            "topic": str(topic),
            "count": count,
            "previous_count": baseline,
            "change": count - baseline if baseline is not None else None,
        })
    topics.sort(key=lambda row: (-(row["change"] if comparable else row["count"]), row["topic"]))
    return {
        "date": day.date().isoformat(),
        "previous_date": previous.date().isoformat() if comparable else None,
        "count": len(current),
        "previous_count": len(prior) if comparable else None,
        "change": len(current) - len(prior) if comparable else None,
        "topics": topics,
    }
