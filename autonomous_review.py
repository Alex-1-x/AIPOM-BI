"""Use the current dashboard evidence to decide which checks to run."""

import pandas as pd

from analysis_engine import extract_topic_evidence
from triage import explain_day


def run_review(frame, snapshot):
    """Investigate the supplied analyze_window result without modifying the data."""
    period = snapshot["period"]
    filters = snapshot["filters"]
    anomalies = snapshot["anomalies"]
    result = {
        "scope": period,
        "threshold": snapshot["threshold"],
        "filters": filters,
        "count": snapshot["count"],
        "anomaly_count": len(anomalies),
        "prior_comparable": snapshot["previous_period"]["comparable"],
        "previous_count": snapshot["previous_count"],
        "growth_pct": snapshot["growth_pct"],
        "days": [],
        "rising_topics": [],
        "evidence": [],
        "steps": [],
        "follow_up": [],
    }
    candidates = {}
    follow_up = result["follow_up"]
    steps = result["steps"]
    if not snapshot["count"]:
        follow_up.append("当前筛选范围没有记录。调整日期或筛选条件后再研判。")
    if not result["prior_comparable"]:
        follow_up.append("数据日期范围未覆盖完整的等长上期，无法判断周期环比或话题是否较上期升温。")
    elif result["previous_count"] == 0:
        follow_up.append("上期匹配记录为 0，可以比较绝对条数，无法计算总量增长百分比。")

    priority_days = sorted(anomalies, key=lambda row: (row["count"], row["date"]), reverse=True)[:3]
    for row in priority_days:
        day = row["date"]
        trace = explain_day(frame, day, filters=filters)
        if trace is None:
            steps.append(("explain_day", f"{day} 命中异常规则", "数据中未找到该日期"))
            follow_up.append(f"未能核对 {day} 的明细，请检查数据范围。")
            continue
        changes = [item["change"] for item in trace["topics"] if item["change"] is not None]
        peak = max([0, *changes])
        leaders = [item for item in trace["topics"] if peak > 0 and item["change"] == peak]
        result["days"].append({
            "date": day, "previous_date": trace["previous_date"], "count": trace["count"],
            "previous_count": trace["previous_count"], "leaders": leaders,
        })
        steps.append(("explain_day", f"{day} 命中异常规则，且属于舆情量最高的异常日",
                      f"当天 {trace['count']} 条，最大正增量 {peak} 条" if trace["previous_date"]
                      else f"当天 {trace['count']} 条，前一日超出数据范围"))
        if trace["previous_date"] is None:
            follow_up.append(f"{day} 的前一自然日不在数据范围内，无法计算当天话题增量。")
        for leader in leaders:
            topic = leader["topic"]
            candidates[(topic, day)] = f"{day} 话题增量最高"

    rising = [item for item in snapshot["topics"]
              if item["previous_count"] is not None and item["count"] > item["previous_count"]]
    rising.sort(key=lambda item: (-(item["count"] - item["previous_count"]), item["topic"]))
    for item in rising[:3]:
        topic = item["topic"]
        result["rising_topics"].append({
            "topic": topic, "count": item["count"], "previous_count": item["previous_count"],
            "change": item["count"] - item["previous_count"],
        })
        candidates[(topic, None)] = "较等长上期提及量增加"
    if len(rising) > 3:
        follow_up.append("本次优先展示周期内净增条数最高的 3 个话题，更多话题见话题表。")

    dates = frame["日期"]
    start = pd.Timestamp(period["start"])
    end = pd.Timestamp(period["end"]) + pd.Timedelta(days=1)
    scoped = frame.loc[(dates >= start) & (dates < end)]
    for column, value in filters.items():
        scoped = scoped.loc[scoped[column].eq(value)]
    # Reserve room for period evidence even when several daily topics tie.
    day_candidates = [(key, reason) for key, reason in candidates.items() if key[1] is not None]
    period_candidates = [(key, reason) for key, reason in candidates.items() if key[1] is None]
    selected = day_candidates[:6 - len(period_candidates)] + period_candidates
    for (topic, day), reason in selected:
        samples = scoped
        if day:
            start_day = pd.Timestamp(day)
            samples = samples.loc[(samples["日期"] >= start_day)
                                  & (samples["日期"] < start_day + pd.Timedelta(days=1))]
        evidence = extract_topic_evidence(samples, topic, limit=2)
        result["evidence"].append({"topic": topic, "day": day, "reason": reason, **evidence})
        steps.append(("extract_topic_evidence", f"{topic}：{reason}",
                      f"从 {evidence['sample_size']} 条去重样本选出 {len(evidence['excerpts'])} 条"))
        if not evidence["excerpts"]:
            follow_up.append(f"「{topic}」在对应范围内缺少可用文本，需要补充样本。")
    if len(anomalies) > len(priority_days):
        follow_up.append("本次只自动追溯舆情量最高的 3 个异常日，其余日期可在异常明细中查看。")
    if len(candidates) > len(selected):
        follow_up.append("本次最多提取 6 组文本证据，其余话题可在话题表或异常明细中复核。")
    if candidates:
        follow_up.append("请核对消息来源和是否存在重复传播，再判断实际原因。条数变化只能定位核查方向。")
    return result
