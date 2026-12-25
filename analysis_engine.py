"""Read-only opinion analysis shared by the dashboard and future agent tools."""

from collections import Counter
from math import log, sqrt
import re

import jieba
import pandas as pd


STOP_WORDS = frozenset("以及 可以 目前 表示 相关 进行 情况 认为 一个 一些 受到 近期 整体 呈现 反响 评论 讨论".split())


def detect_anomalies(frame, threshold=1.5):
    """Apply the dashboard's daily mean + k standard deviations rule."""
    daily = frame.groupby(frame["日期"].dt.normalize()).size().rename("counts").reset_index()
    counts = daily["counts"]
    return daily.loc[counts > counts.mean() + threshold * counts.std()]


def _iso(date):
    return date.date().isoformat()


def _percent(numerator, denominator):
    return round(100 * numerator / denominator, 1) if denominator else None


def _topic_metrics(current, previous, comparable):
    previous_counts = previous["话题"].value_counts()
    topics = []
    for topic, rows in current.groupby("话题", sort=True):
        count = len(rows)
        baseline = int(previous_counts.get(topic, 0)) if comparable else None
        negative = int(rows["情感倾向"].eq("负面").sum())
        platforms = int(rows["平台"].nunique())
        growth = _percent(count - baseline, baseline) if baseline else None
        signals = []
        if count >= 5 and negative * 10 >= count * 4:
            signals.append("负面占比达到 40%（至少 5 条）")
        if baseline is not None and baseline >= 3 and count - baseline >= 3 and count >= baseline * 1.5:
            signals.append("提及量增长至少 50%（上期至少 3 条，净增至少 3 条）")
        if count >= 5 and platforms >= 3:
            signals.append("涉及至少 3 个平台（至少 5 条）")
        topics.append({
            "topic": str(topic),
            "count": count,
            "previous_count": baseline,
            "growth_pct": growth,
            "new_in_period": baseline == 0,
            "negative_count": negative,
            "negative_pct": _percent(negative, count),
            "platform_count": platforms,
            "signals": signals,
        })
    return sorted(topics, key=lambda row: (-len(row["signals"]), -row["count"], row["topic"]))


def analyze_window(frame, start, end, *, threshold=1.5, filters=None):
    """Return a JSON-ready aggregate for inclusive dates and exact-match filters.

    Pass the full input frame, including the previous period. Dates must already
    be pandas datetimes. Missing prior coverage is distinct from zero matches.
    """
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()
    threshold = float(threshold)
    if pd.isna(start) or pd.isna(end) or start > end:
        raise ValueError("请选择有效且顺序正确的日期范围。")
    if not 1 <= threshold <= 3:
        raise ValueError("异常阈值倍数需在 1 到 3 之间。")

    filters = dict(filters or {})
    allowed = {"行业", "平台", "地域"}
    if filters.keys() - allowed:
        raise ValueError("筛选字段仅支持行业、平台和地域。")
    one_day = pd.Timedelta(days=1)
    previous_start = start - (end - start + one_day)
    previous_end = start - one_day
    first, last = frame["日期"].min(), frame["日期"].max()
    comparable = bool(pd.notna(first) and first.normalize() <= previous_start and last.normalize() >= previous_end)

    scoped = frame
    for column, value in filters.items():
        scoped = scoped.loc[scoped[column].eq(value)]
    dates = scoped["日期"]
    current = scoped.loc[(dates >= start) & (dates < end + one_day)]
    previous = scoped.loc[(dates >= previous_start) & (dates < start)]
    current_count = len(current)
    previous_count = len(previous) if comparable else None
    anomalies = detect_anomalies(current, threshold)
    return {
        "period": {"start": _iso(start), "end": _iso(end)},
        "previous_period": {"start": _iso(previous_start), "end": _iso(previous_end), "comparable": comparable},
        "filters": filters,
        "threshold": threshold,
        "count": current_count,
        "previous_count": previous_count,
        "growth_pct": _percent(current_count - previous_count, previous_count) if previous_count else None,
        "negative_pct": _percent(int(current["情感倾向"].eq("负面").sum()), current_count),
        "anomalies": [{"date": _iso(date), "count": int(count)}
                      for date, count in anomalies.itertuples(index=False, name=None)],
        "topics": _topic_metrics(current, previous, comparable),
    }


def _tokens(text):
    return Counter(
        token for token in jieba.lcut(text.lower())
        if len(token) >= 2 and token not in STOP_WORDS and any(ch.isalnum() for ch in token)
    )


def extract_topic_evidence(frame, topic, *, limit=3):
    """Rank up to 300 recent unique texts by TF-IDF cosine to their centroid."""
    columns = ["日期", "平台", "舆情内容"]
    if "CSV记录号" in frame:
        columns.append("CSV记录号")
    rows = frame.loc[frame["话题"].eq(topic), columns]
    rows = rows.dropna(subset=["舆情内容"]).sort_values("日期", ascending=False, kind="stable")
    candidates = []
    seen = set()
    for date, platform, content, *reference in rows.itertuples(index=False, name=None):
        if not isinstance(content, str):
            continue
        text = re.sub(r"\s+", " ", content).strip()[:280]
        if not text or text in seen:
            continue
        seen.add(text)
        excerpt = {"date": _iso(date), "platform": str(platform), "text": text}
        if reference and pd.notna(reference[0]):
            excerpt["record_number"] = int(reference[0])
        candidates.append(excerpt)
        if len(candidates) == 300:
            break
    if not candidates:
        return {"sample_size": 0, "keywords": [], "excerpts": []}

    documents = [_tokens(excerpt["text"]) for excerpt in candidates]
    frequencies = Counter(word for doc in documents for word in doc)
    idf = {word: 1 + log((1 + len(documents)) / (1 + df)) for word, df in frequencies.items()}
    centroid = Counter()
    vectors = []
    for doc in documents:
        weights = {word: (1 + log(count)) * idf[word] for word, count in doc.items()}
        norm = sqrt(sum(weight * weight for weight in weights.values()))
        vector = {word: weight / norm for word, weight in weights.items()} if norm else {}
        vectors.append(vector)
        centroid.update(vector)

    scores = [sum(weight * centroid[word] for word, weight in vector.items()) for vector in vectors]
    ranked = sorted(range(len(candidates)), key=lambda index: (-scores[index], index))
    return {
        "sample_size": len(candidates),
        "keywords": [word for word, _ in centroid.most_common(8)],
        "excerpts": [candidates[index] for index in ranked[:limit]],
    }


def _md(value):
    """Render topic names and metadata as literal text in Markdown."""
    return re.sub(r"([\\`*_{}\[\]()<>#|!])", r"\\\1", " ".join(str(value).split()))


def build_briefing(snapshot, *, source=None):
    """Render an aggregate brief without copying the underlying post text."""
    period = snapshot["period"]
    previous = snapshot["previous_period"]
    filters = " / ".join(f"{key}={_md(value)}" for key, value in snapshot["filters"].items()) or "全部"
    negative = snapshot["negative_pct"]
    lines = [
        "# 舆情研判简报", "",
        f"- 数据来源：{_md(source or snapshot.get('source', '内置模拟数据'))}",
        f"- 分析日期：{period['start']} 至 {period['end']}（含首尾）",
        f"- 筛选条件：{filters}",
        f"- 本期提及量：{snapshot['count']} 条",
        f"- 负面占比：{str(negative) + '%' if negative is not None else '暂无数据'}",
        f"- 异常阈值倍数：{snapshot['threshold']:g}",
    ]
    if previous["comparable"]:
        growth = snapshot["growth_pct"]
        change = f"{growth:+.1f}%" if growth is not None else "上期为 0，增长率无定义"
        lines.append(f"- 上期（{previous['start']} 至 {previous['end']}）：{snapshot['previous_count']} 条，变化 {change}")
    else:
        lines.append("- 上期：数据日期范围未覆盖完整的等长上期，暂不计算环比。")

    lines.extend(["", "## 待复核话题", ""])
    flagged = [row for row in snapshot["topics"] if row["signals"]]
    for row in flagged[:5]:
        reasons = "；".join(row["signals"])
        lines.append(f"- {_md(row['topic'])}：{row['count']} 条，负面占比 {row['negative_pct']}%，"
                     f"涉及 {row['platform_count']} 个平台。触发：{reasons}。")
    if not flagged:
        lines.append("当前没有话题触发复核规则。")

    lines.extend(["", "## 异常日期", ""])
    anomalies = snapshot["anomalies"]
    lines.append(f"共 {len(anomalies)} 个异常日期。此处最多列出最近 10 个，完整结果见 JSON。")
    lines.extend(f"- {row['date']}：{row['count']} 条" for row in reversed(anomalies[-10:]))
    lines.extend(["", "## 人工复核建议", "",
                  "优先核对触发多条规则的话题，检查样本来源、相似文本和跨平台重复传播，再决定是否升级处理。",
                  "负面占比来自数据中的情感标签，规则命中仅作为复核线索。", ""])
    return "\n".join(lines)
