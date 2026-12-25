"""Offline question routing over the same evidence shown in the dashboard."""

import re

from analysis_engine import build_briefing
from triage import explain_day


EXAMPLES = (
    "这段时间哪些话题升温？",
    "有哪些异常日期？",
    "最近一个异常日，哪些话题增量最大？",
    "生成简报",
)


def answer_question(question, snapshot, frame):
    """Return a data-backed answer and the tool selected for a supported request."""
    query = re.sub(r"\s+", "", question).rstrip("？?。！!")
    period = snapshot["period"]
    scope = f"{period['start']} 至 {period['end']}，沿用页面筛选条件。"
    if re.fullmatch(r"(?:请)?(?:生成|查看|整理)(?:一份)?(?:研判)?简报", query):
        return {"tool": "build_briefing", "answer": build_briefing(snapshot)}
    if re.fullmatch(r"(?:(?:这段时间|本期))?(?:哪些话题升温|话题增长排行)", query):
        if not snapshot["previous_period"]["comparable"]:
            result = "数据未覆盖等长上期，无法比较。试试选择更短的日期范围。"
        else:
            growing = [row for row in snapshot["topics"]
                       if row["previous_count"] is not None and row["count"] > row["previous_count"]]
            growing.sort(key=lambda row: (-(row["count"] - row["previous_count"]), row["topic"]))
            lines = [
                f"{row['topic']}：{row['previous_count']} → {row['count']} 条"
                for row in growing[:5]
            ]
            result = "\n".join(lines) if lines else "没有话题的提及量高于上期。"
        return {"tool": "topic_growth", "answer": f"{scope}\n{result}"}
    if re.fullmatch(r"(?:(?:这段时间|本期))?(?:有哪些异常日期|查看异常日期)", query):
        anomalies = snapshot["anomalies"]
        lines = [f"{row['date']}：{row['count']} 条" for row in reversed(anomalies[-10:])]
        result = f"共 {len(anomalies)} 个异常日期（最多列出最近 10 个）。"
        return {"tool": "list_anomalies", "answer": "\n".join(
            [scope, f"阈值倍数 {snapshot['threshold']:g}。{result}", *lines]
        )}

    match = re.fullmatch(r"(?:最近一个异常日|(\d{4}-\d{2}-\d{2}))[，,]?(?:哪些话题增量最大|异常归因)", query)
    if match:
        anomalies = snapshot["anomalies"]
        if not anomalies:
            return {"tool": "explain_day", "answer": f"{scope}\n当前没有异常日期。"}
        day = match[1] or anomalies[-1]["date"]
        if day not in {row["date"] for row in anomalies}:
            return {"tool": "explain_day", "answer": f"{scope}\n{day} 不在本期检测到的异常日期中。"}
        report = explain_day(frame, day, filters=snapshot["filters"])
        if report["previous_date"] is None:
            result = f"{day} 共 {report['count']} 条。数据未覆盖前一日。"
        else:
            lines = [f"{row['topic']}：{row['previous_count']} → {row['count']} 条（{row['change']:+d}）"
                     for row in report["topics"] if row["change"] > 0][:5]
            result = "\n".join([
                f"{day} 共 {report['count']} 条，较前一日（{report['previous_date']}）{report['change']:+d} 条。",
                *(lines or ["没有话题的提及量高于前一日。"]),
                "话题计数变化供人工复核。",
            ])
        return {"tool": "explain_day", "answer": f"{scope}\n{result}"}
    return {"tool": None, "answer": "当前版本支持以下问法。请通过页面控件选择统计范围。\n" + "\n".join(EXAMPLES)}
