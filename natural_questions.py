"""Translate a question into a read-only query, then compute the answer locally."""

import json
import os
import re
from urllib.request import Request, urlopen

import pandas as pd

from analysis_engine import analyze_window, extract_topic_evidence

EXAMPLE = "最近7天示例平台哪个话题升温最快？给我两条证据。"
_FIELDS = {"platform": "平台", "industry": "行业", "region": "地域"}
_PERIOD = re.compile(r"(上周|本周|(?:最近|近|过去)\s*(\d{1,3})\s*天)")
_RANGE = re.compile(r"(\d{4}-\d{2}-\d{2})\s*(?:到|至|~|～)\s*(\d{4}-\d{2}-\d{2})")


def _offline(question, frame, snapshot):
    if not re.search(r"升温|增量|增长|异常|证据|简报|概况|总量|多少条", question):
        raise ValueError("可以问话题升温、异常日期、总量或简报。试试上面的例子。")
    plan = {
        "intent": "growth" if re.search(r"升温|增量|增长", question)
        else "anomalies" if "异常" in question else "summary",
    }
    end = frame["日期"].max().normalize()
    explicit = _RANGE.search(question)
    relative = _PERIOD.search(question)
    if explicit:
        plan["start"], plan["end"] = explicit.groups()
    elif relative:
        if relative[2]:
            days = int(relative[2])
            if not 1 <= days <= 365:
                raise ValueError("请指定 1 至 365 天。")
            start = end - pd.Timedelta(days=days - 1)
        else:
            start = end - pd.Timedelta(days=end.dayofweek)
            if relative[1] == "上周":
                end = start - pd.Timedelta(days=1)
                start = start - pd.Timedelta(days=7)
        plan.update(start=start.date().isoformat(), end=end.date().isoformat())
    elif re.search(r"\d{4}-\d{2}-\d{2}|上个月|上月|昨天|前天|今天|今年|上季度|近[一二三四五六七八九十]|上星期", question):
        raise ValueError("请用 YYYY-MM-DD 至 YYYY-MM-DD 或「最近7天」指定日期。")

    for key, column in _FIELDS.items():
        if column not in frame:
            continue
        matches = sorted({value for value in frame[column].dropna().unique()
                          if isinstance(value, str) and value and value in question}, key=len, reverse=True)
        if matches:
            if any(value not in matches[0] for value in matches[1:]):
                raise ValueError(f"请每次只指定一个{column}。")
            plan[key] = matches[0]
    if "platform" not in plan and re.search(r"微博|抖音|小红书|知乎|哔哩哔哩|快手|微信公众号|B站", question):
        raise ValueError("当前数据中没有问题提到的平台，请核对平台名称。")
    if re.search(r"证据|原文|样本", question):
        requested = re.search(r"([1-9一二两三四五六七八九十])\s*条\s*(?:证据|原文|样本)", question)
        if requested:
            number = requested[1]
            plan["evidence_count"] = int(number) if number.isascii() else "一二三四五六七八九十".index(number.replace("两", "二")) + 1
        else:
            plan["evidence_count"] = 2
    return plan


def _model_plan(question, snapshot, anchor):
    """Send only the question and dates, never the dataset or evidence."""
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("未配置 DeepSeek API 密钥，可使用本地解析。")
    request = Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps({
            "model": os.environ.get("AIPOM_DEEPSEEK_MODEL", "deepseek-chat"),
            "messages": [
                {"role": "system", "content": (
                    "将舆情问题解析为一个 JSON 对象。字段 intent 只能是 growth（升温）、"
                    "anomalies（异常日期）、summary（总量/概况）或 unsupported。"
                    "可用字段 start,end（YYYY-MM-DD，含首尾）、platform,industry,region（用户明确给出的名称）、"
                    "evidence_count（0至3的整数）。未明确指定日期或筛选就省略对应字段。"
                    "相对日期以数据最新日期为基准。上周指上一个自然周，周一开始。"
                    "仅提取参数，不生成答案，不添加其他字段。")},
                {"role": "user", "content": json.dumps({
                    "question": question, "latest_data_date": str(anchor.date()),
                    "current_period": snapshot["period"],
                }, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_object"},
            "max_tokens": 512,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + api_key},
        method="POST",
    )
    try:
        with urlopen(request, timeout=15) as response:
            body = json.loads(response.read(100_000))
        return json.loads(body["choices"][0]["message"]["content"])
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise ValueError("模型暂时无法解析问题，可切换为本地解析重试。") from exc


def answer_natural(question, snapshot, frame, *, use_model=False):
    question = question.strip()
    if not question or len(question) > 500:
        raise ValueError("请输入 1 至 500 字的问题。")
    first = frame["日期"].min().normalize()
    last = frame["日期"].max().normalize()
    plan = _model_plan(question, snapshot, last) if use_model else _offline(question, frame, snapshot)
    allowed = {"intent", "start", "end", "evidence_count", *_FIELDS}
    if not isinstance(plan, dict) or set(plan) - allowed or plan.get("intent") not in ("growth", "anomalies", "summary"):
        raise ValueError("这条问题暂不支持，请问话题升温、异常日期或概况。")
    if ("start" in plan) != ("end" in plan):
        raise ValueError("请同时给出起始日期和结束日期。")
    if "start" in plan:
        start, end = (plan[key] for key in ("start", "end"))
        if any(not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)
               for value in (start, end)):
            raise ValueError("请按 YYYY-MM-DD 指定日期。")
        try:
            start, end = pd.Timestamp(start), pd.Timestamp(end)
        except (ValueError, OverflowError) as exc:
            raise ValueError("日期无效，请检查起止日期。") from exc
        if not first <= start <= end <= last or (end - start).days >= 365:
            raise ValueError(f"指定日期需在数据范围 {first:%Y-%m-%d} 至 {last:%Y-%m-%d} 内，且不超过 365 天。")
    else:
        start, end = (pd.Timestamp(snapshot["period"][key]) for key in ("start", "end"))

    filters = dict(snapshot["filters"])
    for key, column in _FIELDS.items():
        if key in plan:
            value = plan[key]
            if not isinstance(value, str) or not value or column not in frame or not frame[column].eq(value).any():
                raise ValueError(f"当前数据中没有问题指定的{column}，请核对名称。")
            filters[column] = value
    requested = plan.get("evidence_count", 0)
    if type(requested) is not int or not 0 <= requested <= 3:
        raise ValueError("一次最多展示 3 条代表文本。")

    result = analyze_window(frame, start, end, threshold=snapshot["threshold"], filters=filters)
    scope = " / ".join(f"{key}={value}" for key, value in filters.items()) or "全部"
    lines = [f"{start:%Y-%m-%d} 至 {end:%Y-%m-%d}｜{scope}｜本期 {result['count']} 条"]
    evidence = []
    if plan["intent"] == "growth":
        prior = result["previous_period"]
        if not prior["comparable"]:
            lines.append("数据日期范围未覆盖完整的等长上期，无法判断升温排行。")
        else:
            counts = [(row["count"] - row["previous_count"], row) for row in result["topics"]
                      if row["count"] > row["previous_count"]]
            lines.append(f"等长上期 {prior['start']} 至 {prior['end']}，按净增条数排名。")
            if counts:
                peak = max(change for change, _ in counts)
                leaders = [row for change, row in counts if change == peak]
                for row in leaders[:5]:
                    lines.append(f"{row['topic']}：{row['previous_count']} → {row['count']} 条（+{peak}）")
                if len(leaders) > 5:
                    lines.append(f"共 {len(leaders)} 个并列话题，此处列出 5 个。")
                if requested:
                    selected_topic = leaders[0]["topic"]
                    scoped = frame.loc[(frame["日期"] >= start) & (frame["日期"] < end + pd.Timedelta(days=1))]
                    for column, value in filters.items():
                        scoped = scoped.loc[scoped[column].eq(value)]
                    evidence = extract_topic_evidence(scoped, selected_topic, limit=requested)["excerpts"]
                    lines.append(f"代表文本来自「{selected_topic}」，找到 {len(evidence)} 条。")
            else:
                lines.append("没有话题的提及量高于等长上期。")
    elif plan["intent"] == "anomalies":
        rows = result["anomalies"]
        lines.append(f"阈值倍数 {result['threshold']:g}，共 {len(rows)} 个异常日期（最多显示最近 10 个）。")
        lines.extend(f"{row['date']}：{row['count']} 条" for row in reversed(rows[-10:]))
    else:
        rate = result["negative_pct"]
        lines.append(f"负面占比 {rate:g}%。" if rate is not None else "暂无可计算的负面占比。")
        lines.append(f"共 {len(result['anomalies'])} 个异常日期。")
    if requested and plan["intent"] != "growth":
        lines.append("查代表文本可以问「哪个话题升温最快？给我两条证据」。")
    return {"answer": "\n".join(lines), "evidence": evidence}
