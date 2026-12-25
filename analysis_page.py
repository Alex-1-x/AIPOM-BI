"""Streamlit presentation for the local opinion analysis workflow."""

import json
import os

import pandas as pd
import streamlit as st

from analysis_engine import analyze_window, build_briefing, extract_topic_evidence
from autonomous_review import run_review
from csv_input import load_opinion_csv, sample_csv
from natural_questions import EXAMPLE, answer_natural
from opinion_agent import EXAMPLES, answer_question
from triage import explain_day


def _show_excerpt(excerpt):
    location = f"{excerpt['date']} · {excerpt['platform']}"
    if "record_number" in excerpt:
        location += f" · CSV 第 {excerpt['record_number']} 条记录"
    st.text(location)
    st.text(excerpt["text"])


def _uploaded_dataset():
    st.caption("必填列：日期、话题、平台、情感倾向、舆情内容。行业、地域可选。")
    st.caption("支持 UTF-8 和 GB18030 编码，最多 5 MB、30,000 条记录。")
    st.download_button("下载验收样例 CSV", sample_csv(), "aipom-sample.csv",
                       "text/csv", on_click="ignore")
    uploaded = st.file_uploader("上传舆情 CSV", type=["csv"], max_upload_size=5)
    cached = st.session_state.get("opinion_csv")
    if uploaded is None:
        st.session_state.pop("opinion_csv", None)
        st.session_state.pop("autonomous_review_result", None)
        st.info("上传文件后即可选择范围并开始研判。")
        return None
    content = uploaded.getvalue()
    if cached is None or cached["content"] != content:
        st.session_state.pop("opinion_csv", None)
        st.session_state.pop("autonomous_review_result", None)
        try:
            frame = load_opinion_csv(content)
        except ValueError as exc:
            st.error(str(exc))
            return None
        cached = {"content": content, "frame": frame}
        st.session_state["opinion_csv"] = cached

    frame = cached["frame"]
    bounds = (frame["日期"].min().normalize(), frame["日期"].max().normalize())
    st.text(f"{uploaded.name} · {len(frame):,} 条记录 · {bounds[0]:%Y-%m-%d} 至 {bounds[1]:%Y-%m-%d}")
    filters = {}
    for field in ("平台", "行业", "地域"):
        if field in frame:
            options = sorted(value for value in frame[field].unique() if value)
            if options:
                value = st.selectbox(f"CSV {field}", [None, *options],
                                     format_func=lambda item: "全部" if item is None else item)
                if value is not None:
                    filters[field] = value
    return frame, filters, bounds


def render_autonomous_review(frame, snapshot):
    st.markdown("#### 一键自主研判")
    st.caption("按当前日期、筛选条件和阈值自动追查，并展示结论依据。")
    period = snapshot["period"]
    scope = (period["start"], period["end"], tuple(sorted(snapshot["filters"].items())),
             snapshot["threshold"])
    cached = st.session_state.get("autonomous_review_result")
    if cached is not None and (cached["scope"] != scope or cached["frame"] is not frame):
        del st.session_state["autonomous_review_result"]
        cached = None
        st.info("研判范围或数据已变化，请重新研判。")
    if st.button("开始自主研判", type="primary"):
        with st.spinner("正在核对统计结果和文本证据…"):
            cached = {"scope": scope, "frame": frame, "report": run_review(frame, snapshot)}
            st.session_state["autonomous_review_result"] = cached
    if cached is None:
        return

    report = cached["report"]
    st.markdown("##### 发现")
    st.write(f"在 {period['start']} 至 {period['end']} 内，共有 {report['count']} 条记录，"
             f"检测到 {report['anomaly_count']} 个异常日期。")
    if report["growth_pct"] is not None:
        st.write(f"等长上期有 {report['previous_count']} 条，总量变化 {report['growth_pct']:+.1f}%。")
    for entry in report["days"]:
        if entry["leaders"]:
            leaders = "、".join(
                f"{row['topic']}（{row['previous_count']} → {row['count']} 条，{row['change']:+d}）"
                for row in entry["leaders"]
            )
            st.text(f"{entry['date']} 对比 {entry['previous_date']}，最大增量话题：{leaders}")
        elif entry["previous_date"] is not None:
            st.text(f"{entry['date']} 对比 {entry['previous_date']}，没有话题出现正增量。")
    if report["rising_topics"]:
        st.dataframe([
            {"周期升温话题": row["topic"], "等长上期": row["previous_count"],
             "本期": row["count"], "增量": row["change"]}
            for row in report["rising_topics"]
        ], hide_index=True, width="stretch")
    elif report["prior_comparable"]:
        st.write("没有话题的提及量高于等长上期。")

    st.markdown("##### 证据")
    st.caption("异常日增量可以在下方「查看异常日期明细」核对。")
    if not report["evidence"]:
        st.write("本次没有触发代表文本提取。")
    for item in report["evidence"]:
        with st.expander(f"{item['topic']} · {item['day'] or '本期'}"):
            st.caption(f"{item['reason']}。共 {item['sample_size']} 条去重候选样本。")
            if item["keywords"]:
                st.text("关键词：" + "、".join(item["keywords"]))
            for excerpt in item["excerpts"]:
                _show_excerpt(excerpt)
            if not item["excerpts"]:
                st.write("没有可用文本。")

    st.markdown("##### 待复核")
    for note in report["follow_up"]:
        st.write(note)
    if not report["follow_up"]:
        st.write("本次规则未标记需要进一步追查的线索。")
    with st.expander("查看工具调用记录"):
        steps = [("analyze_window", "读取当前研判页已计算的统计结果",
                  f"{report['count']} 条记录，{report['anomaly_count']} 个异常日期"), *report["steps"]]
        st.table([{"工具": tool, "触发条件": reason, "返回结果": outcome}
                  for tool, reason, outcome in steps])


def render_analysis(frame, filters, threshold, sidebar_dates):
    st.subheader("智能研判")
    source = st.radio("数据来源", ["内置模拟数据", "上传 CSV"], horizontal=True)
    if source == "上传 CSV":
        dataset = _uploaded_dataset()
        if dataset is None:
            return
        frame, filters, sidebar_dates = dataset
        st.caption("使用此处的 CSV 筛选条件和侧栏的预警阈值。最近 N 天以文件最新日期为准。")
        start_bound, end_bound = sidebar_dates
        custom_label = "自选 CSV 日期"
    else:
        st.session_state.pop("opinion_csv", None)
        st.caption("沿用侧栏的行业、平台、地域和预警阈值。")
        custom_label = "侧栏日期"
    end = frame["日期"].max().normalize()
    presets = {"最近 7 天": 7, "最近 30 天": 30, "最近 90 天": 90}
    selection = st.radio("研判日期范围", [*presets, custom_label], horizontal=True)
    if selection == "自选 CSV 日期":
        selected = st.date_input("CSV 日期范围", (start_bound.date(), end_bound.date()),
                                 min_value=start_bound.date(), max_value=end_bound.date())
        if len(selected) != 2:
            st.info("请选完起始日期和结束日期。")
            return
        start, end = map(pd.Timestamp, selected)
    elif selection == "侧栏日期":
        start, end = sidebar_dates
    else:
        start = end - pd.Timedelta(days=presets[selection] - 1)

    snapshot = analyze_window(frame, start, end, filters=filters, threshold=threshold)
    snapshot["source"] = "上传的 CSV" if source == "上传 CSV" else source
    prior = snapshot["previous_period"]
    st.caption(f"本期 {start:%Y-%m-%d} 至 {end:%Y-%m-%d}｜"
               f"等长上期 {prior['start']} 至 {prior['end']}")
    if not prior["comparable"]:
        st.info("数据日期范围未覆盖完整的上期，本次不计算环比。")

    total, growth, negative, anomalies = st.columns(4)
    total.metric("本期提及", snapshot["count"])
    growth_pct = snapshot["growth_pct"]
    growth.metric("提及量环比", f"{growth_pct:+.1f}%" if growth_pct is not None else "—")
    if prior["comparable"] and not snapshot["previous_count"]:
        growth.caption("上期为 0")
    rate = snapshot["negative_pct"]
    negative.metric("负面占比", f"{rate:.1f}%" if rate is not None else "—")
    anomalies.metric("异常日期", len(snapshot["anomalies"]))
    render_autonomous_review(frame, snapshot)

    topics = snapshot["topics"]
    if topics:
        st.markdown("#### 话题与复核信号")
        st.caption("按命中规则数量及本期提及量排序。规则信号用于安排人工复核。")
        table = [{
            "话题": row["topic"], "本期": row["count"], "上期": row["previous_count"],
            "环比": f"{row['growth_pct']:+.1f}%" if row["growth_pct"] is not None
            else "上期为 0" if row["new_in_period"] else "—",
            "负面占比": f"{row['negative_pct']:.1f}%", "平台数": row["platform_count"],
            "触发依据": "；".join(row["signals"]) or "—",
        } for row in topics]
        st.dataframe(table, hide_index=True, width="stretch")

        topic = st.selectbox("查看代表文本和关键词", [row["topic"] for row in topics])
        dates = frame["日期"]
        scoped = frame.loc[(dates >= start) & (dates < end + pd.Timedelta(days=1))]
        for column, value in filters.items():
            scoped = scoped.loc[scoped[column].eq(value)]
        evidence = extract_topic_evidence(scoped, topic)
        if evidence["excerpts"]:
            st.caption(f"从 {evidence['sample_size']} 条去重样本中选取代表文本。")
            st.text("关键词：" + ("、".join(evidence["keywords"]) or "暂无"))
            for excerpt in evidence["excerpts"]:
                _show_excerpt(excerpt)
        else:
            st.info("当前话题没有可展示的文本样本。")
    else:
        st.info("当前范围没有匹配记录，可调整日期或侧栏条件。")

    if snapshot["anomalies"]:
        with st.expander("查看异常日期明细"):
            st.dataframe([{"日期": row["date"], "舆情量": row["count"]}
                          for row in reversed(snapshot["anomalies"])], hide_index=True, width="stretch")
            day = st.selectbox("追溯异常日期", [row["date"] for row in reversed(snapshot["anomalies"])])
            trace = explain_day(frame, day, filters=filters)
            if trace["previous_date"] is None:
                st.info("数据未覆盖前一日，显示当日话题量。")
            else:
                st.caption(f"对比 {trace['previous_date']}，总量变化 {trace['change']:+d} 条。"
                           "话题增量用于定位核查方向。")
            st.dataframe([
                {"话题": row["topic"], "当日": row["count"],
                 "前一日": row["previous_count"], "增量": row["change"]}
                for row in trace["topics"]
            ], hide_index=True, width="stretch")

    _render_natural_question(frame, snapshot)

    st.markdown("#### 快捷问答")
    st.caption("使用当前研判范围，可查话题升温、异常日期、异常话题增量和简报。")
    example = st.selectbox("选择示例问题", EXAMPLES)
    custom = st.text_input("也可以输入一个问题", placeholder="例如：最近一个异常日，哪些话题增量最大？")
    response = answer_question(custom.strip() or example, snapshot, frame)
    if response["tool"] == "build_briefing":
        st.markdown(response["answer"])
    else:
        st.text(response["answer"])

    brief = build_briefing(snapshot)
    with st.expander("预览研判简报"):
        st.markdown(brief)
    md, js = st.columns(2)
    md.download_button("下载 Markdown 简报", brief, "opinion-brief.md", "text/markdown", on_click="ignore")
    js.download_button("下载 JSON 数据", json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False),
                       "opinion-analysis.json", "application/json", on_click="ignore")


def _render_natural_question(frame, snapshot):
    st.markdown("#### 自然语言追问")
    st.caption("可在问题里指定日期和平台。未指定的条件沿用本页筛选，"
               "「最近」和「上周」以数据最新日期为基准。")
    with st.form("natural_opinion_question"):
        question = st.text_input("输入研判问题", placeholder=EXAMPLE, max_chars=500)
        use_model = False
        if os.environ.get("DEEPSEEK_API_KEY"):
            use_model = st.checkbox("用 DeepSeek 理解问题",
                                    help="会发送问题和日期范围。上传数据、统计结果和原文留在本机。")
        submitted = st.form_submit_button("查询")
    if not submitted:
        return
    try:
        with st.spinner("正在解析问题并查找证据…"):
            response = answer_natural(question, snapshot, frame, use_model=use_model)
    except ValueError as exc:
        st.warning(str(exc))
        return
    st.text(response["answer"])
    for excerpt in response["evidence"]:
        _show_excerpt(excerpt)
