"""Streamlit presentation for the local opinion analysis workflow."""

import json

import pandas as pd
import streamlit as st

from analysis_engine import analyze_window, build_briefing, extract_topic_evidence
from opinion_agent import EXAMPLES, answer_question
from triage import explain_day


def render_analysis(frame, filters, threshold, sidebar_dates):
    st.subheader("智能研判")
    st.caption("数据来源：内置模拟数据。沿用侧栏的行业、平台、地域和预警阈值。")
    end = frame["日期"].max().normalize()
    presets = {"最近 7 天": 7, "最近 30 天": 30, "最近 90 天": 90}
    selection = st.radio("研判日期范围", [*presets, "侧栏日期"], horizontal=True)
    if selection == "侧栏日期":
        start, end = sidebar_dates
    else:
        start = end - pd.Timedelta(days=presets[selection] - 1)

    snapshot = analyze_window(frame, start, end, filters=filters, threshold=threshold)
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
            st.write("关键词：" + ("、".join(evidence["keywords"]) or "暂无"))
            for excerpt in evidence["excerpts"]:
                st.caption(f"{excerpt['date']} · {excerpt['platform']}")
                st.text(excerpt["text"])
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

    st.markdown("#### 舆情问答")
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
