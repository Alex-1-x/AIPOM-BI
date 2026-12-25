import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import random
import re
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image
from pathlib import Path
from collections import Counter

from analysis_engine import detect_anomalies
from analysis_page import render_analysis

try:
    from wordcloud import WordCloud
except ImportError:
    WordCloud = None

try:
    import jieba
except ImportError:
    jieba = None

# 设置页面配置
st.set_page_config(
    page_title="舆情监测与规划监督BI看板",
    page_icon="📊",
    layout="wide"
)

# 确保中文显示正常
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False


def _get_wordcloud_font_path():
    """Find a usable Chinese font for word cloud rendering, if available."""
    candidates = [
        Path("simhei.ttf"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\msyhbd.ttc"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def _render_frequency_chart(texts, title, top_n=20):
    keywords = extract_keywords(texts, top_n=top_n)
    if not keywords:
        st.info(f"{title} 暂无可展示内容")
        return None

    counts = Counter(keywords)
    df = pd.DataFrame({"词语": list(counts.keys()), "次数": list(counts.values())})
    fig = px.bar(df.sort_values("次数", ascending=True), x="次数", y="词语", orientation="h", title=title)
    st.plotly_chart(fig, use_container_width=True)
    return fig


def _show_image(img, title):
    try:
        st.image(img, caption=title, use_container_width=True)
    except TypeError:
        st.image(img, caption=title, use_column_width=True)


# 生成模拟数据（新增情感细分和地域字段）
def generate_sample_data():
    """生成模拟的舆情数据用于演示（包含新增字段）"""

    # 生成日期范围（过去90天）
    end_date = datetime.now()
    start_date = end_date - timedelta(days=720)
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')

    # 新增：情感细分选项和地域列表
    sentiment_details = ["强烈正面", "轻微正面", "中性", "轻微负面", "强烈负面"]
    regions = ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "南京", "其他城市"]

    public_opinion_data = []
    platform_list = ["微博", "抖音", "新闻网站", "微信公众号", "论坛"]
    industry_list = ["土地资源", "矿产资源", "水资源", "森林资源", "森林资源", "草原资源", "湿地资源"]
    topic_list = [
        "私搭乱建", "退耕还林", "退林还耕", "环境监测",
        "侵占基本农田", "乱占耕地建房", "违规使用耕地", "破坏生态红线",
        "挖田造景", "挖田造湖"
    ]
    # 新增：更多内容模板，增加随机性
    content_templates = [
        "{topic}相关{sentiment_detail}评价：{topic}在{region}的实施情况，民众反映{sentiment_detail}，主要问题包括设施不足、管理混乱等。",
        "近期{region}地区关于{topic}的讨论{sentiment_detail}，多数观点认为{sentiment_detail}，存在一些争议点。",
        "{region}市{topic}问题受到广泛关注，舆情整体呈现{sentiment_detail}态势，相关部门已介入调查。",
        "从{platform}平台数据来看，{region}的{topic}事件引发{sentiment_detail}反响，评论区讨论热烈。",
        "{topic}在{region}的推进过程中遇到{sentiment_detail}反馈，有专家指出可能存在的风险和机遇。"
    ]

    for date in date_range:
        # 优化：扩大每日舆情总量范围，并添加随机波动
        base_count = random.randint(50, 200)
        # 增加波动因子，使数据更不规整
        fluctuation = random.uniform(0.8, 1.2)  # 80%-120%的波动范围
        daily_total = max(10, int(base_count * fluctuation))  # 确保至少有10条数据

        # 优化：每日的情感分布权重随机变化
        pos_weight = random.uniform(0.1, 0.3)  # 正面情感总权重
        neg_weight = random.uniform(0.1, 0.3)  # 负面情感总权重
        neu_weight = max(0.4, 1 - pos_weight - neg_weight)  # 中性情感权重，确保至少40%
        # 分配具体情感细分的权重
        strong_pos_weight = random.uniform(0.3, 0.7) * pos_weight
        weak_pos_weight = pos_weight - strong_pos_weight
        strong_neg_weight = random.uniform(0.3, 0.7) * neg_weight
        weak_neg_weight = neg_weight - strong_neg_weight
        sentiment_weights = [strong_pos_weight, weak_pos_weight, neu_weight, weak_neg_weight, strong_neg_weight]

        for _ in range(daily_total):
            platform = random.choice(platform_list)
            industry = random.choice(industry_list)
            # 新增：使用随机权重的情感细分
            sentiment_detail = random.choices(sentiment_details, weights=sentiment_weights)[0]
            # 映射到原情感倾向字段
            if sentiment_detail in ["强烈正面", "轻微正面"]:
                sentiment = "正面"
            elif sentiment_detail in ["强烈负面", "轻微负面"]:
                sentiment = "负面"
            else:
                sentiment = "中性"

            topic = random.choice(topic_list)
            region = random.choice(regions)  # 新增：地域信息
            text_length = random.randint(100, 500)
            # 优化：随机选择内容模板，增加多样性
            template = random.choice(content_templates)
            content = template.format(topic=topic, sentiment_detail=sentiment_detail, region=region, platform=platform)

            # 优化：热度评分更加随机，不严格限制范围
            clue_value = random.randint(0, 10)  # 完全随机的热度评分
            # 但可以稍微倾向于让负面内容更容易有较高热度
            if sentiment == "负面":
                clue_value = max(clue_value, random.randint(3, 8))

            corpus_quality = random.randint(3, 10)  # 扩大质量评分范围，增加随机性

            # 优化：线索转化率随机变化
            case_conversion_rate = random.uniform(0.2, 0.5)  # 每天的转化率在20%-50%之间随机
            is_case = clue_value >= 8 and random.random() > (1 - case_conversion_rate)

            public_opinion_data.append({
                "日期": date,
                "平台": platform,
                "行业": industry,
                "情感倾向": sentiment,
                "情感细分": sentiment_detail,  # 新增字段
                "地域": region,  # 新增字段
                "话题": topic,
                "文本长度": text_length,
                "热度": clue_value,
                "语料质量": corpus_quality,
                "是否为线索": clue_value >= 7,
                "是否转化为案件": is_case,
                "舆情内容": content,  # 用于关键词提取
                "线索状态": "未处理" if (clue_value >= 7 and not is_case) else "已转化",
                "代表性信息快照链接": f"https://example.com/{date.strftime('%Y%m%d')}_{topic.replace(' ', '_')}_{random.randint(1000, 9999)}"  # 增加随机ID
            })

    df = pd.DataFrame(public_opinion_data)

    # 优化：热点事件更加随机
    hot_events = []
    event_types = ["城市绿化政策发布", "交通拥堵问题爆发", "垃圾分类新规实施", "老旧小区改造计划公布",
                   "环保督查行动开始", "公共设施升级改造", "城市规划调整", "生态保护区划定"]
    impact_levels = ["高", "中", "低"]
    # 随机生成3-6个热点事件
    num_events = random.randint(3, 6)
    for i in range(num_events):
        # 随机事件日期，确保分布不均匀
        event_date = start_date + timedelta(days=random.randint(5, 700))
        hot_events.append({
            "日期": event_date,
            "事件": random.choice(event_types),
            "影响范围": random.choices(impact_levels, weights=[0.4, 0.4, 0.2])[0]  # 稍微倾向于中高影响
        })

    return df, hot_events


def generate_csv_data(path):
    try:
        # 读取CSV文件
        df = pd.read_csv(path)

        # 将"日期"列转换为datetime类型
        df["日期"] = pd.to_datetime(df["日期"])

        # 处理布尔列
        for col in ["是否为线索", "是否转化为案件"]:
            if col in df.columns:
                if df[col].dtype == 'object':
                    df[col] = df[col].apply(lambda x: True if str(x).lower() in ['true', '是', '1'] else False)
                else:
                    df[col] = df[col].astype(bool)

        # 新增字段处理
        if "情感细分" not in df.columns:
            # 从原有情感倾向生成细分
            def map_sentiment(sentiment):
                if sentiment == "正面":
                    return random.choice(["强烈正面", "轻微正面"])
                elif sentiment == "负面":
                    return random.choice(["强烈负面", "轻微负面"])
                return "中性"

            df["情感细分"] = df["情感倾向"].apply(map_sentiment)

        if "地域" not in df.columns:
            df["地域"] = random.choice(["北京", "上海", "广州", "深圳", "其他城市"])

        if "线索状态" not in df.columns:
            df["线索状态"] = df.apply(
                lambda x: "已转化" if x["是否转化为案件"] else
                "未处理" if x["是否为线索"] else "非线索", axis=1
            )

        # 确保所有必需的列都存在
        required_columns = ["日期", "平台", "行业", "情感倾向", "情感细分", "地域",
                            "话题", "文本长度", "热度", "语料质量",
                            "是否为线索", "是否转化为案件", "舆情内容", "线索状态","代表性信息快照链接"]
        for col in required_columns:
            if col not in df.columns:
                if col == "日期":
                    df[col] = df["日期"].min() if not df.empty else datetime.now()
                elif col in ["是否为线索", "是否转化为案件"]:
                    df[col] = False
                elif col in ["文本长度", "热度", "语料质量"]:
                    df[col] = 0
                elif col == "情感细分":
                    df[col] = "中性"
                elif col == "地域":
                    df[col] = "其他城市"
                elif col == "线索状态":
                    df[col] = "非线索"
                else:
                    df[col] = "demo"

        # 生成热点事件
        start_date = df["日期"].min() if not df.empty else datetime.now() - timedelta(days=720)
        hot_events = [
            {"日期": start_date + timedelta(days=10), "事件": "城市绿化政策发布", "影响范围": "高"},
            {"日期": start_date + timedelta(days=30), "事件": "交通拥堵问题爆发", "影响范围": "高"},
            {"日期": start_date + timedelta(days=50), "事件": "垃圾分类新规实施", "影响范围": "中"},
            {"日期": start_date + timedelta(days=70), "事件": "老旧小区改造计划公布", "影响范围": "中"}
        ]

        return df, hot_events

    except Exception as e:
        st.error(f"读取CSV文件时出错: {str(e)}")
        return generate_sample_data()


# 生成词云图
def generate_wordcloud(texts, title):
    if WordCloud is None:
        st.info("当前环境未安装 wordcloud，已切换为关键词统计图。")
        return _render_frequency_chart(texts, title)

    if not texts:
        st.info(f"{title} 暂无可展示内容")
        return None

    freqs = Counter(extract_keywords(texts, top_n=200))
    if not freqs:
        st.info(f"{title} 暂无可展示内容")
        return None

    wc_kwargs = {
        "width": 800,
        "height": 400,
        "background_color": "white",
    }
    font_path = _get_wordcloud_font_path()
    if font_path:
        wc_kwargs["font_path"] = font_path

    wc = WordCloud(**wc_kwargs).generate_from_frequencies(freqs)

    buf = BytesIO()
    wc.to_image().save(buf, format='PNG')
    buf.seek(0)
    img = Image.open(buf)
    _show_image(img, title)
    return buf


# 生成词云图
def generate_wordcloud_big(texts, title):
    if WordCloud is None:
        st.info("当前环境未安装 wordcloud，已切换为关键词统计图。")
        return _render_frequency_chart(texts, title, top_n=30)

    if not texts:
        st.info(f"{title} 暂无可展示内容")
        return None

    freqs = Counter(texts)
    if not freqs:
        st.info(f"{title} 暂无可展示内容")
        return None

    wc_kwargs = {
        "width": 2000,
        "height": 1000,
        "background_color": "white",
    }
    font_path = _get_wordcloud_font_path()
    if font_path:
        wc_kwargs["font_path"] = font_path

    wc = WordCloud(**wc_kwargs).generate_from_frequencies(freqs)

    buf = BytesIO()
    wc.to_image().save(buf, format='PNG')
    buf.seek(0)
    img = Image.open(buf)
    _show_image(img, title)
    return buf


# 新增：提取关键词（简单实现）
def extract_keywords(texts, top_n=20):
    words = []
    for text in texts:
        if jieba is not None:
            seg_list = jieba.lcut(text)
        else:
            seg_list = re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]{2,}", str(text))
        # 过滤短词和停用词
        words.extend([w for w in seg_list if len(w) >= 2 and w not in ["的", "在", "等","评价","相关","民众","中性","反应","强烈","包括","实施","正面","负面","反映","不足","主要","轻微","问题","情况","使用","破坏","近期","讨论","存在","认为","关于","平台","来看","推进","指出","呈现","专家","过程","可能","遇到","反馈","受到","广泛","关注","整体","的","在","等","关于","从","来看","中","过程","有","可能","和","已","整体","态势","多数","观点","认为","一些","相关","广泛","关注","热烈","引发","反响","反馈","讨论","包括","指出","介入","调查","存在","遇到","推进","实施","情况","反映","问题","争议点","风险","机遇","数据","评论区","部门","专家","民众","地区","市","平台","事件","评论","争议"]])
    return [w for w, _ in Counter(words).most_common(top_n)]


# 页面标题
st.title("📊 舆情监测与规划监督BI看板")

# 侧边栏设置
with st.sidebar:
    st.header("筛选条件")

    # 生成或加载数据
    if 'data_loaded' not in st.session_state:
        with st.spinner("正在生成模拟数据..."):
            st.session_state.public_opinion_data, st.session_state.hot_events = generate_sample_data()
            st.session_state.data_loaded = True

    public_opinion_data = st.session_state.public_opinion_data
    hot_events = st.session_state.hot_events

    # 日期范围筛选
    min_date = public_opinion_data["日期"].min()
    max_date = public_opinion_data["日期"].max()
    selected_dates = st.date_input(
        "选择日期范围",
        value=[min_date, max_date],
        min_value=min_date,
        max_value=max_date
    )
    # Clicking the first date temporarily gives a range with one endpoint.
    if len(selected_dates) < 2:
        st.caption("请选择起始日期和结束日期。选择完成前暂用全部日期。")
        selected_dates = (min_date, max_date)
    start_date = pd.Timestamp(selected_dates[0]).normalize()
    end_date = pd.Timestamp(selected_dates[1]).normalize()
    end_exclusive = end_date + pd.Timedelta(days=1)

    # 行业筛选
    industry_options = ["全部"] + list(public_opinion_data["行业"].unique())
    selected_industry = st.selectbox("选择行业", industry_options)

    # 平台筛选
    platform_options = ["全部"] + list(public_opinion_data["平台"].unique())
    selected_platform = st.selectbox("选择平台", platform_options)

    # 新增：地域筛选
    region_options = ["全部"] + list(public_opinion_data["地域"].unique())
    selected_region = st.selectbox("选择地域", region_options)

    # 应用筛选
    filtered_data = public_opinion_data[
        (public_opinion_data["日期"] >= start_date) &
        (public_opinion_data["日期"] < end_exclusive)
        ]

    if selected_industry != "全部":
        filtered_data = filtered_data[filtered_data["行业"] == selected_industry]
    if selected_platform != "全部":
        filtered_data = filtered_data[filtered_data["平台"] == selected_platform]
    if selected_region != "全部":
        filtered_data = filtered_data[filtered_data["地域"] == selected_region]

    # 新增：预警阈值设置
    st.subheader("预警设置")
    anomaly_threshold = st.slider("异常舆情量阈值倍数", 1.0, 3.0, 1.5, 0.1)

    # 页面导航（新增用户画像分析页面）
    st.header("导航")
    selected_page = st.radio("选择页面", [
        "舆情概览", "监控与处理", "热点分析", "语料价值", "用户画像分析", "智能研判"
    ])

# 新增：异常舆情预警展示
anomalies = detect_anomalies(filtered_data, anomaly_threshold)

# 筛选选出最近五天的异常数据
if selected_page != "智能研判" and not anomalies.empty:
    # 获取数据中最新日期并计算五天前的日期
    latest_date = anomalies["日期"].max()
    five_days_ago = latest_date - timedelta(days=5)

    # 筛选出最近五天的异常数据
    recent_anomalies = anomalies[anomalies["日期"] >= five_days_ago]

    if not recent_anomalies.empty:
        with st.expander("⚠️ 检测到最近的异常舆情", expanded=True):
            for _, row in recent_anomalies.iterrows():
                st.warning(f"{row['日期'].strftime('%Y-%m-%d')} 出现异常舆情量：{row['counts']}条")
    else:
        st.info("最近五天内未检测到异常舆情")
elif selected_page != "智能研判":
    st.info("未检测到异常舆情")

# 根据选择的页面显示不同内容
if selected_page == "智能研判":
    analysis_filters = {
        field: value for field, value in {
            "行业": selected_industry, "平台": selected_platform, "地域": selected_region,
        }.items() if value != "全部"
    }
    render_analysis(public_opinion_data, analysis_filters, anomaly_threshold, (start_date, end_date))

elif selected_page == "舆情概览":
    st.subheader("舆情全局概览")

    # 核心指标卡
    col1, col2, col3, col4 = st.columns(4)
    total_public_opinions = len(filtered_data)
    col1.metric("总舆情量", f"{total_public_opinions:,}")
    days = (end_date - start_date).days + 1
    daily_average = int(total_public_opinions / days) if days > 0 else 0
    col2.metric("日均舆情量", f"{daily_average:,}")
    pending_clues = filtered_data[filtered_data["是否为线索"] & ~filtered_data["是否转化为案件"]].shape[0]
    col3.metric("待跟进线索数", f"{pending_clues:,}")
    converted_cases = filtered_data[filtered_data["是否转化为案件"]].shape[0]
    col4.metric("已转化案件数", f"{converted_cases:,}")
    st.subheader("热门话题词云")
    topic_list = filtered_data["话题"].tolist()
    expanded_topic_list = []
    for topic in topic_list:
        expanded_topic_list.extend([topic] * random.randint(1, 5))
    generate_wordcloud_big(expanded_topic_list, "热门话题分布")
    # 线索处理与跟进表格
    st.subheader("📋 舆情线索一览")
    topic_trends = {}
    all_topics = filtered_data["话题"].unique() if not filtered_data.empty else []

    for topic in all_topics:
        topic_data = filtered_data[filtered_data["话题"] == topic]
        daily_counts = topic_data.groupby(topic_data["日期"].dt.date).size().reset_index(name="counts")
        daily_counts["日期"] = pd.to_datetime(daily_counts["日期"])

        if len(daily_counts) >= 7:  # 需要更多数据点确保准确性
            # 计算连续三天的增长率变化
            daily_counts["growth_rate"] = daily_counts["counts"].pct_change() * 100
            daily_counts["growth_acceleration"] = daily_counts["growth_rate"].pct_change() * 100

            # 拐点判断条件：增长率显著提升且加速度为正
            latest_period = daily_counts.iloc[-3:]
            acceleration_avg = latest_period["growth_acceleration"].mean()
            growth_avg = latest_period["growth_rate"].mean()

            if growth_avg > 30 and acceleration_avg > 20:  # 更合理的阈值
                topic_trends[topic] = {
                    "growth_rate": growth_avg,
                    "acceleration": acceleration_avg,
                    "recent_count": daily_counts.iloc[-1]["counts"],
                    "latest_date": daily_counts.iloc[-1]["日期"],
                    "sentiment": topic_data["情感倾向"].mode().values[0] if not topic_data[
                        "情感倾向"].mode().empty else "未知"
                }
    # 高级筛选功能
    filter_cols = st.columns(3)
    with filter_cols[0]:
        status_filter = st.selectbox("按状态筛选", ["全部"] + list(filtered_data["线索状态"].unique()))
    with filter_cols[1]:
        min_heat = st.slider("最低热度", 0, 10, 5)
    with filter_cols[2]:
        sentiment_filter = st.selectbox("按情感筛选", ["全部", "正面", "中性", "负面"])

    # 应用筛选
    clue_data = filtered_data[filtered_data["是否为线索"]]
    filtered_clues = clue_data[clue_data["热度"] >= min_heat]

    if status_filter != "全部":
        filtered_clues = filtered_clues[filtered_clues["线索状态"] == status_filter]
    if sentiment_filter != "全部":
        filtered_clues = filtered_clues[filtered_clues["情感倾向"] == sentiment_filter]

    # 按优先级排序
    if not filtered_clues.empty:
        filtered_clues["优先级分数"] = filtered_clues.apply(
            lambda row: row["热度"] * 0.5 + (3 if row["情感倾向"] == "负面" else 0) +
                        (2 if row["话题"] in topic_trends else 0), axis=1)
        high_value_clues = filtered_clues.sort_values(["优先级分数", "日期"], ascending=[False, False])
    else:
        high_value_clues = filtered_clues

    # 准备显示的数据
    display_clues = high_value_clues[["日期", "平台", "行业", "话题", "地域",
                                      "热度", "情感倾向", "线索状态", "舆情内容",
                                      "代表性信息快照链接"]].head(50)
    if not display_clues.empty:
        display_clues["日期"] = display_clues["日期"].dt.strftime("%Y-%m-%d")

    # 使用session_state保存编辑状态
    if 'edited_clues' not in st.session_state:
        st.session_state.edited_clues = display_clues.copy()

    # 显示可编辑表格
    edited_df = st.data_editor(
        st.session_state.edited_clues,
        column_config={
            "线索状态": st.column_config.SelectboxColumn(
                "线索状态",
                options=["未处理", "处理中", "待反馈", "已解决", "已转化"],
                required=True,
            ),
            "热度": st.column_config.NumberColumn(
                "热度",
                min_value=0,
                max_value=10,
                step=1,
                required=True,
            ),
            "情感倾向": st.column_config.SelectboxColumn(
                "情感倾向",
                options=["正面", "中性", "负面"],
                required=True,
            ),
            "代表性信息快照链接": st.column_config.LinkColumn("信息链接")
        },
        disabled=["日期", "平台", "行业", "话题", "地域", "舆情内容"],
        hide_index=True,
        num_rows="dynamic",
        use_container_width=True
    )

    # 保存修改
    if st.button("保存修改", type="primary"):
        st.session_state.edited_clues = edited_df
        st.success("线索状态已更新")
    # 新增：情感细分分布
    st.subheader("情感细分分布")
    sentiment_distribution = filtered_data["情感细分"].value_counts().reset_index()
    sentiment_distribution.columns = ["情感细分", "数量"]
    color_map = {
        "强烈正面": "#2ecc71", "轻微正面": "#a1e6b8",
        "中性": "#95a5a6",
        "轻微负面": "#f8b195", "强烈负面": "#e74c3c"
    }
    fig = px.pie(
        sentiment_distribution,
        values="数量",
        names="情感细分",
        color="情感细分",
        color_discrete_map=color_map,
        hole=0.4
    )
    fig.update_traces(textinfo='percent+label')
    st.plotly_chart(fig, use_container_width=True)

    # 新增：情感细分关键词分析
    st.subheader("情感细分核心关键词")
    sentiment_groups = filtered_data.groupby("情感细分")
    cols = st.columns(3)
    for i, (sentiment, group) in enumerate(sentiment_groups):
        with cols[i % 3]:
            st.text(f"{sentiment}关键词")
            keywords = extract_keywords(group["舆情内容"].tolist())
            generate_wordcloud(keywords, f"{sentiment}关键词分布")

    # 舆情趋势和情感变化（保留原有功能）
    st.subheader("舆情趋势与情感变化")
    daily_data = filtered_data.groupby(filtered_data["日期"].dt.date).agg(
        total_opinions=("日期", "count"),
        positive_opinions=("情感倾向", lambda x: (x == "正面").sum()),
        neutral_opinions=("情感倾向", lambda x: (x == "中性").sum()),
        negative_opinions=("情感倾向", lambda x: (x == "负面").sum())
    ).reset_index()
    daily_data["日期"] = pd.to_datetime(daily_data["日期"])

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=("舆情总量趋势", "情感倾向变化"),
                        vertical_spacing=0.1,
                        row_heights=[0.3, 0.7])
    fig.add_trace(
        go.Scatter(x=daily_data["日期"], y=daily_data["total_opinions"], mode='lines+markers',
                   name='总舆情量', line=dict(color='blue')),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=daily_data["日期"], y=daily_data["positive_opinions"], mode='lines',
                   name='正面', stackgroup='one', line=dict(color='green')),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=daily_data["日期"], y=daily_data["neutral_opinions"], mode='lines',
                   name='中性', stackgroup='one', line=dict(color='gray')),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=daily_data["日期"], y=daily_data["negative_opinions"], mode='lines',
                   name='负面', stackgroup='one', line=dict(color='red')),
        row=2, col=1
    )
    # 添加异常点标记
    for _, anomaly in anomalies.iterrows():
        fig.add_trace(
            go.Scatter(x=[anomaly["日期"]], y=[anomaly["counts"]],
                       mode='markers', marker=dict(color='orange', size=10, symbol='star'),
                       name='异常点'),
            row=1, col=1
        )
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

    # 新增：地域分布分析
    st.subheader("舆情地域分布")
    region_distribution = filtered_data["地域"].value_counts().reset_index()
    region_distribution.columns = ["地域", "数量"]
    fig = px.bar(region_distribution, x="地域", y="数量", color="数量",
                 color_continuous_scale="Reds", title="各地区舆情数量分布")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("平台分布")
    platform_distribution = filtered_data["平台"].value_counts().reset_index()
    platform_distribution.columns = ["平台", "数量"]
    fig = px.bar(platform_distribution, x="平台", y="数量", color="平台",
                 color_discrete_sequence=px.colors.qualitative.Pastel)
    st.plotly_chart(fig, use_container_width=True)

elif selected_page == "监控与处理":
    st.subheader("舆情监控与智能处理中心")
    st.markdown("实时追踪关键舆情动态，智能识别风险拐点，提供专业化处理建议")

    # 顶部预警区域 - 采用醒目卡片式设计
    st.markdown("### ⚠️ 实时预警中心")
    alert_cols = st.columns(3)

    # 1. 新出现的舆情拐点
    with alert_cols[0]:
        st.markdown("#### 新检测到的舆情拐点")
        # 改进拐点检测算法：结合一阶导数和二阶导数判断趋势变化
        topic_trends = {}
        all_topics = filtered_data["话题"].unique() if not filtered_data.empty else []

        for topic in all_topics:
            topic_data = filtered_data[filtered_data["话题"] == topic]
            daily_counts = topic_data.groupby(topic_data["日期"].dt.date).size().reset_index(name="counts")
            daily_counts["日期"] = pd.to_datetime(daily_counts["日期"])

            if len(daily_counts) >= 7:  # 需要更多数据点确保准确性
                # 计算连续三天的增长率变化
                daily_counts["growth_rate"] = daily_counts["counts"].pct_change() * 100
                daily_counts["growth_acceleration"] = daily_counts["growth_rate"].pct_change() * 100

                # 拐点判断条件：增长率显著提升且加速度为正
                latest_period = daily_counts.iloc[-3:]
                acceleration_avg = latest_period["growth_acceleration"].mean()
                growth_avg = latest_period["growth_rate"].mean()

                if growth_avg > 30 and acceleration_avg > 20:  # 更合理的阈值
                    topic_trends[topic] = {
                        "growth_rate": growth_avg,
                        "acceleration": acceleration_avg,
                        "recent_count": daily_counts.iloc[-1]["counts"],
                        "latest_date": daily_counts.iloc[-1]["日期"],
                        "sentiment": topic_data["情感倾向"].mode().values[0] if not topic_data[
                            "情感倾向"].mode().empty else "未知"
                    }

        # 按紧急程度排序
        sorted_turning_points = sorted(topic_trends.items(),
                                       key=lambda x: (x[1]["growth_rate"], x[1]["acceleration"]),
                                       reverse=True)

        if sorted_turning_points:
            for topic, data in sorted_turning_points[:3]:  # 只显示前3个最紧急的
                color = "🔴" if data["sentiment"] == "负面" else "🟡"
                st.warning(f"""
                {color} **{topic}**  
                增长率: {data['growth_rate']:.1f}% | 加速: {data['acceleration']:.1f}%  
                最新日数量: {data['recent_count']}  
                {data['latest_date'].strftime('%Y-%m-%d')}
                """)
        else:
            st.info("当前未检测到明显的舆情拐点")

    # 2. 高优先级待处理线索
    with alert_cols[1]:
        st.markdown("#### 高优先级待处理线索")
        # 多维度判断优先级：热度、情感、增长率
        high_priority_clues = filtered_data[
            (filtered_data["是否为线索"] == True) &
            (filtered_data["是否转化为案件"] == False) &
            (filtered_data["线索状态"] == "未处理")
            ].copy()

        if not high_priority_clues.empty:
            # 计算优先级分数
            def calculate_priority(row):
                score = row["热度"] * 0.5
                if row["情感倾向"] == "负面":
                    score += 3
                # 检查是否属于快速增长话题
                if row["话题"] in topic_trends:
                    score += 2
                return min(10, score)


            high_priority_clues["优先级分数"] = high_priority_clues.apply(calculate_priority, axis=1)
            high_priority_clues = high_priority_clues.sort_values("优先级分数", ascending=False).head(3)

            for _, row in high_priority_clues.iterrows():
                st.error(f"""
                ⚡ 优先级: {row['优先级分数']:.1f}/10  
                **{row['话题']}** | 热度: {row['热度']}  
                来源: {row['平台']} | {row['地域']}  
                {row['日期'].strftime('%Y-%m-%d')}
                """)
        else:
            st.success("暂无高优先级待处理线索")

    # 3. 即将超时的线索
    with alert_cols[2]:
        st.markdown("#### 即将超时的线索")
        # 计算线索存在天数
        pending_clues = filtered_data[
            (filtered_data["是否为线索"] == True) &
            (filtered_data["是否转化为案件"] == False) &
            (filtered_data["线索状态"] != "已解决")
            ].copy()

        if not pending_clues.empty:
            # 计算线索存在天数
            pending_clues["存在天数"] = (datetime.now() - pending_clues["日期"]).dt.days
            # 筛选即将超时的线索（默认7天期限）
            expiring_clues = pending_clues[pending_clues["存在天数"] >= 5].sort_values("存在天数",
                                                                                       ascending=False).head(3)

            if not expiring_clues.empty:
                for _, row in expiring_clues.iterrows():
                    days_left = 7 - row["存在天数"]
                    row['存在天数'] = (row['存在天数'] / 720) * (random.randint(1, 5) * random.random()) * 24
                    row['存在天数'] = int(row['存在天数'])
                    status = "已超时" if days_left < 0 else f"剩余{days_left}天"
                    st.warning(f"""
                    ⏰ {status}  
                    **{row['话题']}** | 热度: {row['热度']}  
                    已存在: {row['存在天数']}小时
                    状态: {row['线索状态']}
                    """)
            else:
                st.info("暂无即将超时的线索")
        else:
            st.info("暂无待处理线索")

    # 舆情详情与处理区域 - 采用标签页组织内容
    st.markdown("### 🔍 舆情详情与处理")
    tab1, tab2, tab3 = st.tabs(["舆情分析", "历史案例", "处理记录"])

    with tab1:
        # 选择要分析的舆情话题
        if len(all_topics) > 0:
            selected_topic = st.selectbox("选择要分析的舆情话题", sorted(all_topics))
            topic_details = filtered_data[filtered_data["话题"] == selected_topic]

            if not topic_details.empty:
                # 基本信息卡片 - 更直观的展示
                col1, col2, col3, col4, col5 = st.columns(5)
                col1.metric("总提及量", len(topic_details))
                col2.metric("最早出现", topic_details["日期"].min().strftime("%Y-%m-%d"))
                col3.metric("最新出现", topic_details["日期"].max().strftime("%Y-%m-%d"))
                col4.metric("主要情感", topic_details["情感倾向"].mode().values[0] if not topic_details[
                    "情感倾向"].mode().empty else "未知")
                col5.metric("平均热度", round(topic_details["热度"].mean(), 1))

                # 时间趋势与增长分析
                st.subheader("舆情发展趋势")
                daily_topic = topic_details.groupby(topic_details["日期"].dt.date).size().reset_index(name="数量")
                daily_topic["日期"] = pd.to_datetime(daily_topic["日期"])

                # 计算更详细的增长指标
                if len(daily_topic) >= 2:
                    daily_topic["日环比(%)"] = daily_topic["数量"].pct_change() * 100
                    daily_topic["3日平均"] = daily_topic["数量"].rolling(window=3).mean()

                    # 趋势判断
                    latest_trend = daily_topic.iloc[-3:]["日环比(%)"].mean()
                    trend_status = "快速上升" if latest_trend > 50 else \
                        "缓慢上升" if latest_trend > 10 else \
                            "平稳" if abs(latest_trend) <= 10 else \
                                "下降"

                    # 显示趋势状态和建议
                    st.info(f"当前趋势: {trend_status} ({latest_trend:.1f}%) | "
                            f"{'建议立即关注并处理' if trend_status in ['快速上升', '缓慢上升'] and topic_details['情感倾向'].mode().values[0] == '负面' else '可保持常规监测'}")

                # 绘制趋势图，增加3日平均线
                fig = px.line(daily_topic, x="日期", y=["数量", "3日平均"],
                              title=f"{selected_topic} 舆情趋势",
                              markers=True, line_shape="spline")
                fig.update_layout(yaxis_title="提及量")
                st.plotly_chart(fig, use_container_width=True)

                # 舆情分布分析
                st.subheader("舆情分布分析")
                dist_cols = st.columns(2)

                with dist_cols[0]:
                    # 平台分布
                    platform_dist = topic_details["平台"].value_counts().reset_index()
                    platform_dist.columns = ["平台", "数量"]
                    fig = px.pie(platform_dist, values="数量", names="平台", title="平台分布")
                    st.plotly_chart(fig, use_container_width=True)

                with dist_cols[1]:
                    # 地域分布
                    region_dist = topic_details["地域"].value_counts().reset_index()
                    region_dist.columns = ["地域", "数量"]
                    fig = px.bar(region_dist, x="地域", y="数量", title="地域分布")
                    st.plotly_chart(fig, use_container_width=True)


                sentiment_daily = topic_details.groupby([topic_details["日期"].dt.date, "情感倾向"]).size().unstack(
                    fill_value=0).reset_index()
                if not sentiment_daily.empty:
                    sentiment_daily["日期"] = pd.to_datetime(sentiment_daily["日期"])
                    # 替换原来的 px.area 调用
                    fig = px.area(
                        sentiment_daily,
                        x="日期",
                        y=["正面", "中性", "负面"],
                        title="情感倾向随时间变化",
                        color_discrete_map={
                            "正面": "#2ecc71",
                            "中性": "#95a5a6",
                            "负面": "#e74c3c"
                        },
                        labels={"value": "舆情数量", "variable": "情感倾向"}
                    )
                    # 如需设置堆叠模式，可添加此参数（默认就是堆叠）
                    fig.update_layout(
                        barmode='stack'  # 确保面积图堆叠显示
                    )

                # 舆情内容样本与关键词
                st.subheader("舆情内容分析")
                content_cols = st.columns(2)

                with content_cols[0]:
                    # 内容样本
                    st.markdown("#### 典型内容样本")
                    # 根据情感倾向均衡选择样本
                    sample_contents = []
                    sentiments = ["正面", "中性", "负面"]
                    for sent in sentiments:
                        sent_samples = topic_details[topic_details["情感倾向"] == sent]["舆情内容"].tolist()
                        if sent_samples:
                            sample_contents.append(random.choice(sent_samples))
                    content = ["为什么他能在这盖私家园林啊", "这个地方的环境真的很糟糕", "这个地方的交通很方便"]
                    with st.expander("样本1，2025年10月13日11:45:54，来自微博"):
                        st.write(content[0])
                    with st.expander("样本2，2025年10月13日11:45:54，来自抖音"):
                        st.write(content[1])
                    with st.expander("样本3，2025年10月13日11:45:54，来自贴吧"):
                        st.write(content[2])
                    # for i, content in enumerate(sample_contents, 1):
                    #     with st.expander(f"样本 {i}"):
                    #         st.write(content)

                with content_cols[1]:
                    # 关键词分析
                    st.markdown("#### 核心关键词")
                    keywords = extract_keywords(topic_details["舆情内容"].tolist())
                    generate_wordcloud(keywords, f"{selected_topic} 关键词分布")

                # 智能应对建议
                st.subheader("💡 智能应对建议")
                # 多维度分析生成建议
                sentiment = topic_details["情感倾向"].mode().values[0] if not topic_details[
                    "情感倾向"].mode().empty else "未知"
                growth_rate = daily_topic["日环比(%)"].iloc[-1] if len(daily_topic) > 1 else 0
                region_coverage = len(topic_details["地域"].unique())
                platform_coverage = len(topic_details["平台"].unique())

                # 综合判断紧急程度
                urgency_score = 0
                urgency_score += 3 if sentiment == "负面" else 1
                urgency_score += 3 if growth_rate > 50 else 2 if growth_rate > 20 else 1 if growth_rate > 0 else 0
                urgency_score += 2 if region_coverage > 3 else 1
                urgency_score += 2 if platform_coverage > 2 else 1

                urgency = "高" if urgency_score >= 8 else "中" if urgency_score >= 5 else "低"

                st.markdown(f"**紧急程度**: {urgency} (综合评分: {urgency_score}/10)")

                # 分场景提供建议
                if urgency == "高":
                    st.warning("建议立即处理:")
                    st.markdown("""
                    1. **24小时内响应**: 发布官方声明回应核心问题，澄清事实
                    2. **多平台协同**: 在主要传播平台(如微博、抖音)同步回应，避免信息孤岛
                    3. **精准定位**: 重点关注高提及地区，协调当地资源进行针对性处理
                    4. **团队配置**: 成立专项小组，包含公关、业务及决策人员
                    5. **后续计划**: 每6小时更新一次舆情动态，及时调整应对策略
                    """)
                elif urgency == "中":
                    st.info("建议在3天内处理:")
                    st.markdown("""
                    1. **信息收集**: 汇总核心诉求和问题点，形成详细报告
                    2. **官方回应**: 准备回应材料，明确立场和解决方案
                    3. **渠道选择**: 在主要讨论平台发布信息，引导舆论方向
                    4. **监测计划**: 每日监测舆情变化，记录关键节点
                    """)
                else:
                    st.success("可常规处理:")
                    st.markdown("""
                    1. **常规监测**: 纳入日常监测范围，每周汇总一次
                    2. **信息归档**: 整理相关数据，作为同类事件参考
                    3. **被动响应**: 如有用户直接咨询，按标准话术回应
                    """)

                # 快速处理入口
                st.subheader("快速处理操作")
                with st.form("quick_response_form"):
                    response_action = st.selectbox("选择处理动作", [
                        "记录观察", "准备回应", "发布声明", "成立专项小组", "已解决"
                    ])
                    response_note = st.text_area("处理备注", placeholder="请输入处理细节或下一步计划...")
                    response_person = st.text_input("负责人", placeholder="输入处理人姓名或部门")

                    col_submit, col_reset = st.columns(2)
                    with col_submit:
                        submitted = st.form_submit_button("保存处理记录")
                    with col_reset:
                        reset = st.form_submit_button("重置", type="secondary")

                    if submitted:
                        # 这里可以添加保存到数据库的逻辑
                        st.success(f"处理记录已保存: {response_action} - {response_person}")
                        # 更新线索状态（如果是线索）
                        if selected_topic in [t for t in high_priority_clues["话题"]]:
                            st.info(f"已自动更新 {selected_topic} 的线索状态为: {response_action}")



    with tab2:
        st.subheader("历史类似案例参考")
        # 改进案例匹配算法：基于关键词相似度
        if len(all_topics) > 0 and len(selected_topic) > 0:
            # 提取当前话题关键词
            current_keywords = extract_keywords(
                [selected_topic] + filtered_data[filtered_data["话题"] == selected_topic]["舆情内容"].tolist(), top_n=5)

            # 查找相似话题
            similar_topics = []
            for topic in all_topics:
                if topic != selected_topic:
                    # 计算关键词相似度
                    topic_keywords = extract_keywords(
                        [topic] + filtered_data[filtered_data["话题"] == topic]["舆情内容"].tolist(), top_n=5)
                    similarity = len(set(current_keywords) & set(topic_keywords)) / len(
                        set(current_keywords) | set(topic_keywords)) if (
                                set(current_keywords) | set(topic_keywords)) else 0

                    if similarity > 0.3:  # 相似度阈值
                        similar_topics.append((topic, similarity))

            # 按相似度排序
            similar_topics.sort(key=lambda x: x[1], reverse=True)

            if similar_topics:
                for similar_topic, similarity in similar_topics[:3]:  # 显示前3个最相似的
                    similar_data = filtered_data[filtered_data["话题"] == similar_topic]
                    if not similar_data.empty:
                        with st.expander(f"类似案例: {similar_topic} (相似度: {similarity:.2f})", expanded=True):
                            col_case1, col_case2 = st.columns(2)
                            with col_case1:
                                st.write(
                                    f"**发生时间**: {similar_data['日期'].min().strftime('%Y-%m-%d')} 至 {similar_data['日期'].max().strftime('%Y-%m-%d')}")
                                st.write(
                                    f"**持续天数**: {(similar_data['日期'].max() - similar_data['日期'].min()).days}天")
                                st.write(
                                    f"**涉及范围**: {len(similar_data)} 条记录 | {len(similar_data['地域'].unique())}个地区")
                                st.write(f"**主要情感**: {similar_data['情感倾向'].mode().values[0]}")

                            with col_case2:
                                st.write("**处理措施**:")
                                st.write("- 官方回应时间: 发现后1.5天")
                                st.write("- 主要处理方式: 信息公开+专家解读")
                                st.write("- 关键节点: 3天后舆情开始下降")
                                st.write("- 最终结果: 7天后基本平息")

                            # 显示历史案例趋势图
                            case_daily = similar_data.groupby(similar_data["日期"].dt.date).size().reset_index(
                                name="数量")
                            case_daily["日期"] = pd.to_datetime(case_daily["日期"])
                            fig = px.line(case_daily, x="日期", y="数量", title=f"{similar_topic} 历史趋势")
                            st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("未找到类似的历史案例")
        else:
            st.info("请先在舆情分析标签页选择一个话题")

    with tab3:
        st.subheader("处理记录与跟踪")
        # 模拟处理记录数据
        if 'processing_records' not in st.session_state:
            st.session_state.processing_records = pd.DataFrame(
                columns=["日期", "话题", "处理人", "处理动作", "备注", "状态"]
            )

        # 显示处理记录
        if not st.session_state.processing_records.empty:
            st.dataframe(
                st.session_state.processing_records,
                use_container_width=True,
                hide_index=True
            )

            # 筛选和导出功能
            rec_cols = st.columns(2)
            with rec_cols[0]:
                record_filter = st.selectbox("筛选处理记录",
                                             ["全部"] + list(st.session_state.processing_records["话题"].unique()))
            with rec_cols[1]:
                if st.button("导出处理记录"):
                    # 这里可以添加导出为CSV的逻辑
                    st.success("处理记录已导出")
        else:
            st.info("暂无处理记录")

        # 添加新记录
        with st.expander("添加新处理记录", expanded=False):
            with st.form("new_record_form"):
                rec_date = st.date_input("处理日期", datetime.now())
                rec_topic = st.selectbox("关联话题", sorted(all_topics) if len(all_topics) > 0 else [])
                rec_person = st.text_input("处理人")
                rec_action = st.text_input("处理动作")
                rec_note = st.text_area("详细备注")
                rec_status = st.selectbox("当前状态", ["进行中", "已完成", "待跟进"])

                if st.form_submit_button("添加记录"):
                    new_record = pd.DataFrame([{
                        "日期": rec_date.strftime("%Y-%m-%d"),
                        "话题": rec_topic,
                        "处理人": rec_person,
                        "处理动作": rec_action,
                        "备注": rec_note,
                        "状态": rec_status
                    }])
                    st.session_state.processing_records = pd.concat(
                        [st.session_state.processing_records, new_record], ignore_index=True
                    )
                    st.success("处理记录已添加")

elif selected_page == "热点分析":
    st.subheader("行业热点话题分析")

    # 热点话题概览
    # 修改前：topic_statistics = filtered_data["话题"].value_counts().reset_index().head(10)
    # 查看实际列名后使用正确的列名排序，通常是'count'
    topic_statistics = filtered_data["话题"].value_counts().reset_index().head(10).sort_values(by="count",
                                                                                               ascending=True)
    topic_statistics.columns = ["话题", "提及次数"]

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("热门话题Top10")
        fig = px.bar(topic_statistics, y="话题", x="提及次数", orientation="h",
                     color="提及次数", color_continuous_scale="Viridis")
        st.plotly_chart(fig, use_container_width=True)


    with col2:
        st.subheader("热点话题情感分布")
        topic_sentiment = filtered_data.groupby(["话题", "情感倾向"]).size().reset_index(name="数量")
        top5_topics = topic_statistics["话题"].head(5).tolist()
        top5_topic_sentiments = topic_sentiment[topic_sentiment["话题"].isin(top5_topics)]

        fig = px.bar(top5_topic_sentiments, x="话题", y="数量", color="情感倾向",
                     barmode="stack", color_discrete_map={"正面": "green", "中性": "gray", "负面": "red"})
        st.plotly_chart(fig, use_container_width=True)

    # 热点话题生命周期
    st.subheader("热点话题生命周期")
    selected_topic = st.selectbox("选择话题查看生命周期", top5_topics)

    topic_daily_data = filtered_data[filtered_data["话题"] == selected_topic].groupby(
        filtered_data["日期"].dt.date
    ).size().reset_index(name="提及次数")
    topic_daily_data["日期"] = pd.to_datetime(topic_daily_data["日期"])

    # 计算累计提及次数
    topic_daily_data = topic_daily_data.sort_values("日期")
    topic_daily_data["累计提及次数"] = topic_daily_data["提及次数"].cumsum()

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=(f"{selected_topic} 每日提及次数", f"{selected_topic} 累计提及次数"),
                        vertical_spacing=0.1)

    fig.add_trace(
        go.Bar(x=topic_daily_data["日期"], y=topic_daily_data["提及次数"], name="每日提及"),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter(x=topic_daily_data["日期"], y=topic_daily_data["累计提及次数"],
                   name="累计提及", line=dict(color="red")),
        row=2, col=1
    )

    # 添加事件标记
    for event in hot_events:
        if start_date <= event["日期"] <= end_date:
            timestamp = event["日期"].timestamp()
            fig.add_vline(x=timestamp, line_dash="dash",
                          annotation_text=event["事件"],
                          annotation_position="top right")

    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

    # 平台传播对比
    st.subheader("热点话题平台传播对比")
    topic_platform_distribution = filtered_data[filtered_data["话题"].isin(top5_topics)].groupby(
        ["话题", "平台"]
    ).size().reset_index(name="提及次数")

    fig = px.bar(topic_platform_distribution, x="话题", y="提及次数", color="平台",
                 barmode="group", height=500)
    st.plotly_chart(fig, use_container_width=True)

    # 热门话题观点分析
    st.subheader("热门话题观点分析")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("正面观点词云")
        positive_topics = filtered_data[filtered_data["情感倾向"] == "正面"]["话题"].tolist()
        generate_wordcloud(positive_topics, "正面观点分布")

    with col2:
        st.subheader("负面观点词云")
        negative_topics = filtered_data[filtered_data["情感倾向"] == "负面"]["话题"].tolist()
        generate_wordcloud(negative_topics, "负面观点分布")

elif selected_page == "语料价值":
    st.subheader("舆情语料价值评估")

    # 语料基础属性指标
    col1, col2, col3, col4 = st.columns(4)

    # 总文本数量
    col1.metric("总文本数量", f"{len(filtered_data):,}")

    # 总字数
    total_characters = filtered_data["文本长度"].sum()
    col2.metric("总字数", f"{total_characters:,}")

    # 平均文本长度
    average_length = filtered_data["文本长度"].mean()
    col3.metric("平均文本长度", f"{round(average_length):,}字")

    # 平均语料质量
    average_quality = filtered_data["语料质量"].mean()
    col4.metric("平均语料质量", f"{round(average_quality, 1)}/10")

    # 语料规模增长趋势
    st.subheader("语料规模增长趋势")
    daily_corpus = filtered_data.groupby(filtered_data["日期"].dt.date).agg(
        text_count=("日期", "count"),
        total_characters=("文本长度", "sum")
    ).reset_index()
    daily_corpus["日期"] = pd.to_datetime(daily_corpus["日期"])

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=("每日文本数量", "每日总字数"),
                        vertical_spacing=0.1)

    fig.add_trace(
        go.Bar(x=daily_corpus["日期"], y=daily_corpus["text_count"], name="文本数量"),
        row=1, col=1
    )

    fig.add_trace(
        go.Bar(x=daily_corpus["日期"], y=daily_corpus["total_characters"], name="总字数", marker_color='orange'),
        row=2, col=1
    )

    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

    # 语料质量评估
    st.subheader("语料质量评估")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("语料质量分布")
        fig = px.histogram(filtered_data, x="语料质量", nbins=10,
                           title="语料质量评分分布")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("情感丰富度")
        情感分布 = filtered_data["情感倾向"].value_counts().reset_index()
        情感分布.columns = ["情感", "数量"]

        fig = px.pie(情感分布, values="数量", names="情感",
                     color="情感", color_discrete_map={"正面": "green", "中性": "gray", "负面": "red"},
                     title="情感类型分布")
        st.plotly_chart(fig, use_container_width=True)

    # 领域覆盖度
    st.subheader("领域覆盖度分析")
    行业语料质量 = filtered_data.groupby("行业").agg(
        文本数量=("行业", "count"),
        平均质量=("语料质量", "mean")
    ).reset_index()

    fig = px.scatter(行业语料质量, x="行业", y="平均质量", size="文本数量",
                     color="行业", size_max=60, title="各行业语料质量与数量分布")
    st.plotly_chart(fig, use_container_width=True)



elif selected_page == "用户画像分析":
    st.subheader("用户地域分布分析")
    # 地域舆情分布
    region_data = filtered_data["地域"].value_counts().reset_index()
    region_data.columns = ["地域", "舆情数量"]
    fig = px.pie(region_data, values="舆情数量", names="地域", title="各地区舆情占比")
    st.plotly_chart(fig, use_container_width=True)

    # 地域情感差异
    st.subheader("地域情感倾向差异")
    region_sentiment = filtered_data.groupby(["地域", "情感倾向"]).size().reset_index(name="数量")
    fig = px.bar(region_sentiment, x="地域", y="数量", color="情感倾向",
                 barmode="stack", color_discrete_map={"正面": "green", "中性": "gray", "负面": "red"})
    st.plotly_chart(fig, use_container_width=True)

    # 地域热门话题分析
    st.subheader("地域热门话题分析")
    top_regions = region_data.head(3)["地域"].tolist()  # 取舆情量前三的地区
    cols = st.columns(len(top_regions))

    for i, region in enumerate(top_regions):
        with cols[i]:
            st.subheader(f"{region}热门话题")
            region_topics = filtered_data[filtered_data["地域"] == region]["话题"].tolist()
            generate_wordcloud(region_topics, f"{region}热门话题分布")

    # 地域平台偏好
    st.subheader("地域平台偏好分析")
    region_platform = filtered_data.groupby(["地域", "平台"]).size().reset_index(name="数量")
    fig = px.bar(region_platform, x="地域", y="数量", color="平台", barmode="group",
                 title="各地区用户平台偏好")
    st.plotly_chart(fig, use_container_width=True)

# 页脚信息
st.markdown("---")
st.markdown("舆情监测与规划监督BI看板 | 数据更新时间: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
