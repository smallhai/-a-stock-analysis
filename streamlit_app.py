# -*- coding: utf-8 -*-
"""
A股财报可视化智能分析系统 - Streamlit 前端
设计风格参考"李神奇看财报"：极简、高对比度、数据可视化优先
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
from data_fetcher import AkShareFetcher
from ai_agent import GeminiAnalyzer

# ==================== 配置与样式 ====================

st.set_page_config(
    page_title="A股财报智能分析系统",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 自定义CSS - 李神奇风格：高对比度、黑色主题
st.markdown("""
<style>
    :root {
        --bg-primary: #0a0a0a;
        --bg-secondary: #1a1a1a;
        --bg-card: #2a2a2a;
        --text-primary: #ffffff;
        --text-secondary: #b0b0b0;
        --accent-green: #00ff88;
        --accent-red: #ff3366;
        --accent-blue: #00d4ff;
        --accent-yellow: #ffdd00;
        --border-color: #333333;
    }

    .stApp {
        background-color: var(--bg-primary);
    }

    /* 主容器 */
    .main-container {
        background: linear-gradient(180deg, var(--bg-primary) 0%, var(--bg-secondary) 100%);
        min-height: 100vh;
        padding: 20px;
    }

    /* 卡片样式 */
    .metric-card {
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        transition: all 0.3s ease;
    }

    .metric-card:hover {
        border-color: var(--accent-blue);
        box-shadow: 0 4px 20px rgba(0, 212, 255, 0.2);
    }

    /* 指标卡片 */
    .kpi-card {
        background: var(--bg-card);
        border: 2px solid var(--border-color);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        position: relative;
        overflow: hidden;
    }

    .kpi-card.positive { border-color: var(--accent-green); }
    .kpi-card.negative { border-color: var(--accent-red); }
    .kpi-card.neutral { border-color: var(--accent-blue); }

    .kpi-value {
        font-size: 32px;
        font-weight: bold;
        color: var(--text-primary);
        margin: 10px 0;
    }

    .kpi-label {
        font-size: 14px;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .kpi-change {
        font-size: 16px;
        margin-top: 8px;
    }

    .kpi-change.positive { color: var(--accent-green); }
    .kpi-change.negative { color: var(--accent-red); }

    /* 健康度指示器 */
    .health-indicator {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 18px;
    }

    .health-excellent { background: var(--accent-green); color: #000; }
    .health-good { background: var(--accent-blue); color: #000; }
    .health-warning { background: var(--accent-yellow); color: #000; }
    .health-danger { background: var(--accent-red); color: #fff; }

    /* Tab 样式 */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: var(--bg-secondary);
        padding: 8px;
        border-radius: 12px;
    }

    .stTabs [data-baseweb="tab"] {
        background: var(--bg-card);
        border: 2px solid var(--border-color);
        border-radius: 8px;
        padding: 12px 24px;
        color: var(--text-secondary);
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stTabs [aria-selected="true"] {
        background: var(--accent-blue);
        color: #000;
        border-color: var(--accent-blue);
    }

    /* 文本样式 */
    h1, h2, h3 { color: var(--text-primary) !important; }
    .stMarkdown { color: var(--text-primary) !important; }

    /* 搜索框 */
    .stTextInput > div > div > input {
        background: var(--bg-card);
        border: 2px solid var(--border-color);
        border-radius: 12px;
        color: var(--text-primary);
        font-size: 18px;
        padding: 12px;
    }

    .stTextInput > div > div > input:focus {
        border-color: var(--accent-blue);
        box-shadow: 0 0 10px rgba(0, 212, 255, 0.3);
    }

    /* Selectbox */
    .stSelectbox > div > div > select {
        background: var(--bg-card);
        color: var(--text-primary);
    }

    /* 警告框 */
    .alert-box {
        background: rgba(255, 51, 102, 0.2);
        border-left: 4px solid var(--accent-red);
        padding: 16px;
        border-radius: 8px;
        margin: 16px 0;
    }

    .insight-box {
        background: rgba(0, 212, 255, 0.1);
        border-left: 4px solid var(--accent-blue);
        padding: 16px;
        border-radius: 8px;
        margin: 16px 0;
    }

    /* 排雷标签 */
    .risk-tag {
        display: inline-block;
        background: var(--accent-red);
        color: #fff;
        padding: 4px 12px;
        border-radius: 4px;
        margin: 4px;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)


# ==================== 绘图函数 ====================

def create_high_contrast_theme():
    """创建高对比度主题配置"""
    return {
        'plot_bgcolor': '#1a1a1a',
        'paper_bgcolor': '#1a1a1a',
        'font': {'color': '#ffffff'},
        'xaxis': {'gridcolor': '#333333', 'color': '#b0b0b0'},
        'yaxis': {'gridcolor': '#333333', 'color': '#b0b0b0'},
        'legend': {'bgcolor': 'rgba(42,42,42,0.8)', 'bordercolor': '#333333'}
    }


def create_line_chart(df: pd.DataFrame, x_col: str, y_cols: list, title: str,
                      colors=None, line_width=3, markers=True):
    """创建高对比度折线图"""
    fig = go.Figure()

    default_colors = ['#00ff88', '#00d4ff', '#ffdd00', '#ff3366', '#ffffff']
    if colors is None:
        colors = default_colors[:len(y_cols)]

    for i, col in enumerate(y_cols):
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=df[x_col],
                y=df[col],
                name=col,
                line=dict(color=colors[i], width=line_width),
                mode='lines+markers' if markers else 'lines',
                marker=dict(size=8, color=colors[i])
            ))

    fig.update_layout(
        title=title,
        **create_high_contrast_theme(),
        hovermode='x unified',
        hoverlabel=dict(bgcolor='#2a2a2a', bordercolor='#00d4ff'),
        margin=dict(l=0, r=0, t=40, b=0)
    )

    return fig


def create_bar_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str, color=None):
    """创建高对比度柱状图"""
    if color is None:
        color = '#00d4ff'

    fig = go.Figure(data=[
        go.Bar(
            x=df[x_col],
            y=df[y_col],
            marker=dict(color=color, line=dict(color='#ffffff', width=1)),
            text=df[y_col],
            textposition='outside',
            texttemplate='%{text:.2s}',
        )
    ])

    fig.update_layout(
        title=title,
        **create_high_contrast_theme(),
        hoverlabel=dict(bgcolor='#2a2a2a', bordercolor='#00d4ff')
    )

    return fig


def create_stacked_area_chart(df: pd.DataFrame, x_col: str, y_cols: list, title: str):
    """创建堆叠面积图"""
    fig = go.Figure()

    colors = ['#00ff88', '#00d4ff', '#ffdd00', '#ff3366']

    for i, col in enumerate(y_cols):
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=df[x_col],
                y=df[col],
                name=col,
                fill='tonexty' if i > 0 else 'tozeroy',
                mode='lines',
                line=dict(color=colors[i % len(colors)], width=2),
                fillcolor=f"rgba{tuple(int(colors[i % len(colors)][j:j+2], 16) for j in [1, 3, 5]) + (0.3,)}"
            ))

    fig.update_layout(
        title=title,
        **create_high_contrast_theme(),
        hovermode='x unified'
    )

    return fig


def create_gauge_chart(value: float, title: str, min_val=0, max_val=100):
    """创建仪表盘图"""
    # 判断健康状态
    if value >= 75:
        color = '#00ff88'
        status = '优秀'
    elif value >= 60:
        color = '#00d4ff'
        status = '良好'
    elif value >= 40:
        color = '#ffdd00'
        status = '承压'
    else:
        color = '#ff3366'
        status = '高风险'

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"{title}<br><span style='font-size:0.8em'>{status}</span>", 'font': {'size': 24}},
        delta={'reference': 60},
        gauge={
            'axis': {'range': [min_val, max_val], 'tickwidth': 1, 'tickcolor': "#333333"},
            'bar': {'color': color, 'thickness': 0.3},
            'bgcolor': "rgba(42, 42, 42, 0.5)",
            'borderwidth': 2,
            'bordercolor': "#333333",
            'steps': [
                {'range': [min_val, 40], 'color': 'rgba(255, 51, 102, 0.3)'},
                {'range': [40, 60], 'color': 'rgba(255, 221, 0, 0.3)'},
                {'range': [60, 75], 'color': 'rgba(0, 212, 255, 0.3)'},
                {'range': [75, max_val], 'color': 'rgba(0, 255, 136, 0.3)'}
            ],
            'threshold': {
                'line': {'color': "#ffffff", 'width': 4},
                'thickness': 0.75,
                'value': 75
            }
        }
    ))

    fig.update_layout(
        paper_bgcolor='#1a1a1a',
        font={'color': '#ffffff'},
        height=300,
        margin=dict(l=20, r=20, t=40, b=20)
    )

    return fig, status


# ==================== UI组件 ====================

def render_kpi_card(label: str, value: str, change: str = None, status: str = 'neutral'):
    """渲染KPI卡片"""
    status_class = f"{status}"
    change_class = f"positive if change and '+' in change else 'negative'"

    st.markdown(f"""
    <div class="kpi-card {status_class}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {f'<div class="kpi-change {change_class}">{change}</div>' if change else ''}
    </div>
    """, unsafe_allow_html=True)


def render_health_indicator(health_data: dict):
    """渲染健康度指示器"""
    score = health_data.get('health_score', 50)
    status = health_data.get('status', '未知')

    status_classes = {
        '优秀': 'health-excellent',
        '良好': 'health-good',
        '承压': 'health-warning',
        '高风险': 'health-danger'
    }

    st.markdown(f"""
    <div class="health-indicator {status_classes.get(status, 'health-warning')}">
        健康度: {status} ({score}/100)
    </div>
    """, unsafe_allow_html=True)


def render_insights(insights: list):
    """渲染AI洞察"""
    for insight in insights:
        icon = "📊" if '杜邦' in insight.get('title', '') else "⚠️" if '预警' in insight.get('title', '') else "💡"
        st.markdown(f"""
        <div class="insight-box">
            <strong>{icon} {insight.get('title', '洞察')}</strong><br/>
            {insight.get('content', '')}
        </div>
        """, unsafe_allow_html=True)


def render_risks(risks: list):
    """渲染风险预警"""
    if risks:
        st.markdown("### 🚨 排雷预警")
        for risk in risks:
            st.markdown(f'<span class="risk-tag">{risk}</span>', unsafe_allow_html=True)


# ==================== 主应用 ====================

def main():
    # 标题栏
    st.markdown("""
    <div style='text-align: center; padding: 20px 0;'>
        <h1 style='color: #00d4ff; font-size: 42px; margin-bottom: 10px;'>
            📊 A股财报智能分析系统
        </h1>
        <p style='color: #b0b0b0; font-size: 18px;'>
            基于AkShare + Gemini AI 的深度财报解读
        </p>
    </div>
    """, unsafe_allow_html=True)

    # 搜索栏
    col1, col2, col3 = st.columns([3, 1, 1])

    with col1:
        symbol = st.text_input(
            "🔍 输入股票代码或名称",
            placeholder="例如: 600000 或 贵州茅台",
            value="600000"
        )

    with col2:
        period = st.selectbox(
            "📅 时间周期",
            ['annual', 'quarter', 'semi'],
            format_func=lambda x: {'annual': '按年', 'quarter': '按季', 'semi': '按半年'}[x]
        )

    with col3:
        years = st.selectbox("📆 年数", [10, 5, 3], index=0)

    # 状态保存
    if 'current_symbol' not in st.session_state:
        st.session_state.current_symbol = symbol

    analyze_btn = st.button("🚀 开始分析", type="primary", use_container_width=True)

    if analyze_btn or symbol != st.session_state.current_symbol:
        st.session_state.current_symbol = symbol
        st.session_state.needs_analysis = True

    if st.session_state.get('needs_analysis', False):
        with st.spinner("🔄 正在获取数据并进行AI分析..."):
            try:
                fetcher = AkShareFetcher(symbol)

                # 获取所有数据
                profile = fetcher.get_company_profile()
                market = fetcher.get_market_data()
                ratios = fetcher.get_key_financial_ratios(years)
                cost_structure = fetcher.get_revenue_cost_structure(years)
                segment = fetcher.get_segment_business()
                innovation = fetcher.get_innovation_metrics()

                # AI分析
                analyzer = GeminiAnalyzer()
                ai_result = analyzer.analyze_financial_health({
                    'profile': profile,
                    'market': market,
                    'ratios': ratios.to_dict('records') if not ratios.empty else [],
                    'cost_structure': cost_structure,
                    'innovation': innovation
                })

                st.session_state.profile = profile
                st.session_state.market = market
                st.session_state.ratios = ratios
                st.session_state.cost_structure = cost_structure
                st.session_state.segment = segment
                st.session_state.ai_result = ai_result
                st.session_state.needs_analysis = False

            except Exception as e:
                st.error(f"❌ 分析失败: {str(e)}")
                st.stop()

    # 显示结果
    if not st.session_state.get('needs_analysis', True):
        profile = st.session_state.get('profile', {})
        market = st.session_state.get('market', {})
        ratios = st.session_state.get('ratios')
        ai_result = st.session_state.get('ai_result', {})

        # Tab导航
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📋 公司详情", "💰 财务看板", "🏭 业务运营", "📈 市场数据", "🤖 AI解读"
        ])

        # Tab1: 公司详情
        with tab1:
            st.markdown("### 🏢 公司基本信息")

            if profile:
                # 显示基本信息
                col1, col2, col3 = st.columns(3)
                col1.metric("公司名称", profile.get('company_name', '-'))
                col2.metric("英文名称", profile.get('english_name', '-'))
                col3.metric("所属行业", profile.get('industry', '-'))

                st.markdown("---")

                # 详细信息
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("#### 📍 联系方式")
                    if profile.get('website'):
                        st.write(f"**公司网址**: {profile['website']}")
                    if profile.get('email'):
                        st.write(f"**邮箱**: {profile['email']}")
                    if profile.get('address'):
                        st.write(f"**注册地址**: {profile['address']}")

                with col2:
                    st.markdown("#### 💼 业务范围")
                    if profile.get('main_business'):
                        business = profile['main_business']
                        if len(business) > 200:
                            business = business[:200] + "..."
                        st.write(business)
            else:
                st.warning("暂无公司信息")

        # Tab2: 财务看板
        with tab2:
            # 关键指标卡片
            col1, col2, col3, col4 = st.columns(4)

            if not ratios.empty:
                # 第一列是日期，获取关键指标列
                date_col = ratios.columns[0]

                # 查找ROE相关列
                roe_col = None
                for c in ratios.columns:
                    if 'ROE' in str(c) or '净资产收益率' in str(c):
                        roe_col = c
                        break

                # 查找毛利率相关列
                gross_col = None
                for c in ratios.columns:
                    if '毛利率' in str(c):
                        gross_col = c
                        break

                # 查找净利率相关列
                net_col = None
                for c in ratios.columns:
                    if '净利率' in str(c):
                        net_col = c
                        break

                with col1:
                    roe = float(ratios.iloc[0].get(roe_col, 0)) if roe_col and pd.notna(ratios.iloc[0].get(roe_col)) else 0
                    render_kpi_card("ROE", f"{roe:.2f}%", status='positive' if roe > 15 else 'negative')

                with col2:
                    gross = float(ratios.iloc[0].get(gross_col, 0)) if gross_col and pd.notna(ratios.iloc[0].get(gross_col)) else 0
                    render_kpi_card("毛利率", f"{gross:.2f}%", status='positive' if gross > 30 else 'neutral')

                with col3:
                    net_margin = float(ratios.iloc[0].get(net_col, 0)) if net_col and pd.notna(ratios.iloc[0].get(net_col)) else 0
                    render_kpi_card("净利率", f"{net_margin:.2f}%", status='positive' if net_margin > 10 else 'neutral')
            else:
                col1.metric("ROE", "无数据")
                col2.metric("毛利率", "无数据")
                col3.metric("净利率", "无数据")

            with col4:
                pb = market.get('pb', 0)
                render_kpi_card("市净率", f"{pb:.2f}", status='neutral')

            st.markdown("---")

            # 财务趋势图
            if not ratios.empty:
                col1, col2 = st.columns(2)
                date_col = ratios.columns[0]

                # 查找关键列
                margin_cols = [c for c in ratios.columns if '毛利率' in str(c) or '净利率' in str(c)]
                roe_cols = [c for c in ratios.columns if 'ROE' in str(c) or '净资产收益率' in str(c)]

                with col1:
                    if margin_cols:
                        fig = create_line_chart(
                            ratios,
                            date_col,
                            margin_cols[:3],  # 最多显示3个指标
                            '📈 利润率趋势'
                        )
                        st.plotly_chart(fig, use_container_width=True)

                with col2:
                    if roe_cols:
                        fig = create_line_chart(
                            ratios,
                            date_col,
                            roe_cols[:2],  # 最多显示2个ROE指标
                            '📊 ROE趋势'
                        )
                        st.plotly_chart(fig, use_container_width=True)

        # Tab3: 业务运营
        with tab3:
            segment = st.session_state.get('segment', {})
            innovation = st.session_state.get('innovation', {})

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### 🏭 业务分部")
                business_segments = segment.get('business_segments', [])
                if business_segments:
                    for seg in business_segments[:8]:
                        st.metric(
                            seg.get('segment', '-'),
                            f"{seg.get('revenue', 0):.2f}亿",
                            f"{seg.get('revenue_growth', 0):.2f}%"
                        )
                else:
                    st.info("⚠️ 暂无业务分部数据")
                    st.caption("注：数据源暂无此项数据，建议参考公司财报")

            with col2:
                st.markdown("### 💡 财务指标")
                rd_expense = innovation.get('rd_expense', 0)
                intangible_assets = innovation.get('intangible_assets', 0)

                if rd_expense > 0 or intangible_assets > 0:
                    st.metric("研发费用", f"{rd_expense:.2f}亿")
                    st.metric("无形资产", f"{intangible_assets:.2f}亿")
                else:
                    st.info("⚠️ 暂无详细财务指标")
                    st.caption("注：可查看财务看板获取完整数据")

        # Tab4: 市场数据
        with tab4:
            if market and (market.get('current', 0) > 0 or market.get('high', 0) > 0):
                col1, col2, col3 = st.columns(3)

                col1.metric("最新价", f"{market.get('current', 0):.2f}")
                col2.metric("涨跌幅", f"{market.get('increase_rate', 0):.2f}%")
                col3.metric("成交量", f"{market.get('volume', 0):.0f}")

                st.markdown("---")

                cols = st.columns(4)
                metrics = [
                    ("市盈(TTM)", market.get('pe_ttm', 0)),
                    ("市盈(静)", market.get('pe_static', 0)),
                    ("市净率", market.get('pb', 0)),
                    ("换手率", market.get('turnover_rate', 0))
                ]

                for i, (label, value) in enumerate(metrics):
                    cols[i].metric(label, f"{value:.2f}" if value and value > 0 else "-")
            else:
                st.warning("⚠️ 市场数据暂时无法获取（网络连接问题）")
                st.info("💡 提示：财务看板中的历史数据仍可正常查看")

        # Tab5: AI解读
        with tab5:
            if ai_result:
                # 健康度仪表盘
                col1, col2 = st.columns([1, 2])

                with col1:
                    health_score = ai_result.health_score
                    fig, status = create_gauge_chart(health_score, "财务健康度")
                    st.plotly_chart(fig, use_container_width=True)
                    render_health_indicator({'health_score': health_score, 'status': status})

                with col2:
                    st.markdown("### 🎯 一句话诊断")
                    st.markdown(f"""
                    <div class='insight-box' style='font-size: 20px; padding: 24px;'>
                        <strong>{ai_result.diagnosis}</strong>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("---")

                # 杜邦分析
                if ai_result.dupont_analysis:
                    st.markdown("### 📊 杜邦分析")
                    dupont = ai_result.dupont_analysis
                    st.markdown(f"""
                    <div class='insight-box'>
                        <strong>ROE拆解:</strong> {dupont.get('roe', 0):.2f}% = 净利率({dupont.get('net_margin', 0):.2f}%) × 资产周转率({dupont.get('asset_turnover', 0):.2f}) × 权益乘数({dupont.get('equity_multiplier', 0):.2f})<br/><br/>
                        <strong>主要驱动:</strong> {dupont.get('main_driver', '暂无分析')}
                    </div>
                    """, unsafe_allow_html=True)

                # 排雷预警
                render_risks(ai_result.risk_warnings)


if __name__ == "__main__":
    main()
