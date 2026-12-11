# -*- coding: utf-8 -*-
r"""课程第三部分（系统集成）：推荐算法对比 + 上传校验 + 在线训练演示。

启动方式（在项目根目录）：
    .\.venv\Scripts\python.exe -m streamlit run app.py
"""

from __future__ import annotations

import html
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "给网页同学的测评结果"
DEMO_CSV = DATA_DIR / "演示数据" / "demo_amazon.csv"
VALIDATOR_PY = DATA_DIR / "可选_校验脚本" / "validate.py"

MODEL_ORDER = ["Pop", "PMF", "BPR", "CCR"]
MODEL_KEY = {"pop": "Pop", "pmf": "PMF", "bpr": "BPR", "ccr": "CCR"}
st.set_page_config(page_title="推荐算法对比与择优", page_icon="🎬", layout="wide")

# --------------------------------------------------------------------------- #
# 主题：白天（护眼米色 + 莫兰迪蓝） / 夜间（深蓝灰 + 雾蓝）
# 两套配色都写在本文件里，直接跟随右上角 ⋮ 菜单里的 System / Light / Dark。
# Streamlit 切换主题时不会重新运行脚本，所以由下面一小段脚本读取页面当前主题，
# 给 <html> 打上 data-theme 标记，CSS 变量随之切换（无需刷新、无需额外按钮）。
# 表格改用 HTML 渲染，颜色完全由配色变量控制，不会出现黑底白表格。
# --------------------------------------------------------------------------- #
PALETTE = {
    "light": dict(
        bg="#F4EEDF", bg2="#EBE3CF", glow="rgba(125,147,168,.24)",
        card="#FAF6EA", border="#DDD3BC", border_hover="#C2B596",
        ink="#2F3B49", ink_soft="#5F6B79", grid="#E3D9C2",
        accent="#5E7E9E", btn_bg="#5E7E9E", btn_fg="#FFFFFF",
        shadow="rgba(70,80,95,.12)", tab_hover="#EBE3CF",
        badge_bg="#BFD3C6", badge_fg="#24342B",
        track="#D9CFB8", ring="rgba(94,126,158,.28)",
        fill_filter="hue-rotate(-143deg) saturate(.5)",
    ),
    "dark": dict(
        bg="#1A2027", bg2="#151A20", glow="rgba(143,169,196,.14)",
        card="#222A33", border="#323C48", border_hover="#4A5868",
        ink="#E6EAEE", ink_soft="#A5AFBB", grid="#2C3540",
        accent="#8FA9C4", btn_bg="#7C9BBB", btn_fg="#0F151B",
        shadow="rgba(0,0,0,.40)", tab_hover="#2A333D",
        badge_bg="#46695A", badge_fg="#E8F2EC",
        track="#3A4552", ring="rgba(143,169,196,.30)",
        fill_filter="hue-rotate(-143deg) saturate(.5) brightness(1.25)",
    ),
}


def _vars(pal: dict) -> str:
    return "".join(f"--{k.replace('_', '-')}:{v};" for k, v in pal.items())


def _light_dark_vars() -> str:
    out = []
    for k, lv in PALETTE["light"].items():
        if k == "fill_filter":
            continue
        out.append(f"--{k.replace('_', '-')}:light-dark({lv},{PALETTE['dark'][k]});")
    return "".join(out)


ROOT_CSS = (
    f":root{{{_vars(PALETTE['light'])}}}"
    f".stApp{{{_light_dark_vars()}}}"
    f'html[data-theme="dark"]{{{_vars(PALETTE["dark"])}}}'
    f"@media (prefers-color-scheme: dark){{html:not([data-theme]){{{_vars(PALETTE['dark'])}}}}}"
)

# 柱状图配色：中等明度的低饱和色，在米色和深蓝灰两种卡片上都清晰
MODEL_COLOR = {"Pop": "#8B8E93", "PMF": "#6F89A8", "BPR": "#5F8B75", "CCR": "#AD875D"}
# 图表文字/网格的最终颜色由 CSS 变量接管，这里只给个中性默认值
INK, INK_SOFT, GRID = "#5F6B79", "#7A8491", "#D9D4C6"

# 读取页面当前生效的主题（看 <body> 背景亮度），写到 <html data-theme="...">
components.html(
    """
    <script>
    (function () {
      var d = window.parent.document;
      function lum(c) {
        var m = c.match(/\\d+(\\.\\d+)?/g); if (!m) return 1;
        return (0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]) / 255;
      }
      function apply() {
        var bg = window.parent.getComputedStyle(d.body).backgroundColor;
        var t = lum(bg) < 0.5 ? "dark" : "light";
        if (d.documentElement.getAttribute("data-theme") !== t)
          d.documentElement.setAttribute("data-theme", t);
      }
      apply();
      if (window.parent.__themeTimer) clearInterval(window.parent.__themeTimer);
      window.parent.__themeTimer = setInterval(apply, 250);
    })();
    </script>
    """,
    height=0,
)

st.markdown(
    f"""
    <style>
    {ROOT_CSS}
    /* ---------------- 背景 ---------------- */
    .stApp {{
        background:
            radial-gradient(900px 420px at 92% -4%, var(--glow), transparent 70%),
            linear-gradient(180deg, var(--bg) 0%, var(--bg2) 100%) fixed;
        color: var(--ink);
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    .block-container {{
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }}
    html, body, [class*="css"] {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
                     "Microsoft YaHei", "Noto Sans SC", sans-serif;
    }}
    h1, h2, h3, h4, h5, h6 {{ color: var(--ink); letter-spacing: .3px; }}
    h1 {{ font-weight: 700; padding-bottom: .2rem; }}
    h4, h5 {{ font-weight: 650; }}
    [data-testid="stCaptionContainer"], .stCaption {{ color: var(--ink-soft); }}
    [data-testid="stMarkdownContainer"] p, label, [data-testid="stWidgetLabel"] {{
        color: var(--ink);
    }}

    /* 标签页 */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
        border-bottom: 1px solid var(--border);
    }}
    .stTabs [data-baseweb="tab"] {{
        padding: 10px 18px;
        border-radius: 10px 10px 0 0;
        color: var(--ink-soft);
    }}
    .stTabs [aria-selected="true"] {{ color: var(--ink); font-weight: 600; }}
    .stTabs [data-baseweb="tab-highlight"] {{
        background-color: var(--accent) !important;
        height: 2px;
    }}
    .stTabs [data-baseweb="tab-border"] {{ background-color: var(--border) !important; }}
    [data-testid="stTab"] p {{ color: var(--ink-soft) !important; }}
    [data-testid="stTab"][data-selected="true"] p {{ color: var(--ink) !important; font-weight: 600; }}
    [data-testid="stTab"][data-selected="true"] > div:last-child {{
        background-color: var(--accent) !important;
    }}
    [data-testid="stTab"]:hover p {{ color: var(--ink) !important; }}
    [role="tablist"] {{ border-bottom: 1px solid var(--border); }}

    /* 指标卡片 */
    [data-testid="stMetric"] {{
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 12px 16px;
    }}
    [data-testid="stMetricLabel"] {{ color: var(--ink-soft); }}
    [data-testid="stMetricValue"] {{ color: var(--ink); font-weight: 600; }}

    /* 表格 / 图表容器：表格底色由主题配置决定，这里只加边框 */
    [data-testid="stDataFrame"] {{
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
    }}
    [data-testid="stPlotlyChart"] {{
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 6px 8px;
        background: var(--card);
    }}

    /* 折叠面板 / 提示框 / 代码块 */
    [data-testid="stExpander"] {{
        border: 1px solid var(--border);
        border-radius: 12px;
        background: var(--card);
    }}
    [data-testid="stAlert"] {{ border-radius: 12px; }}
    [data-testid="stCode"], .stCode pre {{
        border: 1px solid var(--border);
        border-radius: 12px;
    }}

    /* 按钮 */
    .stButton > button, .stDownloadButton > button {{
        border-radius: 10px;
        border: 1px solid var(--border);
        background: var(--card);
        color: var(--ink);
    }}
    .stButton > button[kind="primary"] {{
        background-color: var(--btn-bg);
        border-color: var(--btn-bg);
        color: var(--btn-fg);
    }}
    .stButton > button[kind="primary"] p {{ color: var(--btn-fg); }}

    hr {{ border-color: var(--border); }}

    /* ---------------- 动效 ---------------- */
    @keyframes fadeUp {{
        from {{ opacity: 0; transform: translateY(10px); }}
        to   {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes softPulse {{
        0%, 100% {{ transform: scale(.85); opacity: .35; }}
        50%      {{ transform: scale(1.15); opacity: 1; }}
    }}
    @keyframes shimmer {{
        0%   {{ background-position: -200% 0; }}
        100% {{ background-position: 200% 0; }}
    }}
    @keyframes ripple {{
        0%   {{ box-shadow: 0 0 0 0 var(--glow); }}
        100% {{ box-shadow: 0 0 0 14px rgba(0,0,0,0); }}
    }}

    [data-testid="stTabsContent"] > div, [data-testid="stTabPanel"] {{
        animation: fadeUp .45s ease both;
    }}
    [data-testid="stMetric"], [data-testid="stPlotlyChart"],
    [data-testid="stDataFrame"], [data-testid="stAlert"] {{
        animation: fadeUp .5s ease both;
        transition: box-shadow .25s ease, transform .25s ease, border-color .25s ease;
    }}
    [data-testid="stMetric"]:hover, [data-testid="stPlotlyChart"]:hover,
    [data-testid="stDataFrame"]:hover {{
        box-shadow: 0 6px 18px var(--shadow);
        border-color: var(--border-hover);
        transform: translateY(-2px);
    }}

    .stButton > button {{
        transition: transform .15s ease, box-shadow .2s ease,
                    background-color .2s ease, border-color .2s ease;
    }}
    .stButton > button:hover {{
        transform: translateY(-1px);
        box-shadow: 0 4px 12px var(--shadow);
        border-color: var(--accent);
    }}
    .stButton > button:active {{
        transform: translateY(1px) scale(.97);
        box-shadow: none;
        animation: ripple .45s ease-out;
    }}

    .stTabs [data-baseweb="tab"] {{
        transition: color .2s ease, background-color .2s ease;
    }}
    .stTabs [data-baseweb="tab"]:hover {{
        background-color: var(--tab-hover);
        color: var(--ink);
    }}
    .stTabs [data-baseweb="tab-highlight"] {{
        transition: all .3s cubic-bezier(.4, 0, .2, 1);
    }}

    .soft-badge {{
        display: inline-block;
        box-shadow: 0 2px 8px var(--shadow);
        transition: transform .2s ease;
    }}
    .soft-badge:hover {{ transform: scale(1.06); }}

    /* 加载动画：三点呼吸 + 流光进度条 */
    [data-testid="stSpinner"] {{
        position: relative;
        padding: 14px 18px 18px;
        border: 1px solid var(--border);
        border-radius: 12px;
        background: var(--card);
        color: var(--ink);
        overflow: hidden;
    }}
    [data-testid="stSpinner"] > div > i,
    [data-testid="stSpinner"] svg {{
        display: none !important;
    }}
    [data-testid="stSpinner"]::before {{
        content: "";
        display: inline-block;
        width: 8px; height: 8px;
        border-radius: 50%;
        background: var(--accent);
        margin-right: 10px;
        vertical-align: middle;
        animation: softPulse 1.2s ease-in-out infinite;
        box-shadow: 14px 0 0 var(--accent), 28px 0 0 var(--accent);
    }}
    [data-testid="stSpinner"]::after {{
        content: "";
        position: absolute;
        left: 0; bottom: 0;
        width: 100%; height: 3px;
        background: linear-gradient(90deg, transparent, var(--accent), transparent);
        background-size: 200% 100%;
        animation: shimmer 1.6s linear infinite;
    }}
    [data-testid="stStatus"] {{
        border-radius: 12px;
        border: 1px solid var(--border);
        background: var(--card);
    }}
    [data-testid="stStatus"] summary {{ transition: background-color .2s ease; }}
    [data-testid="stStatus"] summary:hover {{ background-color: var(--tab-hover); }}

    /* 切换主题时的平滑过渡 */
    .stApp * {{
        transition: background-color .35s ease, color .35s ease, border-color .35s ease;
    }}

    /* ---------------- 原生控件跟随当前主题 ---------------- */
    [data-testid="stToolbar"] * {{ color: var(--ink-soft); }}
    div[data-baseweb="select"] div, div[data-baseweb="input"] div,
    div[data-baseweb="textarea"] div, [data-testid="stSelectbox"] div,
    [data-testid="stTextInput"] div, [data-testid="stNumberInput"] div {{
        background-color: var(--card) !important;
        color: var(--ink) !important;
    }}
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {{
        border-color: var(--border) !important;
    }}
    [data-baseweb="select"] *, [data-baseweb="input"] input,
    [data-testid="stSelectbox"] input, [data-testid="stSelectbox"] span {{
        color: var(--ink) !important;
    }}
    [data-baseweb="select"] svg, [data-testid="stSelectbox"] svg {{
        fill: var(--ink-soft) !important;
        color: var(--ink-soft) !important;
    }}
    [data-testid="stSelectbox"] [data-testid="stWidgetLabel"],
    [data-testid="stSelectbox"] [data-testid="stWidgetLabel"] div {{
        background-color: transparent !important;
    }}
    [data-baseweb="popover"] > div, [data-baseweb="popover"] ul,
    [data-baseweb="menu"] {{
        background: var(--card) !important;
        border-radius: 10px;
    }}
    .react-aria-Popover, [role="listbox"], [role="listbox"] > * {{
        background: var(--card) !important;
        color: var(--ink) !important;
    }}
    [role="option"][data-focused="true"], [role="option"]:hover {{
        background: var(--tab-hover) !important;
    }}
    [data-baseweb="popover"] li, [data-baseweb="popover"] [role="option"] {{
        background: var(--card) !important;
        color: var(--ink) !important;
    }}
    [data-baseweb="popover"] li:hover, [data-baseweb="popover"] [role="option"]:hover,
    [data-baseweb="popover"] [aria-selected="true"] {{
        background: var(--tab-hover) !important;
    }}
    [data-testid="stFileUploaderDropzone"] {{
        background: var(--card);
        border: 1px dashed var(--border-hover);
        border-radius: 12px;
    }}
    [data-testid="stFileUploaderDropzone"] * {{ color: var(--ink); }}
    [data-testid="stFileUploaderDropzone"] button {{
        background: var(--card);
        border: 1px solid var(--border);
    }}
    [data-testid="stSlider"] [role="slider"] {{ background-color: var(--accent); }}
    [data-testid="stSliderThumbValue"] {{ color: var(--ink); }}
    [data-testid="stTickBarMin"], [data-testid="stTickBarMax"] {{ color: var(--ink-soft); }}
    [data-testid="stExpander"] details {{ background: transparent; border: none; }}
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{
        color: var(--ink);
    }}
    [data-testid="stAlert"], [data-testid="stAlert"] > div {{
        background: var(--card);
        color: var(--ink);
    }}
    [data-testid="stAlert"] {{
        border: 1px solid var(--border);
        border-left: 4px solid var(--accent);
    }}
    [data-testid="stAlert"] p, [data-testid="stAlert"] strong {{ color: var(--ink); }}
    [data-testid="stCheckbox"] span {{ color: var(--ink); }}
    :not(pre) > code {{ background: var(--tab-hover); color: var(--ink); }}

    /* ---------------- 自绘表格 / 代码块（颜色完全由主题决定） ---------------- */
    div.soft-table-wrap {{
        overflow-x: auto;
        border: 1px solid var(--border);
        border-radius: 12px;
        background: var(--card);
        margin: .25rem 0 1rem;
        animation: fadeUp .5s ease both;
        transition: box-shadow .25s ease, transform .25s ease, border-color .25s ease;
    }}
    div.soft-table-wrap:hover {{
        box-shadow: 0 6px 18px var(--shadow);
        border-color: var(--border-hover);
        transform: translateY(-2px);
    }}
    div.soft-table-wrap table.soft-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 13.5px;
        margin: 0;
        background: var(--card) !important;
    }}
    div.soft-table-wrap table.soft-table th {{
        background: var(--tab-hover) !important;
        color: var(--ink) !important;
        font-weight: 600;
        text-align: left;
        padding: 10px 10px;
        white-space: nowrap;
        border: none !important;
        border-bottom: 1px solid var(--border) !important;
    }}
    div.soft-table-wrap table.soft-table td {{
        background: var(--card) !important;
        color: var(--ink) !important;
        padding: 9px 10px;
        border: none !important;
        border-bottom: 1px solid var(--border) !important;
    }}
    div.soft-table-wrap table.soft-table td:first-child {{ white-space: nowrap; }}
    div.soft-table-wrap table.soft-table tr:last-child td {{ border-bottom: none !important; }}
    div.soft-table-wrap table.soft-table tbody tr:hover td {{
        background: var(--tab-hover) !important;
    }}
    div.soft-pre pre {{
        margin: .25rem 0 1rem;
        padding: 14px 16px;
        background: var(--card) !important;
        color: var(--ink) !important;
        border: 1px solid var(--border);
        border-radius: 12px;
        font-family: "JetBrains Mono", Consolas, "Courier New", monospace;
        font-size: 13px;
        line-height: 1.6;
        white-space: pre-wrap;
        word-break: break-all;
    }}

    /* ---------------- 滑块：呼吸光 + 水滴果冻 + 涟漪 ---------------- */
    @keyframes fillGlow {{
        0%, 100% {{ filter: var(--fill-filter) brightness(1); }}
        50%      {{ filter: var(--fill-filter) brightness(1.22); }}
    }}
    @keyframes orbPing {{
        0%   {{ box-shadow: 0 2px 6px var(--shadow), 0 0 0 0 var(--ring); }}
        70%  {{ box-shadow: 0 2px 6px var(--shadow), 0 0 0 10px rgba(0,0,0,0); }}
        100% {{ box-shadow: 0 2px 6px var(--shadow), 0 0 0 0 rgba(0,0,0,0); }}
    }}
    @keyframes jelly {{
        0%   {{ scale: 1.7 .72; }}
        25%  {{ scale: .86 1.32; }}
        50%  {{ scale: 1.5 .82; }}
        75%  {{ scale: .94 1.18; }}
        100% {{ scale: 1.6 .78; }}
    }}
    @keyframes wave {{
        0%   {{ scale: 1; opacity: .7; }}
        100% {{ scale: 3.4; opacity: 0; }}
    }}
    [data-testid="stSlider"] {{ padding-top: 6px; }}
    [data-testid="stSlider"] [role="group"] > div > div:first-child {{
        height: 6px !important;
        border-radius: 999px;
        filter: var(--fill-filter);
        animation: fillGlow 2.6s ease-in-out infinite;
        transition: height .3s cubic-bezier(.34, 1.56, .64, 1);
    }}
    [data-testid="stSlider"]:hover [role="group"] > div > div:first-child {{
        height: 9px !important;
    }}
    [data-testid="stSlider"] [role="group"] > div > div:nth-child(2) {{
        width: 16px !important;
        height: 16px !important;
        background-color: var(--accent) !important;
        border: 3px solid var(--card);
        cursor: grab;
        animation: orbPing 2.4s ease-out infinite;
        transition: scale .5s cubic-bezier(.34, 1.9, .5, 1) !important;
    }}
    [data-testid="stSlider"] [role="group"] > div > div:nth-child(2)::after {{
        content: "";
        position: absolute;
        inset: -3px;
        border-radius: 50%;
        border: 2px solid var(--accent);
        opacity: 0;
        pointer-events: none;
    }}
    [data-testid="stSlider"] [role="group"] > div > div:nth-child(2):hover,
    [data-testid="stSlider"] [role="group"] > div > div:nth-child(2):focus-within {{
        scale: 1.3;
        animation: none;
        box-shadow: 0 3px 10px var(--shadow), 0 0 0 7px var(--ring);
    }}
    [data-testid="stSlider"] [role="group"] > div > div:nth-child(2):active {{
        cursor: grabbing;
        animation: jelly .55s ease-in-out infinite alternate;
        box-shadow: 0 2px 6px var(--shadow), 0 0 0 9px var(--ring);
    }}
    [data-testid="stSlider"] [role="group"] > div > div:nth-child(2):active::after {{
        animation: wave .9s ease-out infinite;
    }}
    [data-testid="stSliderThumbValue"] {{
        color: var(--ink) !important;
        font-weight: 600;
        background: var(--card) !important;
        border: 1px solid var(--border);
        border-radius: 999px;
        padding: 0 8px;
        box-shadow: 0 2px 8px var(--shadow);
        transition: scale .45s cubic-bezier(.34, 1.9, .5, 1), translate .45s cubic-bezier(.34, 1.9, .5, 1),
                    background-color .2s ease, color .2s ease !important;
    }}
    [data-testid="stSlider"] [role="group"] > div > div:nth-child(2):hover [data-testid="stSliderThumbValue"] {{
        scale: 1.12;
        translate: 0 -3px;
    }}
    [data-testid="stSlider"] [role="group"] > div > div:nth-child(2):active [data-testid="stSliderThumbValue"] {{
        scale: 1.3;
        translate: 0 -8px;
        background: var(--accent) !important;
        color: var(--btn-fg) !important;
        border-color: var(--accent);
    }}
    [data-testid="stSliderTickBar"], [data-testid="stSliderTickBar"] p {{
        color: var(--ink-soft) !important;
    }}

    /* ---------------- 代码块 / JSON：保持原生样式，只换底色与边框 ---------------- */
    [data-testid="stCode"] {{
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
        background: var(--card);
        transition: box-shadow .25s ease, border-color .25s ease;
    }}
    [data-testid="stCode"]:hover {{ box-shadow: 0 6px 18px var(--shadow); border-color: var(--border-hover); }}
    [data-testid="stCode"] pre {{ background: var(--card) !important; }}
    [data-testid="stCode"] button, [data-testid="stJson"] button {{
        border-radius: 8px;
        transition: scale .35s cubic-bezier(.34, 1.8, .5, 1), background-color .2s ease;
    }}
    [data-testid="stCode"] button:hover {{ background: var(--tab-hover) !important; scale: 1.12; }}
    [data-testid="stCode"] button:active {{ scale: .9; }}
    [data-testid="stJson"] {{
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 14px 16px;
        background: var(--card);
        overflow-x: auto;
    }}
    [data-testid="stJson"] .react-json-view {{ background: transparent !important; }}

    /* ---------------- 右上角 ⋮ 菜单（含 System / Light / Dark） ---------------- */
    @keyframes menuPop {{
        0%   {{ opacity: 0; }}
        100% {{ opacity: 1; }}
    }}
    [data-testid="stMainMenuPopover"] > div {{
        background: var(--card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 16px !important;
        box-shadow: 0 14px 36px var(--shadow) !important;
        overflow: hidden;
        transform-origin: top right;
        animation: menuPop .16s ease-out both;
    }}
    [data-testid="stMainMenuPopover"] div,
    [data-testid="stMainMenuPopover"] span {{
        color: var(--ink);
    }}
    [data-testid="stMainMenuList"] {{ background: transparent !important; padding: 6px !important; }}
    [data-testid="stMainMenuPopover"] button {{
        background: transparent !important;
        color: var(--ink) !important;
        border-radius: 10px !important;
        transition: background-color .2s ease !important;
    }}
    [data-testid="stMainMenuPopover"] button:hover {{
        background: var(--tab-hover) !important;
    }}
    [data-testid="stMainMenuPopover"] button:active {{ background: var(--border) !important; }}
    [data-testid="stThemeSwitcher"] {{ gap: 4px; }}
    [data-testid="stThemeSwitcher"] button {{
        border: 1px solid transparent !important;
    }}
    [data-testid="stThemeSwitcher"] button[aria-checked="true"] {{
        background: var(--tab-hover) !important;
        border-color: var(--accent) !important;
        color: var(--ink) !important;
        font-weight: 600;
    }}
    [data-testid="stThemeSwitcher"] button[aria-checked="true"] span {{ color: var(--accent) !important; }}
    [data-testid="stMainMenuPopover"] kbd {{
        background: var(--tab-hover) !important;
        color: var(--ink-soft) !important;
        border: 1px solid var(--border) !important;
        border-radius: 6px;
        box-shadow: none !important;
    }}
    [data-testid="stMainMenuDivider"] {{ background: var(--border) !important; opacity: 1; }}
    [data-testid="stMainMenuPopover"] button[role="menuitemcheckbox"][aria-checked="true"] > div {{
        background-color: var(--accent) !important;
    }}
    [data-testid="stMainMenuPopover"] span {{ transition: color .2s ease; }}
    [data-testid="stMainMenu"] button, [data-testid="stAppDeployButton"] button {{
        border-radius: 10px;
        transition: background-color .2s ease;
    }}
    [data-testid="stMainMenu"] button:hover, [data-testid="stAppDeployButton"] button:hover {{
        background: var(--tab-hover);
    }}
    [data-testid="stMainMenu"] button:active {{ background: var(--border); }}

    /* ---------------- 图表文字 / 网格 / 提示框跟随主题 ---------------- */
    [data-testid="stPlotlyChart"] .xtick text, [data-testid="stPlotlyChart"] .ytick text,
    [data-testid="stPlotlyChart"] .xtitle, [data-testid="stPlotlyChart"] .ytitle {{
        fill: var(--ink-soft) !important;
    }}
    [data-testid="stPlotlyChart"] .gtitle {{ fill: var(--ink) !important; }}
    [data-testid="stPlotlyChart"] .barlayer text {{ fill: var(--ink) !important; }}
    [data-testid="stPlotlyChart"] .gridlayer path {{ stroke: var(--grid) !important; }}
    [data-testid="stPlotlyChart"] .xlines-above, [data-testid="stPlotlyChart"] .ylines-above,
    [data-testid="stPlotlyChart"] .xlines-below, [data-testid="stPlotlyChart"] .ylines-below,
    [data-testid="stPlotlyChart"] .zerolinelayer path {{ stroke: var(--grid) !important; }}
    [data-testid="stPlotlyChart"] .errorbar path {{ stroke: var(--ink-soft) !important; }}
    [data-testid="stPlotlyChart"] .hoverlayer .hovertext path {{
        fill: var(--card) !important; stroke: var(--border) !important;
    }}
    [data-testid="stPlotlyChart"] .hoverlayer .hovertext text {{ fill: var(--ink) !important; }}
    [data-testid="stPlotlyChart"] .modebar-btn path {{ fill: var(--ink-soft) !important; }}

    /* ---------------- 标签页：点击 Q 弹 ---------------- */
    @keyframes tabLine {{
        0%   {{ scale: 0 1; opacity: .4; }}
        60%  {{ scale: 1.12 1.8; opacity: 1; }}
        100% {{ scale: 1 1; }}
    }}
    @keyframes tabPop {{
        0%   {{ scale: .82; translate: 0 3px; }}
        55%  {{ scale: 1.14; translate: 0 -2px; }}
        100% {{ scale: 1; translate: 0 0; }}
    }}
    .stApp [data-testid="stTab"] {{
        border-radius: 10px;
        transition: scale .45s cubic-bezier(.34, 1.8, .5, 1), translate .3s ease,
                    background-color .25s ease, color .25s ease;
    }}
    .stApp [data-testid="stTab"]:hover {{
        background-color: var(--tab-hover);
        translate: 0 -2px;
    }}
    .stApp [data-testid="stTab"]:active {{
        scale: .9;
        transition: scale .1s ease-out, translate .1s ease-out;
    }}
    .stApp [data-testid="stTab"][data-selected="true"] [data-testid="stMarkdownContainer"] {{
        animation: tabPop .55s cubic-bezier(.34, 1.56, .64, 1);
    }}
    .stApp [data-testid="stTab"][data-selected="true"] > div:last-child {{
        background-color: var(--accent) !important;
        height: 3px !important;
        border-radius: 3px;
        transform-origin: center;
        animation: tabLine .5s cubic-bezier(.34, 1.56, .64, 1);
    }}
    /* 旧版 Streamlit 的标签页结构 */
    .stTabs [data-baseweb="tab"]:active {{ scale: .9; }}
    .stTabs [data-baseweb="tab"] {{
        transition: scale .45s cubic-bezier(.34, 1.8, .5, 1), background-color .25s ease, color .25s ease;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def soften(fig: go.Figure, height: int, title: str | None = None) -> go.Figure:
    """统一的 Plotly 外观：随主题切换，文字与背景保持足够对比度。"""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=13),
        title=dict(text=title, font=dict(size=15, color=INK), x=0.02) if title else None,
        margin=dict(l=16, r=16, t=56, b=16),
        showlegend=False,
        bargap=0.5,
        hoverlabel=dict(font=dict(color=INK)),
    )
    fig.update_xaxes(
        showgrid=False, linecolor=GRID, tickfont=dict(color=INK_SOFT),
        title_font=dict(color=INK_SOFT),
    )
    fig.update_yaxes(
        gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=INK_SOFT),
        title_font=dict(color=INK_SOFT),
    )
    fig.update_traces(
        marker_line_width=0, textfont=dict(color=INK, size=12),
        selector=dict(type="bar"),
    )
    fig.update_traces(error_y=dict(color=INK_SOFT), selector=dict(type="bar"))
    return fig


def _fmt_col(series: pd.Series) -> list[str]:
    """数值列按该列所需的最少小数位统一格式化，非数值原样输出。"""
    if pd.api.types.is_float_dtype(series):
        vals = [round(float(v), 4) for v in series]
        digits = max(
            (len(f"{v:.4f}".rstrip("0").split(".")[1]) for v in vals if v == v), default=0
        )
        return ["" if v != v else f"{v:.{digits}f}" for v in vals]
    return ["" if pd.isna(v) else str(v) for v in series]


def render_table(df: pd.DataFrame) -> None:
    """用 HTML 渲染表格，配色随主题切换（替代画布渲染的 st.dataframe）。"""
    esc = lambda s: html.escape(str(s)).replace("$", "&#36;")  # noqa: E731
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    cols = [_fmt_col(df[c]) for c in df.columns]
    rows = "".join(
        "<tr>" + "".join(f"<td>{esc(col[i])}</td>" for col in cols) + "</tr>"
        for i in range(len(df))
    )
    st.markdown(
        f'<div class="soft-table-wrap"><table class="soft-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>",
        unsafe_allow_html=True,
    )



# --------------------------------------------------------------------------- #
# 数据加载
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_compare() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "对比表.csv", encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def load_best() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "最优算法.csv", encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def load_run_config(rel_dir: str) -> dict:
    import json

    p = DATA_DIR / rel_dir / "run_config.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_validator():
    spec = importlib.util.spec_from_file_location("upload_validator", VALIDATOR_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ensure_recsys_importable() -> None:
    p = str(BASE / "recsys-course")
    if p not in sys.path:
        sys.path.insert(0, p)


# --------------------------------------------------------------------------- #
# 通用组件
# --------------------------------------------------------------------------- #
def metric_bar(df: pd.DataFrame, metric: str, title: str) -> go.Figure:
    std_col = f"{metric}_std"
    fig = go.Figure()
    for label in MODEL_ORDER:
        row = df[df["模型"] == label]
        if row.empty:
            continue
        y = float(row[metric].iloc[0])
        err = float(row[std_col].iloc[0]) if std_col in row.columns else 0.0
        fig.add_bar(
            name=label,
            x=[label],
            y=[y],
            error_y=dict(type="data", array=[err], visible=True, thickness=1.2),
            marker_color=MODEL_COLOR.get(label, "#888"),
            text=[f"{y:.4f}"],
            textposition="outside",
            hovertemplate=f"<b>{label}</b><br>{metric} = {y:.4f} ± {err:.4f}<extra></extra>",
        )
    soften(fig, 380, title)
    fig.update_layout(yaxis_title=metric)
    fig.update_yaxes(rangemode="tozero")
    return fig


def styled_table(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["模型"] = df["模型"]
    for m in ["NDCG@5", "NDCG@10", "HR@10", "Coverage@10"]:
        if m in df.columns and f"{m}_std" in df.columns:
            out[m] = [
                f"{a:.4f} ± {b:.4f}" for a, b in zip(df[m], df[f"{m}_std"])
            ]
    if "训练秒数" in df.columns:
        out["平均训练秒数"] = df["训练秒数"].round(1)
    return out


def topk_for_user(svc, user_id_text: str, k: int = 10) -> list[dict]:
    """Top-k 推荐（字符串安全实现，替代 recsys.service.recommend 里的 int 强转）。"""
    model_key = svc.best_model or "bpr"
    model = svc.models[model_key]
    ids = [str(x) for x in svc.dataset.user_ids]
    if user_id_text not in ids:
        return [{"提示": f"用户 {user_id_text} 不在数据集中"}]
    u = ids.index(user_id_text)
    scores = model.score(np.array([u]))[0].astype(np.float64)
    seen = np.concatenate(
        [
            svc.split.train.item[svc.split.train.user == u],
            svc.split.val.item[svc.split.val.user == u],
        ]
    )
    scores[seen] = -np.inf
    top = np.argsort(-scores)[:k]
    rows = []
    for rank, i in enumerate(top, 1):
        item_id = str(svc.dataset.item_ids[i])
        titles = getattr(svc.dataset, "item_titles", None)
        title = str(titles[i]) if titles is not None else item_id
        rows.append(
            {
                "排名": rank,
                "item_id": item_id,
                "标题": title,
                "得分": round(float(scores[i]), 4),
                "算法": MODEL_KEY.get(model_key, model_key),
            }
        )
    return rows


def badge(text: str, color: str | None = None) -> str:
    bg = color or "var(--badge-bg)"
    return (
        f'<span class="soft-badge" style="background:{bg};color:var(--badge-fg);'
        f'padding:4px 16px;border-radius:14px;font-size:15px;font-weight:600;">{text}</span>'
    )


@st.cache_data(show_spinner=False)
def cached_validate(path_str: str, mtime: float, size: int) -> dict:
    validator = load_validator()
    return validator.validate_upload(path_str)


# --------------------------------------------------------------------------- #
# 页头
# --------------------------------------------------------------------------- #
st.title("推荐算法对比与择优")
st.caption(
    "课程第三部分 · 系统集成 ｜ 两个来源不同的数据集："
    "MovieLens-100K（电影评分）+ Amazon Digital Music（电商音乐评论）"
    " ｜ 四种系统：Pop 基线、PMF、BPR、CCR"
)

compare = load_compare()
best_df = load_best()

tab_compare, tab_upload, tab_setup = st.tabs(
    ["📊 对比结果", "📤 上传数据与训练", "⚙️ 实验设置与口径"]
)


# --------------------------------------------------------------------------- #
# Tab 1：对比结果（读取交付表，秒开）
# --------------------------------------------------------------------------- #
with tab_compare:
    datasets = list(compare["数据集"].drop_duplicates())
    metric = st.selectbox(
        "对比指标", ["NDCG@10", "NDCG@5", "HR@10", "Coverage@10"], index=0
    )

    def dataset_block(name: str, show_table: bool = True):
        sub = compare[compare["数据集"] == name].copy()
        sub["_order"] = sub["模型"].map({m: i for i, m in enumerate(MODEL_ORDER)})
        sub = sub.sort_values("_order")
        brow = best_df[best_df["数据集"] == name]
        bmodel = brow["模型"].iloc[0] if not brow.empty else sub.iloc[0]["模型"]
        bndcg = (
            float(brow["NDCG@10"].iloc[0])
            if not brow.empty
            else float(sub["NDCG@10"].max())
        )
        r = sub.iloc[0]
        st.markdown(f"#### {name}")
        st.caption(
            f"{r['领域']} ｜ 用户 {int(r['用户数']):,} · 物品 {int(r['物品数']):,} · "
            f"评分 {int(r['评分数']):,} · 稀疏度 {float(r['稀疏度']):.4f}"
        )
        st.markdown(
            f"**最优算法：** {badge(bmodel)} "
            f"<span style='color:var(--ink-soft)'>NDCG@10 = {bndcg:.4f}</span>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            metric_bar(sub, metric, f"各算法 {metric}（均值 ± 标准差，3 seeds）"),
            key=f"bar_{name}_{metric}",
        )
        if show_table:
            render_table(styled_table(sub))
        return sub, bmodel, bndcg

    # ---- 两个不同来源的数据集并排展示 ----
    cols = st.columns(len(datasets))
    results = []
    for col, name in zip(cols, datasets):
        with col:
            results.append((name,) + dataset_block(name, show_table=True)[1:])

    st.caption(
        "Amazon 的 item_id 是 asin 字符串（不能 int(item_id)）；"
        "HR@10 与 Recall@10、1-call@10 数值相等，表中只保留一列。"
    )

    st.divider()
    st.markdown("#### 跨数据集横向对比")
    st.caption("同一划分方式（leave_last_relevant_out, threshold=5.0）、同一套指标、同一套算法。")
    merged = []
    for name in datasets:
        s = compare[compare["数据集"] == name].copy()
        s["_order"] = s["模型"].map({m: i for i, m in enumerate(MODEL_ORDER)})
        s = s.sort_values("_order")
        t = styled_table(s)
        t.insert(0, "数据集", name)
        merged.append(t)
    render_table(pd.concat(merged, ignore_index=True))

    best_names = {b for _, b, _ in results}
    if len(best_names) == 1:
        st.success(
            "两个**来源不同**的数据集（电影评分 vs 电商音乐评论）上结论一致：都是 "
            f"**{next(iter(best_names))}** 最优（"
            + "；".join(f"{n}: NDCG@10={v:.4f}" for n, _, v in results)
            + "）。结论不依赖单一数据源。"
        )
    else:
        st.info("两个数据集的最优算法不同，需要按数据集分别说明。")

    with st.expander("逐 seed 明细（选一个数据集查看）"):
        pick = st.selectbox("数据集", datasets, key="detail_ds")
        res_path = (
            DATA_DIR / str(compare[compare["数据集"] == pick].iloc[0]["结果目录"]) / "results.csv"
        )
        if res_path.exists():
            detail = pd.read_csv(res_path, encoding="utf-8-sig")
            keep = [
                c
                for c in ["model", "seed", "NDCG@5", "NDCG@10", "HR@10", "fit_seconds"]
                if c in detail.columns
            ]
            render_table(detail[keep])
        else:
            st.info("未找到 results.csv")


# --------------------------------------------------------------------------- #
# Tab 2：上传 → 校验 → 训练 → 推荐
# --------------------------------------------------------------------------- #
with tab_upload:
    st.markdown(
        "上传一个评分 CSV（至少包含用户、物品、评分三列，评分范围 1–5），"
        "页面会先校验、再训练四套算法、最后给出最优算法与推荐结果。"
    )
    st.caption(
        "列名支持别名：user_id/user/reviewerID/userId、item_id/item/asin/movieId、"
        "rating/overall/score、timestamp/unixReviewTime。"
    )

    col_a, col_b, col_c = st.columns([2, 1, 1])
    with col_a:
        up = st.file_uploader("上传 CSV", type=["csv"])
    with col_b:
        st.write("")
        st.write("")
        use_demo = st.button("用演示数据跑一遍", width="stretch")
    with col_c:
        st.write("")
        st.write("")
        if st.button("清除已选数据", width="stretch"):
            for key in ("data_path", "data_label", "svc", "metrics", "dataset_name"):
                st.session_state.pop(key, None)

    if up is not None:
        tmp_path = Path(tempfile.gettempdir()) / f"upload_{up.name}"
        tmp_path.write_bytes(up.getbuffer())
        st.session_state["data_path"] = str(tmp_path)
        st.session_state["data_label"] = up.name
    elif use_demo and DEMO_CSV.exists():
        st.session_state["data_path"] = str(DEMO_CSV)
        st.session_state["data_label"] = "演示数据 demo_amazon.csv（845 用户 / 9,076 行）"

    data_path = st.session_state.get("data_path")
    target_path = Path(data_path) if data_path and Path(data_path).exists() else None

    if target_path is None:
        st.info("还没有选择数据：上传一个 CSV，或点右上角用演示数据跑一遍。")

    if target_path is not None:
        stt = target_path.stat()
        with st.spinner("正在校验数据……"):
            report = cached_validate(str(target_path), stt.st_mtime, stt.st_size)

        if not report.get("ok"):
            st.error(f"校验未通过：{report.get('reason')}")
            if report.get("found_columns"):
                st.write("检测到的列：", report["found_columns"])
        else:
            stats = report["stats"]
            filters = report["filters"]
            verdict = report["verdict"]

            st.markdown("##### 校验结果：")
            if verdict == "OK":
                st.success("通过：数据可直接用于训练")
            else:
                st.warning("通过，但有需要注意的地方（见下方提示）")

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("用户数", f"{stats['n_users']:,}")
            k2.metric("物品数", f"{stats['n_items']:,}")
            k3.metric("有效评分数", f"{stats['n_ratings']:,}")
            k4.metric("稀疏度", f"{stats['sparsity']:.4f}")
            k5.metric(
                "评分范围", f"{stats['rating_min']:g}–{stats['rating_max']:g}"
            )

            with st.expander("过滤明细与警告", expanded=bool(report["warnings"])):
                f1, f2, f3, f4 = st.columns(4)
                f1.metric("原始行数", f"{filters['rows_raw']:,}")
                f2.metric("空值丢弃", f"{filters['nan_dropped']:,}")
                f3.metric("重复丢弃", f"{filters['duplicate_dropped']:,}")
                f4.metric("冷用户丢弃", f"{filters['cold_user_dropped']:,}")
                for w in report["warnings"]:
                    st.write("•", w)

            st.caption(
                f"预计耗时：单 seed ≈ {report['estimated_minutes']['1_seed']} 分钟，"
                f"3 seeds ≈ {report['estimated_minutes']['3_seeds']} 分钟"
            )

            confirm = True
            if report.get("requires_confirm"):
                st.error("评分超出 1–5，CCR 的阈值与 BPR 的二值化都会失真，结果不可与实验口径比较。")
                confirm = st.checkbox("我确认仍要在这个数据上训练（结果仅作演示）")

            if confirm and st.button("开始训练四套算法（1 seed）", type="primary"):
                ensure_recsys_importable()
                try:
                    from recsys.service import RecService
                except Exception as exc:  # noqa: BLE001
                    st.error(f"无法导入 recsys 包：{exc}")
                    RecService = None  # type: ignore

                if RecService is not None:
                    with st.status("正在训练 Pop / PMF / BPR / CCR……", expanded=True) as status:
                        st.write("加载数据并构建划分……")
                        try:
                            svc = RecService.from_csv(target_path)
                            st.write(f"划分指纹：{svc.split.fingerprint()}")
                            st.write("拟合四个模型（BPR/CCR 带验证提前停止）……")
                            svc.fit()
                            st.write("计算测试集指标……")
                            metrics = svc.evaluate()
                            st.session_state["svc"] = svc
                            st.session_state["metrics"] = metrics
                            st.session_state["dataset_name"] = up.name if up else "演示数据"
                            status.update(label="训练完成", state="complete")
                        except Exception as exc:  # noqa: BLE001
                            status.update(label="训练失败", state="error")
                            st.error(f"{type(exc).__name__}: {exc}")

    # ---------------- 训练结果展示 ----------------
    if "metrics" in st.session_state:
        svc = st.session_state["svc"]
        metrics: pd.DataFrame = st.session_state["metrics"]
        st.divider()
        st.markdown(f"##### 训练结果 · {st.session_state.get('dataset_name', '')}")

        show = metrics.reset_index().rename(columns={"model": "key"})
        show["模型"] = show["key"].map(MODEL_KEY).fillna(show["key"])
        cols = [c for c in ["NDCG@5", "NDCG@10", "HR@10", "Precision@10", "Coverage@max"] if c in show.columns]
        render_table(show[["模型"] + cols].round(4))

        best_key = svc.best_model or ""
        best_label = MODEL_KEY.get(best_key, best_key)
        st.markdown(
            f"**最优算法（按 NDCG@10）：** {badge(best_label)}",
            unsafe_allow_html=True,
        )

        if "NDCG@10" in show.columns:
            bar = show[["模型", "NDCG@10"]].copy()
            fig = go.Figure()
            for _, row in bar.iterrows():
                fig.add_bar(
                    x=[row["模型"]],
                    y=[float(row["NDCG@10"])],
                    name=row["模型"],
                    marker_color=MODEL_COLOR.get(row["模型"], "#888"),
                    text=[f"{float(row['NDCG@10']):.4f}"],
                    textposition="outside",
                )
            soften(fig, 340, "本次训练 · NDCG@10")
            st.plotly_chart(fig)

        st.markdown("##### 给指定用户生成推荐")
        try:
            users = [str(u) for u in svc.dataset.user_ids[:10]]
        except Exception:  # noqa: BLE001
            users = []
        if users:
            uc1, uc2 = st.columns([2, 2])
            pick = uc1.selectbox("选择用户 ID（取前 10 个）", users)
            k = uc2.slider("推荐数量 k", 5, 20, 10)
            if st.button("生成推荐"):
                recs = topk_for_user(svc, pick, k)
                render_table(pd.DataFrame(recs))
        st.caption(
            "推荐会屏蔽训练集与验证集里该用户已交互过的物品；item_id 一律按字符串处理，"
            "Amazon 的 asin 不会被转成整数。"
        )


# --------------------------------------------------------------------------- #
# Tab 3：实验设置与口径
# --------------------------------------------------------------------------- #
with tab_setup:
    ds3 = st.selectbox("查看哪个数据集的实验设置", list(compare["数据集"].drop_duplicates()))
    row3 = compare[compare["数据集"] == ds3].iloc[0]
    cfg = load_run_config(str(row3["结果目录"]))

    c1, c2, c3 = st.columns(3)
    c1.metric("划分指纹", str(row3["划分指纹"]))
    c2.metric("划分方式", str(row3["split"]))
    c3.metric("相关性阈值", f"{float(row3['threshold']):g}")

    c4, c5, c6, c7 = st.columns(4)
    c4.metric("训练集", f"{int(row3['n_train']):,}")
    c5.metric("验证集", f"{int(row3['n_val']):,}")
    c6.metric("测试集", f"{int(row3['n_test']):,}")
    c7.metric("种子数", f"{int(row3['n_seeds'])}")

    if cfg:
        st.markdown("##### run_config.json 摘要")
        st.json(
            {
                "dataset": cfg.get("dataset"),
                "split": cfg.get("split"),
                "split_fingerprint": cfg.get("split_fingerprint"),
                "seeds": cfg.get("seeds"),
                "max_epochs": cfg.get("max_epochs"),
                "patience": cfg.get("patience"),
                "runtime_seconds": cfg.get("runtime_seconds"),
            }
        )

    st.divider()
    st.markdown("##### 报错自查")
    with st.expander("点开查看常见报错与自查项"):
        st.markdown(
            "1. **评分范围一定要控制在 1～5 分。** CCR 是用用户平均分来设置阈值的，"
            "BPR 则是以 4 分作为二值化标准。如果把评分弄成 1～10 分，"
            "计算出来的结果就会失真，目前页面已经加了拦截。\n"
            "2. **用户评分数请大于三条。** 评分记录少于 3 条的用户会被默认为冷用户直接删掉。"
        )

    st.markdown("##### 复现命令")
    st.code(
        "python -m recsys.experiment --data 数据集/amazon_digital_music.csv "
        "--out results/amazon_digital_music --seeds 0 1 2\n"
        "python -m recsys.experiment --data 数据集/ml-100k --out results/ml100k_relevant --seeds 0 1 2",
        language="bash",
    )
    st.caption(
        "MovieLens 以 ml100k_relevant/summary.csv 为官方口径；ml100k_recheck/ 仅补齐 per_user 明细。"
    )