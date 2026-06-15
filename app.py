from __future__ import annotations

from textwrap import dedent

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from openai import OpenAI


st.set_page_config(
    page_title="오늘의 종목 대시보드",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Noto Sans KR', sans-serif;
    }

    .main {
        background: linear-gradient(180deg, #f7f9fc 0%, #ffffff 100%);
    }

    .section-title {
        font-size: 1.15rem;
        font-weight: 800;
        color: #0f172a;
        margin: 0.6rem 0 0.5rem 0;
    }

    .subtle-note {
        color: #64748b;
        font-size: 0.92rem;
        margin-bottom: 0.35rem;
    }

    .card-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 0.8rem 0 1.2rem 0;
    }

    .stock-card {
        background: rgba(255, 255, 255, 0.95);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 18px;
        padding: 1rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
        min-height: 118px;
    }

    .stock-name {
        font-size: 1rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0.35rem;
    }

    .stock-price {
        font-size: 1.35rem;
        font-weight: 800;
        color: #111827;
        margin-bottom: 0.2rem;
    }

    .stock-change {
        font-size: 0.95rem;
        font-weight: 800;
    }

    .chat-box {
        background: rgba(255, 255, 255, 0.95);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 18px;
        padding: 1rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
    }

    @media (max-width: 1200px) {
        .card-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }

    @media (max-width: 768px) {
        .card-grid { grid-template-columns: 1fr; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


KOREAN_STOCKS = [
    ("삼성전자", "005930.KS"),
    ("SK하이닉스", "000660.KS"),
    ("LG에너지솔루션", "373220.KS"),
    ("삼성바이오로직스", "207940.KS"),
    ("현대차", "005380.KS"),
    ("기아", "000270.KS"),
    ("NAVER", "035420.KS"),
    ("카카오", "035720.KS"),
    ("셀트리온", "068270.KS"),
    ("POSCO홀딩스", "005490.KS"),
]

FOREIGN_STOCKS = [
    ("Apple", "AAPL"),
    ("Microsoft", "MSFT"),
    ("NVIDIA", "NVDA"),
    ("Amazon", "AMZN"),
    ("Tesla", "TSLA"),
]


@st.cache_data(ttl=300)
def load_price_data(tickers: tuple[str, ...], period: str) -> pd.DataFrame:
    return yf.download(
        list(tickers),
        period=period,
        group_by="ticker",
        auto_adjust=False,
        threads=True,
        progress=False,
    )


def format_price(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:,.0f}"


def get_latest_metrics(data: pd.DataFrame, ticker: str) -> tuple[float | None, float | None, float | None]:
    try:
        if isinstance(data.columns, pd.MultiIndex):
            close = data[(ticker, "Close")].dropna()
        else:
            close = data["Close"].dropna()
        if len(close) < 2:
            return None, None, None
        latest = float(close.iloc[-1])
        prev = float(close.iloc[-2])
        change_pct = ((latest - prev) / prev) * 100 if prev else None
        return latest, prev, change_pct
    except Exception:
        return None, None, None


def extract_close_series(data: pd.DataFrame, ticker: str) -> pd.Series:
    if isinstance(data.columns, pd.MultiIndex):
        return data[(ticker, "Close")].dropna()
    return data["Close"].dropna()


def extract_ohlc(data: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if isinstance(data.columns, pd.MultiIndex):
        df = data[[ (ticker, "Open"), (ticker, "High"), (ticker, "Low"), (ticker, "Close") ]].copy()
        df.columns = ["Open", "High", "Low", "Close"]
    else:
        df = data[["Open", "High", "Low", "Close"]].copy()
    return df.dropna()


def build_line_chart(stock_map: list[tuple[str, str]], period: str, title: str) -> go.Figure:
    data = load_price_data(tuple(t for _, t in stock_map), period)
    fig = go.Figure()
    for name, ticker in stock_map:
        try:
            close = extract_close_series(data, ticker)
            if close.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=close.index,
                    y=close.values,
                    mode="lines",
                    name=name,
                    line=dict(width=2),
                )
            )
        except Exception:
            continue

    fig.update_layout(
        title=title,
        height=520,
        margin=dict(l=20, r=20, t=60, b=20),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        font=dict(family="Noto Sans KR, sans-serif"),
        xaxis_title="날짜",
        yaxis_title="종가",
    )
    return fig


def build_volatility_chart(stock_map: list[tuple[str, str]], period: str, title: str) -> go.Figure:
    data = load_price_data(tuple(t for _, t in stock_map), period)
    names: list[str] = []
    vols: list[float] = []

    for name, ticker in stock_map:
        try:
            df = extract_ohlc(data, ticker)
            if df.empty:
                continue
            daily_range_pct = ((df["High"] - df["Low"]) / df["Close"]) * 100
            names.append(name)
            vols.append(float(daily_range_pct.mean()))
        except Exception:
            continue

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=vols,
                marker_color="#2563eb",
                text=[f"{v:.2f}%" for v in vols],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title=title,
        height=460,
        margin=dict(l=20, r=20, t=60, b=20),
        template="plotly_white",
        font=dict(family="Noto Sans KR, sans-serif"),
        xaxis_title="종목",
        yaxis_title="평균 일간 변동성(%)",
    )
    return fig


def render_cards(stock_map: list[tuple[str, str]], data: pd.DataFrame) -> None:
    card_html = []
    for name, ticker in stock_map:
        latest, _, change_pct = get_latest_metrics(data, ticker)
        if change_pct is None or latest is None:
            change_text = "데이터 없음"
            change_color = "#64748b"
        else:
            sign = "+" if change_pct >= 0 else ""
            change_text = f"{sign}{change_pct:.2f}%"
            change_color = "#FF4444" if change_pct >= 0 else "#0066CC"

        card_html.append(
            dedent(
                f"""
                <div class="stock-card">
                    <div class="stock-name">{name}</div>
                    <div class="stock-price">{format_price(latest)}</div>
                    <div class="stock-change" style="color:{change_color};">{change_text}</div>
                </div>
                """
            ).strip()
        )

    st.markdown(
        dedent(
            f"""
            <div class="card-grid">
            {"".join(card_html)}
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )


def build_market_summary(data: pd.DataFrame, stock_map: list[tuple[str, str]]) -> str:
    lines = []
    for name, ticker in stock_map[:5]:
        latest, _, change_pct = get_latest_metrics(data, ticker)
        if latest is None or change_pct is None:
            continue
        sign = "+" if change_pct >= 0 else ""
        lines.append(f"{name}: 현재가 {latest:,.0f}, 등락률 {sign}{change_pct:.2f}%")
    return "\n".join(lines) if lines else "최근 시세 데이터를 충분히 가져오지 못했습니다."


def ask_openai(api_key: str, question: str, market_summary: str) -> str:
    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model="gpt-4o-mini",
        input=[
            {
                "role": "system",
                "content": (
                    "너는 주식 데이터 요약 챗봇이다. "
                    "사용자가 업로드된 시장 요약과 대시보드 데이터를 바탕으로 질문할 때만 답한다. "
                    "확실하지 않으면 모른다고 말하고, 투자 결정을 단정적으로 권하지 말아라."
                ),
            },
            {
                "role": "user",
                "content": f"시장 요약:\n{market_summary}\n\n질문:\n{question}",
            },
        ],
    )
    return getattr(response, "output_text", "") or "응답을 생성하지 못했습니다."


st.title("오늘의 종목 대시보드")
st.caption("yfinance 기반으로 한국 종목 10개와 해외 종목의 가격 흐름, 변동성을 한 화면에서 확인합니다.")

period_label = st.sidebar.selectbox("조회 기간", ["7일", "30일", "90일"], index=1)
period_map = {"7일": "7d", "30일": "30d", "90일": "90d"}
selected_period = period_map[period_label]

st.sidebar.markdown("---")
api_key = st.sidebar.text_input("OpenAI API Key", type="password", help="챗봇 기능에만 사용됩니다.")
use_chatbot = bool(api_key.strip())

st.markdown('<div class="section-title">상단 - 한국 종목 10개</div>', unsafe_allow_html=True)
korean_data = load_price_data(tuple(t for _, t in KOREAN_STOCKS), selected_period)
render_cards(KOREAN_STOCKS, korean_data)

st.markdown('<div class="section-title">중단 - 종가 추이</div>', unsafe_allow_html=True)
st.markdown('<div class="subtle-note">최근 30일 기준으로 비교합니다.</div>', unsafe_allow_html=True)
tab_kr, tab_us = st.tabs(["한국", "해외"])

with tab_kr:
    st.plotly_chart(build_line_chart(KOREAN_STOCKS, "30d", "한국 종목 종가 추이"), use_container_width=True)

with tab_us:
    st.plotly_chart(build_line_chart(FOREIGN_STOCKS, "30d", "해외 종목 종가 추이"), use_container_width=True)

st.markdown('<div class="section-title">하단 - 일간 변동성</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="subtle-note">선택한 조회 기간({period_label}) 기준 평균 일간 변동성을 보여줍니다.</div>',
    unsafe_allow_html=True,
)

vol_tab_kr, vol_tab_us = st.tabs(["한국 변동성", "해외 변동성"])
with vol_tab_kr:
    st.plotly_chart(build_volatility_chart(KOREAN_STOCKS, selected_period, "한국 종목 평균 일간 변동성"), use_container_width=True)

with vol_tab_us:
    st.plotly_chart(build_volatility_chart(FOREIGN_STOCKS, selected_period, "해외 종목 평균 일간 변동성"), use_container_width=True)

st.markdown('<div class="section-title">챗봇 - GPT API</div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="subtle-note">
    OpenAI API Key를 입력하면 현재 대시보드 데이터 기반으로 질문에 답하는 챗봇이 활성화됩니다.
    </div>
    """,
    unsafe_allow_html=True,
)

market_summary = build_market_summary(korean_data, KOREAN_STOCKS)

with st.container(border=True):
    if not use_chatbot:
        st.info("사이드바에 OpenAI API Key를 입력하면 챗봇을 사용할 수 있습니다.")
    else:
        if "chat_messages" not in st.session_state:
            st.session_state.chat_messages = []

        for message in st.session_state.chat_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        prompt = st.chat_input("예: 삼성전자와 SK하이닉스 중 오늘 흐름이 더 강한 종목은?")
        if prompt:
            st.session_state.chat_messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("GPT가 주식 데이터를 분석 중입니다..."):
                    try:
                        answer = ask_openai(api_key, prompt, market_summary)
                    except Exception as exc:
                        answer = f"챗봇 호출 중 오류가 발생했습니다: {exc}"
                st.markdown(answer)
            st.session_state.chat_messages.append({"role": "assistant", "content": answer})
