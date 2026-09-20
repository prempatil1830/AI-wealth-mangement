"""
visualization_tool.py
----------------------
Generates all charts and distribution diagrams for portfolio analysis.
Every function takes structured holding data and returns a Plotly figure
that Streamlit can render directly.

Libraries used:
  - plotly.express      : high-level chart creation (pie, bar, scatter)
  - plotly.graph_objects: low-level chart building (heatmap, treemap)
  - pandas              : data manipulation before charting
  - yfinance            : fetch sector/industry data for holdings
  - numpy               : for efficient frontier math
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
from typing import Optional


# ─────────────────────────────────────────────
# COLOR PALETTE — consistent across all charts
# ─────────────────────────────────────────────
COLORS = [
    "#2E86AB", "#A23B72", "#F18F01", "#C73E1D",
    "#3B1F2B", "#44BBA4", "#E94F37", "#393E41",
    "#F5A623", "#7B68EE", "#20B2AA", "#FF6347"
]

GAIN_COLOR = "#00C49F"    # green for profit
LOSS_COLOR = "#FF4757"    # red for loss
NEUTRAL_COLOR = "#A0AEC0" # grey for neutral/unknown


def generate_asset_distribution_chart(holdings: list[dict]) -> go.Figure:
    """
    Pie chart showing each stock's weight as % of total portfolio.

    Why pie chart?
        Best for showing "part of whole" — how much of YOUR money
        is in each stock at a glance.

    Args:
        holdings: list of holding dicts with "ticker" and "weight" keys

    Returns:
        Plotly Figure object (pie chart)
    """
    # Filter holdings that have valid weight
    valid = [h for h in holdings if h.get("weight") and h.get("ticker")]

    tickers = [h["ticker"] for h in valid]
    weights = [round(h["weight"] * 100, 2) for h in valid]  # convert to percentage

    fig = px.pie(
        names=tickers,
        values=weights,
        title="📊 Portfolio Asset Distribution",
        color_discrete_sequence=COLORS,
        hole=0.4,  # donut chart style — more modern than solid pie
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>Allocation: %{value:.1f}%<extra></extra>"
    )

    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="v", x=1.05),
        margin=dict(t=60, b=20, l=20, r=120),
    )

    return fig


def generate_gain_loss_chart(holdings: list[dict]) -> go.Figure:
    """
    Horizontal bar chart showing absolute P&L (profit/loss) per holding.
    Green bars = profit, Red bars = loss.

    Why horizontal bars?
        Easy to compare across many stocks. Long bars jump out visually.

    Args:
        holdings: list of holding dicts with "ticker" and "pnl" keys

    Returns:
        Plotly Figure (horizontal bar chart)
    """
    # Filter holdings with P&L data
    valid = [h for h in holdings if h.get("pnl") is not None and h.get("ticker")]

    if not valid:
        # Return empty figure with message if no P&L data
        fig = go.Figure()
        fig.update_layout(title="P&L data not available in uploaded file")
        return fig

    tickers = [h["ticker"] for h in valid]
    pnl     = [h["pnl"] for h in valid]
    pnl_pct = [h.get("pnl_pct", 0) or 0 for h in valid]

    # Color each bar based on positive/negative P&L
    bar_colors = [GAIN_COLOR if p >= 0 else LOSS_COLOR for p in pnl]

    fig = go.Figure(go.Bar(
        x=pnl,
        y=tickers,
        orientation="h",            # horizontal bars
        marker_color=bar_colors,
        text=[f"{p*100:+.1f}%" for p in pnl_pct],  # show % return on bars
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "P&L: %{x:,.0f}<br>"
            "<extra></extra>"
        )
    ))

    fig.update_layout(
        title="📈 Gain / Loss per Holding",
        xaxis_title="Profit / Loss (absolute)",
        yaxis_title="Stock",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(zeroline=True, zerolinecolor="#555", zerolinewidth=2),
        margin=dict(t=60, b=40, l=80, r=80),
    )

    return fig


def generate_sector_distribution_chart(holdings: list[dict]) -> go.Figure:
    """
    Pie chart of portfolio grouped by SECTOR (Technology, Healthcare, Finance, etc.)
    Fetches sector data for each ticker from yfinance.

    Why sector view?
        Reveals CONCENTRATION RISK — if 80% is in one sector,
        that's dangerous even if stocks look diversified.

    Args:
        holdings: list of holding dicts with "ticker" and "current_value"

    Returns:
        Plotly Figure (sector pie chart)
    """
    sector_values = {}  # { "Technology": 45000.0, "Healthcare": 12000.0, ... }

    for h in holdings:
        ticker = h.get("ticker")
        value  = h.get("current_value") or 0

        if not ticker or value == 0:
            continue

        try:
            info   = yf.Ticker(ticker).info
            sector = info.get("sector", "Unknown")
        except Exception:
            sector = "Unknown"

        sector_values[sector] = sector_values.get(sector, 0) + value

    if not sector_values:
        fig = go.Figure()
        fig.update_layout(title="Sector data unavailable")
        return fig

    fig = px.pie(
        names=list(sector_values.keys()),
        values=list(sector_values.values()),
        title="🏭 Sector Distribution",
        color_discrete_sequence=COLORS,
        hole=0.35,
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>Value: $%{value:,.0f}<br>Share: %{percent}<extra></extra>"
    )

    return fig


def generate_correlation_heatmap(holdings: list[dict], period: str = "1y") -> go.Figure:
    """
    Heatmap showing how correlated each pair of stocks is.

    Correlation interpretation:
        1.0  = stocks move identically (bad — no diversification benefit)
        0.0  = stocks move independently (good)
       -1.0  = stocks move opposite (best for hedging)

    Process:
        1. Fetch 1-year daily closing prices for all tickers
        2. Compute daily returns
        3. Calculate correlation matrix
        4. Plot as colored grid

    Args:
        holdings: list of holdings dicts
        period:   yfinance period string (default "1y")

    Returns:
        Plotly Figure (heatmap)
    """
    tickers = [h["ticker"] for h in holdings if h.get("ticker")]

    if len(tickers) < 2:
        fig = go.Figure()
        fig.update_layout(title="Need at least 2 stocks for correlation analysis")
        return fig

    # Fetch historical closing prices for all tickers at once
    try:
        price_data = yf.download(
            tickers,
            period=period,
            auto_adjust=True,
            progress=False
        )["Close"]
    except Exception:
        fig = go.Figure()
        fig.update_layout(title="Could not fetch price data for correlation")
        return fig

    # Daily percentage returns
    returns = price_data.pct_change().dropna()

    # Correlation matrix (values between -1 and 1)
    corr_matrix = returns.corr()

    # Round to 2 decimal places for display
    corr_rounded = corr_matrix.round(2)

    fig = go.Figure(go.Heatmap(
        z=corr_rounded.values,
        x=corr_rounded.columns.tolist(),
        y=corr_rounded.index.tolist(),
        colorscale="RdYlGn",       # Red=high correlation, Green=low
        zmin=-1, zmax=1,
        text=corr_rounded.values,
        texttemplate="%{text}",    # show values inside cells
        colorbar=dict(title="Correlation"),
        hovertemplate="<b>%{x} vs %{y}</b><br>Correlation: %{z:.2f}<extra></extra>"
    ))

    fig.update_layout(
        title="🔥 Stock Correlation Heatmap",
        xaxis_title="",
        yaxis_title="",
        margin=dict(t=60, b=60, l=60, r=20),
    )

    return fig


def generate_portfolio_value_history(holdings: list[dict], period: str = "1y") -> go.Figure:
    """
    Line chart of how the portfolio's TOTAL VALUE has changed over time.
    Reconstructed from current holdings × historical prices.

    Note:
        This shows performance of CURRENT holdings over the period,
        not accounting for past buy/sell transactions.

    Args:
        holdings: list of holdings with ticker + quantity
        period:   lookback period (default 1 year)

    Returns:
        Plotly Figure (line chart)
    """
    tickers    = [h["ticker"] for h in holdings if h.get("ticker")]
    quantities = {h["ticker"]: h.get("quantity") or 0 for h in holdings}

    try:
        price_data = yf.download(
            tickers,
            period=period,
            auto_adjust=True,
            progress=False
        )["Close"]
    except Exception:
        fig = go.Figure()
        fig.update_layout(title="Could not fetch historical data")
        return fig

    # Handle single ticker (returns Series instead of DataFrame)
    if isinstance(price_data, pd.Series):
        price_data = price_data.to_frame(name=tickers[0])

    # Multiply each ticker's price by its quantity to get daily holding value
    # Then sum across all tickers to get total portfolio value per day
    portfolio_value = sum(
        price_data[ticker] * quantities.get(ticker, 0)
        for ticker in tickers
        if ticker in price_data.columns
    )

    fig = go.Figure(go.Scatter(
        x=portfolio_value.index,
        y=portfolio_value.values,
        mode="lines",
        fill="tozeroy",                 # fill under the line for visual impact
        line=dict(color="#2E86AB", width=2),
        fillcolor="rgba(46, 134, 171, 0.15)",
        hovertemplate="<b>%{x}</b><br>Value: $%{y:,.0f}<extra></extra>"
    ))

    fig.update_layout(
        title="📉 Portfolio Value Over Time",
        xaxis_title="Date",
        yaxis_title="Portfolio Value ($)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(gridcolor="rgba(200,200,200,0.2)"),
        margin=dict(t=60, b=40, l=60, r=20),
    )

    return fig


def generate_allocation_treemap(holdings: list[dict]) -> go.Figure:
    """
    Treemap visualization — hierarchical view of portfolio.
    Structure: Sector → Stock → Box size = weight

    Why treemap?
        Best chart for showing nested proportions.
        Instantly shows: which sector dominates, which stocks within it are biggest.

    Args:
        holdings: list of holding dicts

    Returns:
        Plotly Figure (treemap)
    """
    # Fetch sector for each holding
    records = []
    for h in holdings:
        ticker = h.get("ticker")
        value  = h.get("current_value") or 0
        if not ticker or value == 0:
            continue
        try:
            sector = yf.Ticker(ticker).info.get("sector", "Unknown")
        except Exception:
            sector = "Unknown"
        records.append({
            "ticker": ticker,
            "sector": sector,
            "value":  value,
            "weight_pct": round((h.get("weight") or 0) * 100, 1)
        })

    if not records:
        fig = go.Figure()
        fig.update_layout(title="No data for treemap")
        return fig

    df = pd.DataFrame(records)

    fig = px.treemap(
        df,
        path=["sector", "ticker"],    # hierarchy: Sector → Ticker
        values="value",
        color="weight_pct",
        color_continuous_scale="Blues",
        title="🗂️ Portfolio Allocation Treemap (Sector → Stock)",
        hover_data={"weight_pct": ":.1f"}
    )

    fig.update_layout(margin=dict(t=60, b=20, l=20, r=20))

    return fig


def generate_risk_return_scatter(holdings: list[dict], period: str = "1y") -> go.Figure:
    """
    Scatter plot: each stock plotted as (annualized risk, annualized return).
    Shows the risk-return tradeoff of individual holdings.

    Quadrants:
        Top-left:     Low risk, high return  (IDEAL)
        Top-right:    High risk, high return (aggressive)
        Bottom-left:  Low risk, low return   (conservative/defensive)
        Bottom-right: High risk, low return  (AVOID)

    Args:
        holdings: list of holdings
        period:   lookback period

    Returns:
        Plotly Figure (scatter plot)
    """
    tickers = [h["ticker"] for h in holdings if h.get("ticker")]

    try:
        price_data = yf.download(
            tickers, period=period, auto_adjust=True, progress=False
        )["Close"]
    except Exception:
        fig = go.Figure()
        fig.update_layout(title="Could not fetch data for risk-return chart")
        return fig

    if isinstance(price_data, pd.Series):
        price_data = price_data.to_frame(name=tickers[0])

    returns = price_data.pct_change().dropna()

    # Annualized return: mean daily return × 252 trading days
    ann_return = (returns.mean() * 252 * 100).round(2)

    # Annualized volatility (risk): std of daily return × √252
    ann_risk   = (returns.std() * np.sqrt(252) * 100).round(2)

    fig = go.Figure()

    for ticker in tickers:
        if ticker not in ann_return or ticker not in ann_risk:
            continue

        # Color by return: green if positive, red if negative
        color = GAIN_COLOR if ann_return[ticker] >= 0 else LOSS_COLOR

        fig.add_trace(go.Scatter(
            x=[ann_risk[ticker]],
            y=[ann_return[ticker]],
            mode="markers+text",
            marker=dict(size=14, color=color, opacity=0.8),
            text=[ticker],
            textposition="top center",
            name=ticker,
            hovertemplate=(
                f"<b>{ticker}</b><br>"
                f"Risk: {ann_risk[ticker]:.1f}%<br>"
                f"Return: {ann_return[ticker]:.1f}%<extra></extra>"
            )
        ))

    # Add quadrant lines at median risk/return
    if len(ann_risk) > 0:
        med_risk   = float(ann_risk.median())
        med_return = float(ann_return.median())
        fig.add_hline(y=med_return, line_dash="dash", line_color="grey", opacity=0.5)
        fig.add_vline(x=med_risk,   line_dash="dash", line_color="grey", opacity=0.5)

    fig.update_layout(
        title="⚖️ Risk vs Return per Stock",
        xaxis_title="Annualized Risk (Volatility %)",
        yaxis_title="Annualized Return (%)",
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="rgba(200,200,200,0.2)"),
        yaxis=dict(gridcolor="rgba(200,200,200,0.2)"),
    )

    return fig


def generate_summary_dashboard(holdings: list[dict]) -> go.Figure:
    """
    A 2×2 multi-panel figure combining four key charts into one dashboard view:
        [Asset Distribution Pie]  [Gain/Loss Bar Chart]
        [Sector Distribution Pie] [Risk-Return Scatter ]

    This is the "first screen" view — a complete overview in one glance.

    Args:
        holdings: list of holding dicts

    Returns:
        Plotly Figure with 4 subplots
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Asset Distribution",
            "Gain / Loss per Holding",
            "Sector Breakdown",
            "Risk vs Return"
        ),
        specs=[
            [{"type": "pie"},    {"type": "bar"}],
            [{"type": "pie"},    {"type": "scatter"}]
        ],
        vertical_spacing=0.15,
        horizontal_spacing=0.1
    )

    # ── Panel 1: Asset Distribution Pie ──
    valid = [h for h in holdings if h.get("weight") and h.get("ticker")]
    fig.add_trace(go.Pie(
        labels=[h["ticker"] for h in valid],
        values=[h["weight"] * 100 for h in valid],
        name="Allocation",
        hole=0.35,
        marker_colors=COLORS[:len(valid)]
    ), row=1, col=1)

    # ── Panel 2: Gain/Loss Bar ──
    pnl_valid = [h for h in holdings if h.get("pnl") is not None]
    if pnl_valid:
        fig.add_trace(go.Bar(
            x=[h["ticker"] for h in pnl_valid],
            y=[h["pnl"] for h in pnl_valid],
            marker_color=[GAIN_COLOR if h["pnl"] >= 0 else LOSS_COLOR for h in pnl_valid],
            name="P&L"
        ), row=1, col=2)

    # ── Panel 3: Sector Pie ──
    sector_values = {}
    for h in holdings:
        try:
            sector = yf.Ticker(h["ticker"]).info.get("sector", "Unknown")
            sector_values[sector] = sector_values.get(sector, 0) + (h.get("current_value") or 0)
        except Exception:
            pass

    if sector_values:
        fig.add_trace(go.Pie(
            labels=list(sector_values.keys()),
            values=list(sector_values.values()),
            name="Sectors",
            hole=0.35,
            marker_colors=COLORS[3:3+len(sector_values)]
        ), row=2, col=1)

    fig.update_layout(
        title_text="📊 Portfolio Analysis Dashboard",
        height=750,
        showlegend=False,
        margin=dict(t=80, b=20, l=20, r=20),
    )

    return fig