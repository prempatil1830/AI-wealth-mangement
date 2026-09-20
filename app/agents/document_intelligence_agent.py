"""
document_intelligence_agent.py
--------------------------------
The Document Intelligence Agent is responsible for:
  1. Accepting any user-uploaded file (Excel, CSV, PDF)
  2. Parsing and extracting portfolio holdings + financial entities
  3. Enriching data with live market prices
  4. Generating all visualization charts
  5. Producing an AI-written interpretation of the portfolio
  6. Feeding extracted data to Risk Agent + Portfolio Agent

This agent is the BRIDGE between user files and the rest of the system.
It does NOT replace any existing agent — it feeds data INTO them.

Design pattern: Orchestrator Agent
  - Calls tools in sequence
  - Decides which path to take based on file type and content
  - Aggregates outputs from multiple tools into one unified result

Libraries:
  - yfinance              : enrich holdings with live prices after parsing
  - groq                : generate AI interpretation via Groq API
  - pathlib               : detect file extension cleanly
"""

import os
import logging
from pathlib import Path
from typing import Optional

import yfinance as yf
from groq import Groq
from app.config.settings import settings

logger = logging.getLogger(__name__)

from app.tools.excel_parser_tool import parse_excel_portfolio
from app.tools.pdf_parser_tool import parse_pdf_portfolio
from app.tools.visualization_tool import (
    generate_asset_distribution_chart,
    generate_gain_loss_chart,
    generate_sector_distribution_chart,
    generate_correlation_heatmap,
    generate_portfolio_value_history,
    generate_allocation_treemap,
    generate_risk_return_scatter,
    generate_summary_dashboard,
)


# ─────────────────────────────────────────────
# FILE TYPE CONSTANTS
# ─────────────────────────────────────────────
EXCEL_EXTENSIONS = {".xlsx", ".xls", ".csv"}
PDF_EXTENSIONS   = {".pdf"}


class DocumentIntelligenceAgent:
    """
    The Document Intelligence Agent.

    Attributes:
        model_name: Groq model name to use for AI interpretation.
        llm_client: Configured Groq client instance.
    """

    def __init__(self, model_name: str = "llama-3.3-70b-versatile", api_key: str | None = None):
        """
        Initialize the agent with Groq.

        Args:
            model_name: Groq model to call for interpretation text.
            api_key:    Groq API key. If None, reads from GROQ_API_KEY env var.
        """
        self.model_name = model_name

        # Configure Groq — uses GROQ_API_KEY from env if api_key is None
        resolved_key = api_key or settings.GROQ_API_KEY
        if resolved_key:
            self.llm_client = Groq(api_key=resolved_key)
            logger.info("Groq model '%s' configured successfully", self.model_name)
        else:
            self.llm_client = None
            logger.warning(
                "No GROQ_API_KEY found — AI interpretation will be skipped"
            )

    # ─────────────────────────────────────────────
    # MAIN ENTRY POINT
    # ─────────────────────────────────────────────

    def analyze(self, file_path: str) -> dict:
        """
        MAIN METHOD — runs the full analysis pipeline on an uploaded file.

        Pipeline:
            Step 1: Detect file type
            Step 2: Parse file → extract holdings / text
            Step 3: Enrich holdings with live market data
            Step 4: Generate all charts
            Step 5: Generate AI interpretation
            Step 6: Package result for API response + downstream agents

        Args:
            file_path: absolute path to the uploaded file

        Returns:
            Full analysis result dict — see _build_result() for structure.

        Raises:
            ValueError: if file type is not supported
        """
        # Step 1 — Detect file type from extension
        file_type = self._detect_file_type(file_path)

        # Step 2 — Parse based on file type
        if file_type == "excel":
            parsed = self._parse_excel(file_path)
        elif file_type == "pdf":
            parsed = self._parse_pdf(file_path)
        else:
            raise ValueError(f"Unsupported file type. Please upload .xlsx, .csv, or .pdf")

        # Step 3 — Enrich holdings with live data (prices, PE ratio, etc.)
        if parsed.get("holdings"):
            parsed["holdings"] = self._enrich_with_live_data(parsed["holdings"])

        # Step 4 — Generate charts (only if we have holdings data)
        charts = {}
        if parsed.get("holdings") and len(parsed["holdings"]) > 0:
            charts = self._generate_all_charts(parsed["holdings"])

        # Step 5 — Generate AI interpretation via Groq
        ai_interpretation = ""
        if self.llm_client and parsed.get("holdings"):
            ai_interpretation = self._generate_ai_interpretation(parsed)

        # Step 6 — Build and return result
        return self._build_result(parsed, charts, ai_interpretation, file_type)

    # ─────────────────────────────────────────────
    # STEP 1: FILE TYPE DETECTION
    # ─────────────────────────────────────────────

    def _detect_file_type(self, file_path: str) -> str:
        """
        Detects file type from extension.

        Args:
            file_path: path string

        Returns:
            "excel" | "pdf"

        Raises:
            ValueError if extension is not recognized
        """
        ext = Path(file_path).suffix.lower()

        if ext in EXCEL_EXTENSIONS:
            return "excel"
        elif ext in PDF_EXTENSIONS:
            return "pdf"
        else:
            raise ValueError(f"Unsupported extension: {ext}")

    # ─────────────────────────────────────────────
    # STEP 2: PARSING
    # ─────────────────────────────────────────────

    def _parse_excel(self, file_path: str) -> dict:
        """
        Calls excel_parser_tool to parse the file.

        Returns:
            Parsed result dict from parse_excel_portfolio()
            Always has keys: holdings, total_value, num_holdings, invalid_tickers
        """
        result = parse_excel_portfolio(file_path)

        # Add metadata
        result["file_name"] = Path(file_path).name
        result["file_type"] = "excel"
        result["parse_mode"] = "structured"

        return result

    def _parse_pdf(self, file_path: str) -> dict:
        """
        Calls pdf_parser_tool to parse the file.
        Handles both structured (broker statements) and unstructured (reports) PDFs.

        Returns:
            Parsed result dict from parse_pdf_portfolio()
        """
        result = parse_pdf_portfolio(file_path)

        result["file_name"] = Path(file_path).name
        result["file_type"] = "pdf"

        # If PDF had a holdings table, convert it to our standard format
        if result.get("holdings_df") is not None:
            from app.tools.excel_parser_tool import detect_column_schema, normalize_holdings, calculate_weights
            df = result["holdings_df"]
            schema   = detect_column_schema(df)
            holdings = normalize_holdings(df, schema)
            holdings = calculate_weights(holdings)
            result["holdings"]     = holdings
            result["total_value"]  = sum(h.get("current_value") or 0 for h in holdings)
            result["num_holdings"] = len(holdings)
        else:
            # Unstructured PDF — no holdings table found
            result["holdings"]     = []
            result["total_value"]  = 0
            result["num_holdings"] = 0

        return result

    # ─────────────────────────────────────────────
    # STEP 3: ENRICH WITH LIVE DATA
    # ─────────────────────────────────────────────

    def _enrich_with_live_data(self, holdings: list[dict]) -> list[dict]:
        """
        For each holding, fetches live market data from yfinance to fill in
        any missing fields AND add fresh market context.

        Fields added/updated:
            - current_price  : latest market price (overrides stale file data)
            - live_value     : quantity × current live price
            - live_pnl       : live_value - (quantity × avg_price)
            - live_pnl_pct   : percentage return based on live price
            - company_name   : full company name
            - sector         : industry sector
            - pe_ratio       : price-to-earnings ratio
            - market_cap     : total market capitalization
            - day_change_pct : today's price change %

        Args:
            holdings: list of holding dicts from parser

        Returns:
            Same list with enriched fields added to each holding
        """
        enriched = []

        for h in holdings:
            ticker = h.get("ticker")
            if not ticker:
                enriched.append(h)
                continue

            try:
                info = yf.Ticker(ticker).info

                # Live price — use regularMarketPrice or currentPrice
                live_price = (
                    info.get("regularMarketPrice") or
                    info.get("currentPrice") or
                    info.get("previousClose") or
                    h.get("current_price")  # fall back to file data
                )

                h["current_price"]  = live_price
                h["company_name"]   = info.get("longName", ticker)
                h["sector"]         = info.get("sector", "Unknown")
                h["industry"]       = info.get("industry", "Unknown")
                h["pe_ratio"]       = info.get("trailingPE")
                h["market_cap"]     = info.get("marketCap")
                h["day_change_pct"] = info.get("regularMarketChangePercent")
                h["52w_high"]       = info.get("fiftyTwoWeekHigh")
                h["52w_low"]        = info.get("fiftyTwoWeekLow")

                # Recalculate live value and P&L with fresh price
                qty = h.get("quantity") or 0
                avg = h.get("avg_price") or 0

                if live_price and qty:
                    h["live_value"]   = round(live_price * qty, 2)
                    if avg:
                        h["live_pnl"]     = round((live_price - avg) * qty, 2)
                        h["live_pnl_pct"] = round((live_price - avg) / avg, 4) if avg > 0 else 0

            except Exception as e:
                # Don't fail the whole analysis if one ticker fails
                h["enrich_error"] = str(e)

            enriched.append(h)

        return enriched

    # ─────────────────────────────────────────────
    # STEP 4: CHART GENERATION
    # ─────────────────────────────────────────────

    def _generate_all_charts(self, holdings: list[dict]) -> dict:
        """
        Generates all visualization charts for the holdings.
        Each chart is a Plotly Figure that Streamlit renders with st.plotly_chart().

        Returns:
            Dict of chart name → Plotly Figure:
            {
                "summary_dashboard":      Figure,   ← 2x2 overview
                "asset_distribution":     Figure,   ← pie chart
                "gain_loss":              Figure,   ← bar chart
                "sector_distribution":    Figure,   ← pie chart
                "correlation_heatmap":    Figure,   ← heatmap grid
                "portfolio_value_history":Figure,   ← line chart
                "allocation_treemap":     Figure,   ← treemap
                "risk_return_scatter":    Figure,   ← scatter
            }
        """
        charts = {}

        # Summary dashboard first (shown prominently at top of UI)
        try:
            charts["summary_dashboard"] = generate_summary_dashboard(holdings)
        except Exception as e:
            charts["summary_dashboard_error"] = str(e)

        # Individual charts
        chart_generators = {
            "asset_distribution":      lambda: generate_asset_distribution_chart(holdings),
            "gain_loss":               lambda: generate_gain_loss_chart(holdings),
            "sector_distribution":     lambda: generate_sector_distribution_chart(holdings),
            "allocation_treemap":      lambda: generate_allocation_treemap(holdings),
            "risk_return_scatter":     lambda: generate_risk_return_scatter(holdings),
        }

        # Correlation and history only useful for 2+ stocks
        if len(holdings) >= 2:
            chart_generators["correlation_heatmap"]     = lambda: generate_correlation_heatmap(holdings)
            chart_generators["portfolio_value_history"] = lambda: generate_portfolio_value_history(holdings)

        for chart_name, generator in chart_generators.items():
            try:
                charts[chart_name] = generator()
            except Exception as e:
                # Log error but don't stop — show other charts
                charts[f"{chart_name}_error"] = str(e)

        return charts

    # ─────────────────────────────────────────────
    # STEP 5: AI INTERPRETATION
    # ─────────────────────────────────────────────

    def _generate_ai_interpretation(self, parsed: dict) -> str:
        """
        Calls the LLM to generate a human-readable, expert-level interpretation
        of the user's portfolio.

        The interpretation covers:
          - Portfolio composition summary
          - Concentration risks identified
          - Sector exposure assessment
          - Diversification quality
          - Notable P&L observations
          - Plain English suggestions for improvement

        Args:
            parsed: full parsed result dict

        Returns:
            AI-written interpretation as a string.
        """
        holdings = parsed.get("holdings", [])
        total    = parsed.get("total_value", 0)

        # Build a concise holdings summary for the LLM prompt
        # We don't dump the entire holdings dict — too many tokens
        holding_lines = []
        for h in holdings:
            line = (
                f"- {h.get('company_name', h.get('ticker'))}"
                f" ({h.get('ticker')}): "
                f"Weight={round((h.get('weight') or 0)*100, 1)}%, "
                f"Sector={h.get('sector', 'Unknown')}, "
                f"P&L={h.get('live_pnl_pct', h.get('pnl_pct')) or 'N/A'}"
            )
            holding_lines.append(line)

        holdings_summary = "\n".join(holding_lines)

        # Craft the prompt — explicit instructions produce structured output
        prompt = f"""You are a senior wealth management advisor. 
Analyze this investment portfolio and provide a professional interpretation.

PORTFOLIO SUMMARY:
Total Value: ${total:,.0f}
Number of Holdings: {len(holdings)}

HOLDINGS:
{holdings_summary}

Please provide:
1. **Portfolio Overview** — What kind of portfolio is this? (growth/value/defensive/mixed)
2. **Concentration Risk** — Are any single stocks or sectors over-represented?
3. **Diversification Quality** — How well-diversified is this portfolio?
4. **Performance Snapshot** — What's doing well and what's underperforming?
5. **Key Risks** — What are the top 2-3 risks an investor should be aware of?
6. **Actionable Suggestions** — 3 specific, practical recommendations to improve this portfolio.

Write in clear, professional language. Be specific with numbers. Avoid generic advice."""

        try:
            # Groq API call
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=1500,
            )
            
            content = response.choices[0].message.content
            if content:
                return content
            else:
                logger.warning("Groq returned empty response")
                return "AI interpretation empty."

        except Exception as e:
            logger.exception("Groq interpretation failed")
            return f"AI interpretation unavailable: {str(e)}"

    # ─────────────────────────────────────────────
    # STEP 6: BUILD FINAL RESULT
    # ─────────────────────────────────────────────

    def _build_result(
        self,
        parsed: dict,
        charts: dict,
        ai_interpretation: str,
        file_type: str
    ) -> dict:
        """
        Assembles the final result dict that gets returned by analyze().
        This is what the API route sends back, and what Streamlit consumes.

        Structure:
        {
            "status":            "success",
            "file_type":         "excel" | "pdf",
            "parse_mode":        "structured" | "unstructured",
            "holdings":          [...],        ← enriched holdings list
            "total_value":       125000.0,
            "num_holdings":      5,
            "invalid_tickers":   ["XYZ"],
            "charts":            { name: Figure, ... },
            "ai_interpretation": "...",
            "key_entities":      { tickers, amounts, ... },  ← PDFs only
            "text_chunks":       [...],                       ← PDFs only, for RAG
            "ready_for_risk_agent":      True,
            "ready_for_portfolio_agent": True,
        }
        """
        holdings = parsed.get("holdings", [])

        # Determine if downstream agents can use this data
        # Risk agent needs at least 1 valid ticker with price history
        # Portfolio agent needs at least 2 tickers to optimize weights
        ready_for_risk      = len(holdings) >= 1
        ready_for_portfolio = len(holdings) >= 2

        result = {
            "status":                    "success",
            "file_type":                 file_type,
            "file_name":                 parsed.get("file_name", ""),
            "parse_mode":                parsed.get("parse_mode", "structured"),
            "holdings":                  holdings,
            "total_value":               parsed.get("total_value", 0),
            "num_holdings":              parsed.get("num_holdings", 0),
            "invalid_tickers":           parsed.get("invalid_tickers", []),
            "charts":                    charts,
            "ai_interpretation":         ai_interpretation,
            "ready_for_risk_agent":      ready_for_risk,
            "ready_for_portfolio_agent": ready_for_portfolio,
        }

        # Add PDF-specific fields
        if file_type == "pdf":
            result["key_entities"] = parsed.get("key_entities", {})
            result["text_chunks"]  = parsed.get("text_chunks", [])
            result["broker"]       = parsed.get("broker", "unknown")

        return result


    # ─────────────────────────────────────────────
    # UTILITY: EXTRACT HOLDINGS FOR DOWNSTREAM AGENTS
    # ─────────────────────────────────────────────

    @staticmethod
    def extract_tickers(result: dict) -> list[str]:
        """
        Utility to extract just the list of ticker symbols from an analysis result.
        Used by Planner Agent to pass tickers to Risk/Portfolio agents.

        Args:
            result: output of analyze()

        Returns:
            List of ticker strings e.g. ["AAPL", "MSFT", "GOOGL"]
        """
        return [h["ticker"] for h in result.get("holdings", []) if h.get("ticker")]

    @staticmethod
    def extract_weights(result: dict) -> dict:
        """
        Utility to extract ticker → weight mapping from analysis result.
        Used by Portfolio Agent as the "current weights" baseline for rebalancing.

        Args:
            result: output of analyze()

        Returns:
            Dict e.g. { "AAPL": 0.40, "MSFT": 0.38, "GOOGL": 0.22 }
        """
        return {
            h["ticker"]: h.get("weight") or 0
            for h in result.get("holdings", [])
            if h.get("ticker")
        }