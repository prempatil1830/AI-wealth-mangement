"""
document_analysis_service.py
------------------------------
Business logic layer that orchestrates the Document Intelligence Agent
with downstream agents (Risk, Portfolio).

This service is called by the API route and handles:
  1. File saving (temp storage)
  2. Running Document Intelligence Agent
  3. Optionally triggering Risk Agent on extracted holdings
  4. Optionally triggering Portfolio Agent on extracted holdings
  5. Packaging the complete response

This keeps all orchestration logic OUT of the API route
and OUT of the agent itself — clean separation of concerns.
"""

import os
import shutil
import uuid
from pathlib import Path
from typing import Optional

from app.agents.document_intelligence_agent import DocumentIntelligenceAgent


# Directory where uploaded files are temporarily stored
UPLOAD_DIR = Path("data/raw")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def save_uploaded_file(file_bytes: bytes, original_filename: str) -> str:
    """
    Saves uploaded file bytes to the data/raw/ directory with a unique name.
    Using UUID prevents filename collisions for concurrent users.

    Args:
        file_bytes:        raw bytes of the uploaded file
        original_filename: original name (e.g. "portfolio.xlsx")

    Returns:
        Absolute path to the saved file
    """
    ext       = Path(original_filename).suffix.lower()
    unique_id = uuid.uuid4().hex[:8]                         # e.g. "a3f7c2b1"
    filename  = f"{unique_id}_{original_filename}"           # e.g. "a3f7c2b1_portfolio.xlsx"
    file_path = UPLOAD_DIR / filename

    with open(file_path, "wb") as f:
        f.write(file_bytes)

    return str(file_path)


def cleanup_file(file_path: str) -> None:
    """
    Deletes a temporary uploaded file after analysis is complete.
    Good practice: don't store user financial data longer than needed.

    Args:
        file_path: path to delete
    """
    try:
        os.remove(file_path)
    except FileNotFoundError:
        pass  # already deleted, no problem


def analyze_document(
    file_path: str,
    model_name: str = "llama-3.3-70b-versatile",
    run_risk_analysis: bool = True,
    run_portfolio_optimization: bool = False,
    risk_agent=None,
    portfolio_agent=None,
) -> dict:
    """
    MAIN SERVICE FUNCTION.
    Runs the full document analysis pipeline and optionally
    triggers Risk + Portfolio agents on the extracted holdings.

    Args:
        file_path:                  path to uploaded file
        llm_client:                 LLM client for AI interpretation
        run_risk_analysis:          if True, auto-run Risk Agent on extracted holdings
        run_portfolio_optimization: if True, auto-run Portfolio Agent
        risk_agent:                 RiskAgent instance (required if run_risk_analysis=True)
        portfolio_agent:            PortfolioAgent instance (required if run_portfolio_optimization=True)

    Returns:
        Complete analysis dict including:
        - holdings, charts, AI interpretation (from Doc Intelligence Agent)
        - risk_report (if run_risk_analysis=True)
        - optimization_result (if run_portfolio_optimization=True)
    """
    # Step 1 — Initialize and run Document Intelligence Agent
    agent  = DocumentIntelligenceAgent(model_name=model_name)
    result = agent.analyze(file_path)

    # Step 2 — If holdings were extracted and risk analysis requested
    if run_risk_analysis and result.get("ready_for_risk_agent") and risk_agent:
        tickers = DocumentIntelligenceAgent.extract_tickers(result)
        try:
            risk_report = risk_agent.run({"tickers": tickers, "source": "document_upload"})
            result["risk_report"] = risk_report
        except Exception as e:
            result["risk_report_error"] = str(e)

    # Step 3 — If holdings extracted and optimization requested
    if run_portfolio_optimization and result.get("ready_for_portfolio_agent") and portfolio_agent:
        tickers = DocumentIntelligenceAgent.extract_tickers(result)
        current_weights = DocumentIntelligenceAgent.extract_weights(result)
        try:
            opt_result = portfolio_agent.run({
                "tickers":         tickers,
                "current_weights": current_weights,
                "mode":            "rebalance",  # optimize from existing, don't start fresh
            })
            result["optimization_result"] = opt_result
        except Exception as e:
            result["optimization_error"] = str(e)

    return result


def get_serializable_result(result: dict) -> dict:
    """
    Converts the analysis result into a JSON-serializable format for the API response.
    Plotly Figure objects cannot be JSON-serialized directly — we convert them to JSON dicts.

    Args:
        result: raw result from analyze_document()

    Returns:
        Same structure but Plotly Figures replaced with their JSON representation
        (which Streamlit/frontend can reconstruct into interactive charts)
    """
    serializable = {k: v for k, v in result.items() if k != "charts"}

    # Convert Plotly figures to JSON
    charts_json = {}
    for chart_name, chart_obj in result.get("charts", {}).items():
        if hasattr(chart_obj, "to_json"):
            # Plotly Figure has to_json() method
            charts_json[chart_name] = chart_obj.to_json()
        elif isinstance(chart_obj, str):
            # It's an error message string
            charts_json[chart_name] = chart_obj

    serializable["charts"] = charts_json
    return serializable