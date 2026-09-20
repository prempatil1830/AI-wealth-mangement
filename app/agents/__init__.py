"""
app/agents/__init__.py
───────────────────────
Exports all agent classes, singletons, and the public run_planner entry point.

Usage in routes:
  from app.agents.planner_agent import run_planner

Usage for direct agent access (testing):
  from app.agents import financial_agent, risk_agent, portfolio_agent

Usage for document analysis:
  from app.agents import DocumentIntelligenceAgent
"""

from app.agents.base_agent import BaseAgent, AgentState
from app.agents.financial_agent import financial_agent, FinancialAgent
from app.agents.risk_agent import risk_agent, RiskAgent
from app.agents.portfolio_agent import portfolio_agent, PortfolioAgent
from app.agents.planner_agent import planner_agent, PlannerAgent, run_planner
from app.agents.document_intelligence_agent import DocumentIntelligenceAgent

__all__ = [
    # ── Base ──────────────────────────────────────
    "BaseAgent",
    "AgentState",
    # ── Specialist agent classes ──────────────────
    "FinancialAgent",
    "RiskAgent",
    "PortfolioAgent",
    "PlannerAgent",
    "DocumentIntelligenceAgent",
    # ── Pre-built singletons ──────────────────────
    "financial_agent",
    "risk_agent",
    "portfolio_agent",
    "planner_agent",
    # ── Public entry point ────────────────────────
    "run_planner",
]
