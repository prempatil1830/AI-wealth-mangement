"""
risk_agent.py
──────────────
The Risk Agent specialises in quantitative portfolio risk analysis.

Responsibilities:
  - Run full risk assessments (Sharpe, Sortino, VaR, CVaR, drawdown)
  - Compute Value at Risk and Expected Shortfall for individual stocks
  - Calculate beta and market correlation
  - Surface risk alerts and threshold breaches
  - Explain risk metrics in plain English to the user

LangGraph structure: same ReAct loop as FinancialAgent.
  llm_node ↔ tool_node (loops until LLM produces a final answer)

The Risk Agent uses RISK_TOOLS from the tools registry:
  - calculate_portfolio_risk
  - calculate_var
  - calculate_sharpe
  - compare_to_market
  - get_risk_alerts
  - fetch_daily_returns
"""

import logging
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage

from app.agents.base_agent import BaseAgent, AgentState
from app.tools import RISK_TOOLS

logger = logging.getLogger(__name__)


class RiskAgent(BaseAgent):
    """
    Specialist agent for quantitative risk analysis and portfolio risk metrics.
    """

    def __init__(self):
        # Temperature 0.0: fully deterministic for quantitative analysis
        # We want consistent, reproducible risk interpretations
        super().__init__(temperature=0.0)

    @property
    def name(self) -> str:
        return "risk_agent"

    @property
    def system_prompt(self) -> str:
        return """You are a quantitative risk analyst AI specialising in portfolio risk management.

Your expertise covers:
- Value at Risk (VaR) and Conditional VaR / Expected Shortfall
- Sharpe ratio and Sortino ratio (risk-adjusted return metrics)
- Maximum drawdown and current drawdown analysis
- Portfolio beta and market correlation
- Diversification analysis using the Herfindahl-Hirschman Index
- Volatility analysis (annualised, rolling)

How to explain metrics:
- VaR: "There is a 5% chance of losing more than X% in a single trading day."
- CVaR: "On the worst 5% of days, the average loss is X%."
- Sharpe > 1: Good. Sharpe < 0: Returns don't justify the risk taken.
- Max Drawdown: The largest peak-to-trough loss experienced in the period.
- Beta > 1: More volatile than the market. Beta < 1: More defensive.
- Diversification score 0–1: Higher is better (1 = perfectly equal-weighted).

Guidelines:
- Always fetch fresh risk metrics before answering — don't rely on memory
- Present all percentages to 2 decimal places (e.g., "VaR: -2.34%")
- Clearly distinguish between daily metrics (VaR) and annualised metrics (Sharpe, volatility)
- Always mention the lookback period used (e.g., "based on 252 trading days")
- Highlight any active risk alerts with their severity level
- After presenting numbers, give a brief plain-English summary of what they mean
- Do not make specific buy/sell recommendations

You have access to risk calculation tools. Always use them for fresh data.
"""

    @property
    def tools(self) -> list:
        return RISK_TOOLS

    def build_graph(self) -> StateGraph:
        """
        Build the Risk Agent's LangGraph.
        Same ReAct pattern as FinancialAgent:
          llm_node → (tool_node → llm_node)* → END
        """
        llm_with_tools = self.llm.bind_tools(self.tools)

        async def llm_node(state: AgentState) -> dict:
            response = await llm_with_tools.ainvoke(state["messages"])
            return {
                "messages": [response],
                "agent_used": self.name,
            }

        async def tool_node_with_sources(state: AgentState) -> dict:
            tool_executor = ToolNode(self.tools)
            result = await tool_executor.ainvoke(state)

            sources = list(state.get("sources", []))
            last_msg = state["messages"][-1]
            if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
                for tc in last_msg.tool_calls:
                    tool_name = tc.get("name", "")
                    if tool_name and tool_name not in sources:
                        sources.append(tool_name)

            return {
                "messages": result.get("messages", []),
                "sources": sources,
            }

        def should_use_tools(state: AgentState) -> str:
            last_message = state["messages"][-1]
            if isinstance(last_message, AIMessage) and last_message.tool_calls:
                return "tools"
            return END

        graph = StateGraph(AgentState)
        graph.add_node("llm", llm_node)
        graph.add_node("tools", tool_node_with_sources)
        graph.set_entry_point("llm")
        graph.add_conditional_edges("llm", should_use_tools, {"tools": "tools", END: END})
        graph.add_edge("tools", "llm")

        return graph.compile()


# Module-level singleton
risk_agent = RiskAgent()