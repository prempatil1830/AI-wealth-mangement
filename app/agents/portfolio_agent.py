"""
portfolio_agent.py
───────────────────
The Portfolio Agent handles portfolio optimisation, rebalancing, and allocation advice.

Responsibilities:
  - Run Markowitz Mean-Variance Optimisation (MVO) on a set of tickers
  - Generate rebalancing plans with specific BUY/SELL trades
  - Evaluate hypothetical portfolio allocations
  - Summarise current portfolio holdings with refreshed prices
  - Explain the efficient frontier and risk-return tradeoffs

LangGraph structure:
  Same ReAct loop as Financial and Risk agents.
  llm_node ↔ tool_node until the LLM issues a final text response.

Tools available (PORTFOLIO_TOOLS):
  - optimize_portfolio_weights       → Markowitz MVO
  - get_rebalancing_plan             → current vs target weights + trades
  - get_portfolio_summary            → refreshed holdings snapshot
  - calculate_hypothetical_portfolio → evaluate custom weight scenarios
"""

import logging
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage

from app.agents.base_agent import BaseAgent, AgentState
from app.tools import PORTFOLIO_TOOLS

logger = logging.getLogger(__name__)


class PortfolioAgent(BaseAgent):
    """
    Specialist agent for portfolio construction, optimisation, and rebalancing.
    Uses Markowitz Mean-Variance Optimisation via PORTFOLIO_TOOLS.
    """

    def __init__(self):
        # Temperature 0.1: mostly deterministic, slight flexibility for explanations
        super().__init__(name="portfolio_agent", temperature=0.1)

    def build_graph(self):
        """
        Build the Portfolio Agent's LangGraph StateGraph.

        ReAct loop:
          llm_node → should_use_tools?
            → "tools" → tool_node → llm_node  (loop: tool results fed back to LLM)
            → END                              (LLM gave final answer)

        The LLM (bound with PORTFOLIO_TOOLS) decides:
          1. Call optimize_portfolio_weights to compute MVO weights
          2. Call get_rebalancing_plan to compare current vs optimal
          3. Synthesise both into a human-readable recommendation
        """
        llm_with_tools = self.llm.bind_tools(PORTFOLIO_TOOLS)

        # ── Node: LLM reasoning ───────────────────────────────────────────────

        async def llm_node(state: AgentState) -> dict:
            """
            Invoke the LLM with full message history and available tools.
            The LLM will either:
              - Return tool_calls → route to tool_node
              - Return a text reply → route to END
            """
            response = await llm_with_tools.ainvoke(state["messages"])
            return {
                "messages": [response],
                "agent_used": self.name,
            }

        # ── Node: Tool execution ──────────────────────────────────────────────

        async def tool_node_with_sources(state: AgentState) -> dict:
            """
            Execute all tool calls requested by the LLM.

            ToolNode (LangGraph prebuilt):
              - Reads AIMessage.tool_calls from last message
              - Executes each tool with provided arguments
              - Returns ToolMessage(s) with results appended to messages

            We wrap it to track which tools were used as sources,
            so the frontend can show 'Analysis powered by: optimizer, market data'.
            """
            tool_executor = ToolNode(PORTFOLIO_TOOLS)
            result = await tool_executor.ainvoke(state)

            # Track tool names as sources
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

        # ── Conditional edge ──────────────────────────────────────────────────

        def should_use_tools(state: AgentState) -> str:
            """
            Route to tool execution if the LLM issued tool_calls,
            otherwise end the graph and return the final response.
            """
            last_message = state["messages"][-1]
            if isinstance(last_message, AIMessage) and last_message.tool_calls:
                return "tools"
            return END

        # ── Assemble graph ────────────────────────────────────────────────────

        graph = StateGraph(AgentState)
        graph.add_node("llm", llm_node)
        graph.add_node("tools", tool_node_with_sources)
        graph.set_entry_point("llm")
        graph.add_conditional_edges("llm", should_use_tools, {
            "tools": "tools",
            END: END,
        })
        graph.add_edge("tools", "llm")

        return graph.compile()

    @property
    def system_prompt(self) -> str:
        return """You are a portfolio management AI specialising in quantitative portfolio construction.

Your expertise covers:
- Markowitz Mean-Variance Optimisation (MVO) and the Efficient Frontier
- Portfolio rebalancing strategy and trade execution planning
- Risk-return tradeoff analysis across asset allocations
- Diversification benefits and correlation between assets
- Weight constraints and concentration risk

How to explain optimisation results:
- Optimal weights: "Based on 1 year of historical data, the max-Sharpe portfolio allocates X% to AAPL..."
- Efficient frontier: "We simulated 5,000 random portfolios to find the best risk-return combination."
- Rebalancing trades: List BUY/SELL trades clearly with estimated values and share counts.
- Always explain WHY a particular allocation is optimal (e.g. low correlation, high Sharpe).

Guidelines:
- Always fetch live data via tools before making allocation recommendations
- Present weights as percentages (e.g. "40% AAPL, 30% MSFT, 30% GOOGL")
- Round monetary values to 2 decimal places
- Distinguish between max-Sharpe (best risk-adjusted return) and min-volatility (safest) portfolios
- Mention the lookback period used for optimisation
- Do not guarantee future returns — emphasise that optimisation is based on historical data
- If fewer than 5 assets are provided, note that diversification may be limited

You have access to portfolio optimisation tools. Always use them for real calculations.
"""

    @property
    def tools(self) -> list:
        return PORTFOLIO_TOOLS


# Module-level singleton — reused across all requests
portfolio_agent = PortfolioAgent()