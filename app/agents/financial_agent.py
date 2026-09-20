"""
financial_agent.py
───────────────────
The Financial Agent handles all market data, stock analysis, and news queries.

Responsibilities:
  - Fetch live and historical stock prices
  - Provide fundamental stock information (PE, market cap, sector)
  - Retrieve and summarise financial news
  - Analyse news sentiment for tickers
  - Answer questions like "What is AAPL trading at?" or "Tell me about Tesla"

LangGraph structure:
  ┌─────────────┐     ┌──────────────┐     ┌───────────────┐
  │  llm_node   │────▶│  tool_node   │────▶│  llm_node     │
  │ (reasoning) │     │ (execution)  │     │ (final reply) │
  └─────────────┘     └──────────────┘     └───────────────┘
        │                                         │
        └──── if no tool call needed ─────────────┘

The conditional_edge function inspects the last message:
  - If it contains tool_calls → route to tool_node
  - If it's a plain text reply → route to END
"""

import logging
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage

from app.agents.base_agent import BaseAgent, AgentState
from app.tools import FINANCIAL_TOOLS

logger = logging.getLogger(__name__)


class FinancialAgent(BaseAgent):
    """
    Specialist agent for live market data, stock fundamentals, and financial news.
    Equipped with FINANCIAL_TOOLS from the tools registry.
    """

    def __init__(self):
        # Temperature 0.1: near-deterministic for factual financial data
        super().__init__(temperature=0.1)

    @property
    def name(self) -> str:
        return "financial_agent"

    @property
    def system_prompt(self) -> str:
        return """You are a professional financial analyst AI assistant specialising in:
- Real-time stock market data and price analysis
- Company fundamentals (PE ratio, market cap, sector, revenue)
- Financial news analysis and market sentiment
- Explaining market movements and economic events

Guidelines:
- Always cite the data source (e.g. "According to current market data...")
- Present numbers clearly: use $ for prices, % for returns, and round to 2 decimal places
- If a stock price is unavailable, explain why (market closed, invalid ticker, etc.)
- Do not make investment recommendations — provide data and let the user decide
- For news sentiment, clearly distinguish between objective data and analysis
- If asked about a ticker you cannot find data for, suggest checking the symbol

You have access to tools for live prices, historical data, fundamentals, and news.
Always use the appropriate tool before answering data-dependent questions.
"""

    @property
    def tools(self) -> list:
        return FINANCIAL_TOOLS

    def build_graph(self) -> StateGraph:
        """
        Build the Financial Agent's LangGraph StateGraph.

        Nodes:
          llm_node:   Calls the LLM with current messages + bound tools.
                      The LLM decides whether to call a tool or answer directly.
          tool_node:  Executes whichever tool(s) the LLM requested.
                      Results are appended as ToolMessage(s) to state.messages.

        Edges:
          START → llm_node (always start here)
          llm_node → tool_node (if LLM issued tool_calls in its response)
          llm_node → END (if LLM gave a direct text response — no tools needed)
          tool_node → llm_node (loop back so LLM can process tool results)

        This creates the standard ReAct loop:
          Reason → Act (tool) → Observe (result) → Reason → ... → Answer
        """
        # Bind tools to the LLM so it knows their names, descriptions, and schemas
        llm_with_tools = self.llm.bind_tools(self.tools)

        # ── Node functions ─────────────────────────────────────────────────────

        async def llm_node(state: AgentState) -> dict:
            """
            Core reasoning node. Calls the LLM with the full message history.
            The LLM returns either:
              a) A text reply → we're done, route to END
              b) A tool_call → route to tool_node to execute it
            """
            response = await llm_with_tools.ainvoke(state["messages"])
            # Return dict — LangGraph merges this into state via add_messages
            return {
                "messages": [response],
                "agent_used": self.name,
            }

        async def tool_node_with_sources(state: AgentState) -> dict:
            """
            Execute tool calls and track which tools were used as sources.

            ToolNode is a LangGraph prebuilt that:
              1. Reads tool_calls from the last AIMessage
              2. Executes each tool asynchronously
              3. Returns ToolMessage(s) with the results

            We wrap it to also update state["sources"] with the tool names,
            so the frontend can show "Data from: market_data_tool, news_tool".
            """
            tool_executor = ToolNode(self.tools)
            result = await tool_executor.ainvoke(state)

            # Extract which tools were called from the last AI message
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

        # ── Routing logic ──────────────────────────────────────────────────────

        def should_use_tools(state: AgentState) -> str:
            """
            Conditional edge: inspect the last message to decide next node.

            AIMessage.tool_calls is a list populated by the LLM when it
            decides to call one or more tools. If it's non-empty, we go
            to tool execution. If empty, the LLM gave a final answer.
            """
            last_message = state["messages"][-1]
            if isinstance(last_message, AIMessage) and last_message.tool_calls:
                return "tools"
            return END

        # ── Build graph ────────────────────────────────────────────────────────

        graph = StateGraph(AgentState)

        graph.add_node("llm", llm_node)
        graph.add_node("tools", tool_node_with_sources)

        graph.set_entry_point("llm")

        # Conditional: after LLM, either call tools or end
        graph.add_conditional_edges("llm", should_use_tools, {
            "tools": "tools",
            END: END,
        })

        # After tools execute, always loop back to LLM to process results
        graph.add_edge("tools", "llm")

        return graph.compile()


# Module-level singleton — shared across requests to avoid re-instantiation
financial_agent = FinancialAgent()