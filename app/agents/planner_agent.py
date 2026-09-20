"""
planner_agent.py
─────────────────
The Planner Agent is the top-level orchestrator for the entire system.

Responsibilities:
  - Classify user intent from natural language
  - Route to the correct specialist agent(s) (Financial, Risk, Portfolio)
  - Run MULTIPLE agents IN PARALLEL when the query has no dependencies
  - Merge results and return a unified response to the API
  - Handle fallback for general conversation / unknown intents
  - Pass portfolio_id and user context down to sub-agents

LangGraph structure (SUPERVISOR pattern with parallel fan-out):
  This agent uses a ROUTING graph that supports both single and parallel
  agent execution:

    ┌──────────────────────────────────────────────────────────────────┐
    │                     Planner StateGraph                           │
    │                                                                  │
    │   START → [classify_intent] → route_decision                     │
    │                                    │                             │
    │          ┌─────────────────────────┼──────────────────────────┐  │
    │          ▼                         ▼                          ▼  │
    │   [single agent]          [parallel_runner]             [general] │
    │          │                    │    │    │                     │  │
    │          │              ┌─────┘    │    └─────┐               │  │
    │          │              ▼          ▼          ▼               │  │
    │          │         [financial] [risk] [portfolio]             │  │
    │          │              │          │          │               │  │
    │          │              └──────────┼──────────┘               │  │
    │          │                         ▼                         │  │
    │          │                   [merge_results]                 │  │
    │          │                         │                         │  │
    │          └─────────────────────────┼─────────────────────────┘  │
    │                                    ▼                             │
    │                                  [END]                           │
    └──────────────────────────────────────────────────────────────────┘

Intent classification uses a lightweight LLM call (not tool-calling),
returning a structured JSON with ONE OR MORE intent labels.
When multiple intents are detected, agents run in parallel via
asyncio.gather() for maximum throughput.

Why not just give the Planner ALL tools and let the LLM decide?
  - Specialist agents have focused system prompts → better answers
  - Smaller tool lists per agent → LLM makes fewer mistakes
  - Separation of concerns → easier to debug and extend
  - Each specialist can have its own temperature, memory, and retry logic
"""

import json
import asyncio
import logging
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from app.agents.base_agent import BaseAgent, AgentState, build_llm
from app.agents.financial_agent import financial_agent
from app.agents.risk_agent import risk_agent
from app.agents.portfolio_agent import portfolio_agent

logger = logging.getLogger(__name__)


# ─── Intent labels ────────────────────────────────────────────────────────────

INTENT_FINANCIAL  = "financial"    # prices, news, fundamentals
INTENT_RISK       = "risk"         # VaR, Sharpe, drawdown, alerts
INTENT_PORTFOLIO  = "portfolio"    # optimisation, rebalancing, holdings
INTENT_DOCUMENT   = "document"     # uploaded files, PDFs, text, document QA
INTENT_GENERAL    = "general"      # greetings, general questions

# ─── Intent classifier prompt ─────────────────────────────────────────────────

CLASSIFIER_PROMPT = """You are an intent classifier for a wealth management AI system.

Classify the user's message into ONE OR MORE of these intents.
If the query asks for information from MULTIPLE domains, return ALL relevant intents.
Only return multiple intents when they are genuinely independent and can be answered separately.

Available intents:
  - "financial"  → questions about stock prices, market news, company fundamentals, 
                   historical data, earnings, sectors, dividends, PE ratios
  - "risk"       → questions about portfolio risk, VaR, Sharpe ratio, volatility, 
                   drawdown, beta, alerts, risk assessment, risk level
  - "portfolio"  → questions about portfolio optimisation, rebalancing, allocation, 
                   weights, efficient frontier, holdings summary, rebalancing plan
  - "document"   → questions about uploaded documents, PDFs, text files, reading, 
                   summarising, or retrieving information from files the user uploaded
  - "general"    → greetings, general finance questions, unclear intent, 
                   questions not fitting the above categories

Respond with ONLY a JSON object in this exact format (no markdown, no explanation):
{"intents": ["<label1>", "<label2>", ...], "confidence": <0.0-1.0>, "reasoning": "<one sentence>"}

Examples:
  "What is the current price of AAPL?"
    → {"intents": ["financial"], "confidence": 0.99, "reasoning": "Asking for live stock price data."}
  "What is my portfolio's Sharpe ratio?"
    → {"intents": ["risk"], "confidence": 0.97, "reasoning": "Sharpe ratio is a risk metric."}
  "Show me AAPL price and assess my portfolio risk"
    → {"intents": ["financial", "risk"], "confidence": 0.95, "reasoning": "Asking for stock price (financial) and risk assessment (risk) — independent queries."}
  "Get market news, check portfolio risk, and suggest rebalancing"
    → {"intents": ["financial", "risk", "portfolio"], "confidence": 0.93, "reasoning": "Three independent requests spanning financial, risk, and portfolio domains."}
  "Hello, what can you do?"
    → {"intents": ["general"], "confidence": 0.98, "reasoning": "Greeting with no specific financial intent."}
  "Tell me about the PDF I just uploaded about Apple."
    → {"intents": ["document"], "confidence": 0.99, "reasoning": "Asking about an uploaded PDF document."}
"""

GENERAL_SYSTEM_PROMPT = """You are a knowledgeable AI wealth management assistant.

You help users with:
- Portfolio management and optimisation
- Risk analysis and monitoring
- Market data and financial news
- Investment strategy and planning

For general questions, answer helpfully and concisely.
For specific financial tasks, let the user know you can run detailed analysis if they provide their portfolio.
Always be professional, clear, and avoid making specific investment recommendations without full context.
"""


class PlannerAgent(BaseAgent):
    """
    Top-level orchestrator agent.
    Classifies intent, routes to specialist agents, and returns unified responses.
    """

    def __init__(self):
        # Temperature 0.0 for intent classification (deterministic routing)
        super().__init__(name="planner_agent", temperature=0.0)
        # Separate LLM for general conversation (slight warmth)
        self._general_llm = build_llm(temperature=0.3)

    @property
    def system_prompt(self) -> str:
        return CLASSIFIER_PROMPT

    @property
    def tools(self) -> list:
        # Planner doesn't call tools directly — it delegates to specialist agents
        return []

    def build_graph(self):
        """
        Build the Planner's routing StateGraph.

        Nodes:
          classify:   LLM call to detect intent from user message
          financial:  Delegate to financial_agent.invoke()
          risk:       Delegate to risk_agent.invoke()
          portfolio:  Delegate to portfolio_agent.invoke()
          general:    Direct LLM response for non-specialist queries

        Edges:
          START → classify
          classify → [financial | risk | portfolio | general]  (conditional)
          [all specialist nodes] → END
        """

        # ── Node: Intent classification ───────────────────────────────────────

        async def classify_node(state: AgentState) -> dict:
            """
            Classify the user's latest message into one or more intents.

            Uses a dedicated classifier LLM call (temperature=0.0) for
            deterministic routing.  The classifier now returns a LIST
            of intents so we can fan out to multiple agents in parallel
            when the query spans independent domains.

            Steps:
            1. Extract the last HumanMessage from state
            2. Ask the classifier LLM to return JSON with intents list
            3. Parse the JSON and store intents in state via a metadata message
            4. Return updated state with intents embedded

            If JSON parsing fails, default to ["general"] (safe fallback).
            """
            # Find the last user message
            user_msg = ""
            for msg in reversed(state["messages"]):
                if isinstance(msg, HumanMessage):
                    user_msg = msg.content
                    break

            if not user_msg:
                return {"messages": [], "agent_used": "planner_agent"}

            # Classify intent
            classifier_messages = [
                SystemMessage(content=CLASSIFIER_PROMPT),
                HumanMessage(content=user_msg),
            ]

            try:
                response = await self.llm.ainvoke(classifier_messages)
                raw = response.content.strip()

                # Strip markdown code fences if present
                if raw.startswith("```"):
                    raw = raw.split("```")[1]
                    if raw.startswith("json"):
                        raw = raw[4:]

                parsed = json.loads(raw)

                # Support both new multi-intent and legacy single-intent format
                intents = parsed.get("intents", None)
                if intents is None:
                    # Fallback for legacy single-intent response
                    single = parsed.get("intent", INTENT_GENERAL)
                    intents = [single]

                # Validate intents
                valid_intents = {INTENT_FINANCIAL, INTENT_RISK, INTENT_PORTFOLIO, INTENT_DOCUMENT, INTENT_GENERAL}
                intents = [i for i in intents if i in valid_intents] or [INTENT_GENERAL]

                confidence = parsed.get("confidence", 0.0)
                reasoning = parsed.get("reasoning", "")

                logger.info(
                    f"Intent(s) classified: {intents} "
                    f"(confidence={confidence:.2f}, reason='{reasoning}')"
                )

            except (json.JSONDecodeError, Exception) as e:
                logger.warning(f"Intent classification failed: {e}. Defaulting to ['general'].")
                intents = [INTENT_GENERAL]

            # Store intents as a special AIMessage so routing nodes can read it
            intent_marker = AIMessage(
                content=json.dumps({"__intents__": intents}),
                name="intent_classifier",
            )
            return {"messages": [intent_marker], "agent_used": "planner_agent"}

        # ── Node: Parallel runner (fan-out to multiple agents) ────────────────

        async def parallel_runner_node(state: AgentState) -> dict:
            """
            Run multiple specialist agents IN PARALLEL using asyncio.gather().

            Reads the intents list from the classify_node marker, launches
            all needed agents concurrently, and collects their results.
            This is only reached when 2+ non-general intents are detected.
            """
            intents = _extract_intents(state)
            user_msg = _extract_last_human_message(state)
            history = _extract_chat_history(state)

            # Map intent → agent instance 
            # (Note for document intent we wrap the rag query call below)
            agent_map = {
                INTENT_FINANCIAL: ("financial_agent", financial_agent),
                INTENT_RISK:      ("risk_agent",      risk_agent),
                INTENT_PORTFOLIO: ("portfolio_agent", portfolio_agent),
            }

            # Build coroutines for parallel execution
            async def _run_agent(agent_name, agent_instance):
                """Invoke a single specialist agent with error handling."""
                try:
                    logger.info(f"⚡ Parallel launch: {agent_name}")
                    result = await agent_instance.invoke(
                        message=user_msg,
                        history=history,
                        portfolio_id=state.get("portfolio_id"),
                        user_id=state.get("user_id"),
                        session_id=state.get("session_id"),
                    )
                    return {
                        "agent": agent_name,
                        "output": result["output"],
                        "sources": result.get("sources", []),
                        "error": None,
                    }
                except Exception as e:
                    logger.error(f"Parallel agent {agent_name} failed: {e}")
                    return {
                        "agent": agent_name,
                        "output": f"[{agent_name}] encountered an error.",
                        "sources": [],
                        "error": str(e),
                    }

            tasks = []
            from app.rag.rag_pipeline import query as rag_query
            
            for intent in intents:
                if intent == INTENT_DOCUMENT:
                    # RAG query isn't a BaseAgent so we wrap its call
                    async def _run_rag():
                        try:
                            logger.info(f"⚡ Parallel launch: document_agent (RAG)")
                            result = await rag_query(user_msg)
                            return {
                                "agent": "document_agent",
                                "output": result["answer"],
                                "sources": result.get("sources", []),
                                "error": None,
                            }
                        except Exception as e:
                            return {
                                "agent": "document_agent",
                                "output": f"Error accessing documents: {e}",
                                "sources": [],
                                "error": str(e),
                            }
                    tasks.append(_run_rag())
                elif intent in agent_map:
                    name, instance = agent_map[intent]
                    tasks.append(_run_agent(name, instance))

            # ⚡ Run ALL agents in parallel
            results = await asyncio.gather(*tasks)

            logger.info(
                f"✅ Parallel execution complete: "
                f"{[r['agent'] for r in results]}"
            )

            # Combine outputs into a unified response
            agents_used = [r["agent"] for r in results]
            all_sources = []
            combined_parts = []

            for r in results:
                agent_label = r["agent"].replace("_agent", "").title()
                combined_parts.append(
                    f"**{agent_label} Analysis:**\n{r['output']}"
                )
                all_sources.extend(r["sources"])

            combined_output = "\n\n---\n\n".join(combined_parts)

            return {
                "messages": [AIMessage(content=combined_output)],
                "agent_used": ", ".join(agents_used),
                "sources": all_sources,
            }

        # ── Node: Route to Financial Agent (single intent) ────────────────────

        async def financial_node(state: AgentState) -> dict:
            """
            Delegate to the Financial Agent.
            Extracts the last human message and passes full context.
            """
            user_msg = _extract_last_human_message(state)
            history = _extract_chat_history(state)

            result = await financial_agent.invoke(
                message=user_msg,
                history=history,
                portfolio_id=state.get("portfolio_id"),
                user_id=state.get("user_id"),
                session_id=state.get("session_id"),
            )

            return {
                "messages": [AIMessage(content=result["output"])],
                "agent_used": "financial_agent",
                "sources": result.get("sources", []),
            }

        # ── Node: Route to Risk Agent ─────────────────────────────────────────

        async def risk_node(state: AgentState) -> dict:
            """Delegate to the Risk Agent."""
            user_msg = _extract_last_human_message(state)
            history = _extract_chat_history(state)

            result = await risk_agent.invoke(
                message=user_msg,
                history=history,
                portfolio_id=state.get("portfolio_id"),
                user_id=state.get("user_id"),
                session_id=state.get("session_id"),
            )

            return {
                "messages": [AIMessage(content=result["output"])],
                "agent_used": "risk_agent",
                "sources": result.get("sources", []),
            }

        # ── Node: Route to Portfolio Agent ────────────────────────────────────

        async def portfolio_node(state: AgentState) -> dict:
            """Delegate to the Portfolio Optimisation Agent."""
            user_msg = _extract_last_human_message(state)
            history = _extract_chat_history(state)

            result = await portfolio_agent.invoke(
                message=user_msg,
                history=history,
                portfolio_id=state.get("portfolio_id"),
                user_id=state.get("user_id"),
                session_id=state.get("session_id"),
            )

            return {
                "messages": [AIMessage(content=result["output"])],
                "agent_used": "portfolio_agent",
                "sources": result.get("sources", []),
            }

        # ── Node: Route to Document Agent (RAG) ───────────────────────────────

        async def document_node(state: AgentState) -> dict:
            """Delegate query to the retrieval augmented generation pipeline."""
            user_msg = _extract_last_human_message(state)
            from app.rag.rag_pipeline import query as rag_query
            
            result = await rag_query(user_msg)
            
            return {
                "messages": [AIMessage(content=result["answer"])],
                "agent_used": "document_agent",
                "sources": result.get("sources", []),
            }

        # ── Node: General conversation (no specialist needed) ─────────────────

        async def general_node(state: AgentState) -> dict:
            """
            Handle general questions directly with a helpful LLM response.
            No tool-calling needed — just a direct conversational reply.
            """
            # Build a clean message list (skip the intent_classifier AIMessage)
            clean_messages = [
                SystemMessage(content=GENERAL_SYSTEM_PROMPT),
            ] + [
                m for m in state["messages"]
                if not (isinstance(m, AIMessage) and getattr(m, "name", "") == "intent_classifier")
            ]

            response = await self._general_llm.ainvoke(clean_messages)
            return {
                "messages": [AIMessage(content=response.content)],
                "agent_used": "planner_agent",
                "sources": [],
            }

        # ── Conditional edge: read intents from state ─────────────────────────

        def route_by_intent(state: AgentState) -> str:
            """
            Read the intents list from the classify_node marker and decide
            which node to execute next.

            Routing logic:
              - Single intent  → route directly to that specialist node
              - Multiple specialist intents (no deps) → "parallel" node
              - Fallback → "general"
            """
            intents = _extract_intents(state)

            # Filter out "general" for specialist routing
            specialist_intents = [i for i in intents if i != INTENT_GENERAL]

            if len(specialist_intents) >= 2:
                # Multiple independent agents → parallel execution
                logger.info(f"⚡ Routing to PARALLEL execution for intents: {specialist_intents}")
                return "parallel"
            elif len(specialist_intents) == 1:
                # Single specialist agent
                route_map = {
                    INTENT_FINANCIAL: "financial",
                    INTENT_RISK:      "risk",
                    INTENT_PORTFOLIO: "portfolio",
                    INTENT_DOCUMENT:  "document",
                }
                return route_map.get(specialist_intents[0], "general")
            else:
                return "general"

        # ── Assemble graph ────────────────────────────────────────────────────

        graph = StateGraph(AgentState)

        graph.add_node("classify",  classify_node)
        graph.add_node("financial", financial_node)
        graph.add_node("risk",      risk_node)
        graph.add_node("portfolio", portfolio_node)
        graph.add_node("document",  document_node)
        graph.add_node("general",   general_node)
        graph.add_node("parallel",  parallel_runner_node)

        graph.set_entry_point("classify")

        graph.add_conditional_edges("classify", route_by_intent, {
            "financial": "financial",
            "risk":      "risk",
            "portfolio": "portfolio",
            "document":  "document",
            "general":   "general",
            "parallel":  "parallel",
        })

        # All nodes terminate at END
        graph.add_edge("financial", END)
        graph.add_edge("risk",      END)
        graph.add_edge("portfolio", END)
        graph.add_edge("document",  END)
        graph.add_edge("general",   END)
        graph.add_edge("parallel",  END)

        return graph.compile()


# ─── Helper functions ─────────────────────────────────────────────────────────

def _extract_intents(state: AgentState) -> list[str]:
    """
    Read the intents list from the classify_node's AIMessage marker.
    Returns a list of intent strings, defaulting to ["general"].
    """
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage) and getattr(msg, "name", "") == "intent_classifier":
            try:
                data = json.loads(msg.content)
                # Support new multi-intent format
                intents = data.get("__intents__", None)
                if intents:
                    return intents
                # Legacy single-intent format
                single = data.get("__intent__", INTENT_GENERAL)
                return [single]
            except Exception:
                return [INTENT_GENERAL]
    return [INTENT_GENERAL]


def _extract_last_human_message(state: AgentState) -> str:
    """Pull the most recent HumanMessage content from state."""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            return msg.content
    return ""


def _extract_chat_history(state: AgentState) -> list[dict]:
    """
    Convert state messages to the plain dict format expected by specialist
    agents' invoke() methods.

    Skips SystemMessages and the intent_classifier AIMessage —
    those are internal planner mechanics, not real conversation history.
    """
    history = []
    for msg in state["messages"]:
        if isinstance(msg, SystemMessage):
            continue
        if isinstance(msg, AIMessage) and getattr(msg, "name", "") == "intent_classifier":
            continue
        if isinstance(msg, HumanMessage):
            history.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage) and msg.content:
            history.append({"role": "assistant", "content": msg.content})
    return history


# ─── Public entry point ───────────────────────────────────────────────────────

# Module-level singleton
planner_agent = PlannerAgent()


async def run_planner(
    message: str,
    history: list[dict] | None = None,
    portfolio_id: str | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
) -> dict:
    """
    Public function called by chat_routes.py.
    Wraps planner_agent.invoke() for clean import in the route handler.

    This is the SINGLE entry point for the entire agent system.
    Routes receives:
      message:      user's raw text
      history:      MongoDB chat history (list of {role, content} dicts)
      portfolio_id: optional MongoDB portfolio ID for context
      user_id:      MongoDB user ID
      session_id:   chat session ID

    Returns:
      {output: str, agent_used: str, sources: list[str], error: str | None}
    """
    return await planner_agent.invoke(
        message=message,
        history=history or [],
        portfolio_id=portfolio_id,
        user_id=user_id,
        session_id=session_id,
    )