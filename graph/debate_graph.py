from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from dotenv import load_dotenv
import os

load_dotenv()

from agents.debate_agents import defender_agent, devils_advocate_agent, judge_agent
from agents.fact_checker import fact_check_argument
from agents.synthesizer import synthesizer_agent
from rag.retriever import get_audited_context
from metrics.tracker import MetricsTracker


# ── State schema ───────────────────────────────────────────────
class DebateState(TypedDict):
    topic: str
    history: str
    messages: List[str]
    round: int
    max_rounds: int
    verdict: str
    synthesis: str
    context: str
    audit_log: list
    retrieval_metrics: dict
    fact_check_reports: list
    fact_check_summaries: list
    metrics_summary: dict
    tracker: object


# ── Node 1: RAG + Audit ────────────────────────────────────────
def rag_node(state: DebateState) -> DebateState:
    result = get_audited_context(state["topic"])

    state["context"] = result["context"]
    state["audit_log"] = result["audit_log"]
    state["retrieval_metrics"] = result["metrics"]

    # Log to tracker
    state["tracker"].log_retrieval(result["metrics"])

    state["messages"].append({
        "agent": "RAG AUDITOR",
        "content": (
            f"Retrieved {result['metrics']['total_chunks']} chunks. "
            f"Kept {result['metrics']['chunks_kept']} after filtering. "
            f"Avg relevance: {result['metrics']['avg_relevance_score']}"
        ),
        "type": "system"
    })

    return state


# ── Node 2: Defender ───────────────────────────────────────────
def defender_node(state: DebateState) -> DebateState:
    argument = defender_agent(
        state["topic"],
        state["context"],
        state["history"]
    )

    # Fact check the argument
    fc_report = fact_check_argument(
        argument=argument,
        topic=state["topic"],
        context=state["context"],
        tracker=state["tracker"]
    )

    state["fact_check_reports"].append({
        "agent": "Defender",
        "round": state["round"] + 1,
        "report": fc_report
    })
    state["fact_check_summaries"].append(
        f"Defender round {state['round']+1}: {fc_report['summary']}"
    )

    state["messages"].append({
        "agent": "DEFENDER",
        "content": argument,
        "fact_check": fc_report,
        "type": "defender"
    })
    state["history"] += f"\n{argument}"
    return state


# ── Node 3: Devil's Advocate ───────────────────────────────────
def devils_advocate_node(state: DebateState) -> DebateState:
    argument = devils_advocate_agent(
        state["topic"],
        state["context"],
        state["history"]
    )

    # Fact check the argument
    fc_report = fact_check_argument(
        argument=argument,
        topic=state["topic"],
        context=state["context"],
        tracker=state["tracker"]
    )

    state["fact_check_reports"].append({
        "agent": "Devil's Advocate",
        "round": state["round"],
        "report": fc_report
    })
    state["fact_check_summaries"].append(
        f"Devil's Advocate round {state['round']}: {fc_report['summary']}"
    )

    state["messages"].append({
        "agent": "DEVIL'S ADVOCATE",
        "content": argument,
        "fact_check": fc_report,
        "type": "devils_advocate"
    })
    state["history"] += f"\n{argument}"
    state["round"] += 1
    return state


# ── Node 4: Judge ──────────────────────────────────────────────
def judge_node(state: DebateState) -> DebateState:
    verdict = judge_agent(state["topic"], state["history"])
    state["verdict"] = verdict

    # Parse scores from verdict and log them
    lines = verdict.split("\n")
    for line in lines:
        if "Defender score:" in line:
            try:
                score = int(line.split(":")[1].strip().split("/")[0])
                state["tracker"].log_agent_score("Defender", score)
            except Exception:
                pass
        if "Devil's Advocate score:" in line:
            try:
                score = int(line.split(":")[1].strip().split("/")[0])
                state["tracker"].log_agent_score("Devil's Advocate", score)
            except Exception:
                pass

    state["messages"].append({
        "agent": "JUDGE",
        "content": verdict,
        "type": "judge"
    })
    return state


# ── Node 5: Synthesizer ────────────────────────────────────────
def synthesizer_node(state: DebateState) -> DebateState:
    synthesis = synthesizer_agent(
        topic=state["topic"],
        full_debate=state["history"],
        verdict=state["verdict"],
        fact_check_summaries=state["fact_check_summaries"],
        retrieval_metrics=state["retrieval_metrics"]
    )
    state["synthesis"] = synthesis

    # Final metrics snapshot
    state["metrics_summary"] = state["tracker"].get_summary()

    state["messages"].append({
        "agent": "SYNTHESIZER",
        "content": synthesis,
        "type": "synthesis"
    })
    return state


# ── Routing logic ──────────────────────────────────────────────
def should_continue(state: DebateState) -> str:
    if state["round"] >= state["max_rounds"]:
        return "judge"
    return "devils_advocate"


# ── Build graph ────────────────────────────────────────────────
def build_debate_graph():
    graph = StateGraph(DebateState)

    graph.add_node("rag", rag_node)
    graph.add_node("defender", defender_node)
    graph.add_node("devils_advocate", devils_advocate_node)
    graph.add_node("judge", judge_node)
    graph.add_node("synthesizer", synthesizer_node)

    # Flow
    graph.set_entry_point("rag")
    graph.add_edge("rag", "defender")

    graph.add_conditional_edges(
        "defender",
        should_continue,
        {
            "devils_advocate": "devils_advocate",
            "judge": "judge"
        }
    )

    graph.add_edge("devils_advocate", "defender")
    graph.add_edge("judge", "synthesizer")
    graph.add_edge("synthesizer", END)

    return graph.compile()


# ── Main runner ────────────────────────────────────────────────
def run_debate(topic: str, rounds: int = 2) -> DebateState:
    graph = build_debate_graph()

    initial_state = DebateState(
        topic=topic,
        history="",
        messages=[],
        round=0,
        max_rounds=rounds,
        verdict="",
        synthesis="",
        context="",
        audit_log=[],
        retrieval_metrics={},
        fact_check_reports=[],
        fact_check_summaries=[],
        metrics_summary={},
        tracker=MetricsTracker()
    )

    return graph.invoke(initial_state)