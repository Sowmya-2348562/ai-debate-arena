"""
Full Evaluation Suite — AI Debate Arena
Runs 4 studies:
  1. Baseline vs Improved (auditor impact)
  2. Ablation Study (each agent's contribution)
  3. Context Quality Score (RAG quality)
  4. Speed Benchmark (response time analysis)
"""

import time
import json
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

from graph.debate_graph import run_debate
from rag.retriever import get_audited_context, build_retriever
from rag.auditor import audit_and_rerank
from agents.fact_checker import fact_check_argument
from metrics.tracker import MetricsTracker

TOPICS = [
    "AI will replace humans",
    "Social media is harmful",
    "Remote work is better",
    "Cryptocurrency is the future",
    "Climate change is exaggerated"
]

SEPARATOR = "=" * 60


# ── STUDY 1: Baseline vs Improved ─────────────────────────────
def study1_baseline_vs_improved():
    print(f"\n{SEPARATOR}")
    print("STUDY 1: Baseline vs Improved RAG")
    print(SEPARATOR)

    results = []

    for topic in TOPICS:
        print(f"\nTesting: {topic}")

        # BASELINE — raw retrieval, no auditor, no fact check
        retriever = build_retriever(topic)
        raw_docs = retriever.invoke(topic)
        baseline_chunks = len(raw_docs)
        baseline_context = "\n\n".join(d.page_content for d in raw_docs[:3])

        # Measure baseline hallucination (no filtering)
        baseline_fc = fact_check_argument(
            argument=baseline_context[:300],
            topic=topic,
            context=baseline_context
        )
        baseline_halluc = baseline_fc["hallucination_count"]
        baseline_credibility = baseline_fc["overall_credibility"]

        # IMPROVED — with auditor + fact checker
        start = time.time()
        result = run_debate(topic, rounds=1)
        duration = round(time.time() - start, 2)

        metrics = result["metrics_summary"]
        improved_halluc = metrics["hallucination_flags"]
        improved_credibility = 1 - (metrics["hallucination_rate"] / 100)
        kept = metrics["retrieval"]["chunks_kept"]

        improvement = round(
            (baseline_halluc - improved_halluc) / max(baseline_halluc, 1) * 100, 1
        )
        credibility_gain = round(
            (improved_credibility - baseline_credibility) * 100, 1
        )

        results.append({
            "topic": topic,
            "baseline_chunks": baseline_chunks,
            "improved_chunks_kept": kept,
            "baseline_hallucinations": baseline_halluc,
            "improved_hallucinations": improved_halluc,
            "hallucination_reduction": f"{improvement}%",
            "baseline_credibility": round(baseline_credibility * 100, 1),
            "improved_credibility": round(improved_credibility * 100, 1),
            "credibility_gain": f"+{credibility_gain}%",
            "time": duration
        })

        print(f"  Baseline hallucinations : {baseline_halluc}")
        print(f"  Improved hallucinations : {improved_halluc}")
        print(f"  Credibility gain        : +{credibility_gain}%")

    # Summary
    avg_credibility_gain = sum(
        float(r["credibility_gain"].replace("+", "").replace("%", ""))
        for r in results
    ) / len(results)

    avg_halluc_reduction = sum(
        float(r["hallucination_reduction"].replace("%", ""))
        for r in results
    ) / len(results)

    print(f"\n── STUDY 1 SUMMARY ──")
    print(f"Avg credibility gain     : +{round(avg_credibility_gain, 1)}%")
    print(f"Avg hallucination reduction: {round(avg_halluc_reduction, 1)}%")

    return {
        "study": "Baseline vs Improved",
        "results": results,
        "summary": {
            "avg_credibility_gain": f"+{round(avg_credibility_gain, 1)}%",
            "avg_hallucination_reduction": f"{round(avg_halluc_reduction, 1)}%"
        }
    }


# ── STUDY 2: Ablation Study ────────────────────────────────────
def study2_ablation():
    print(f"\n{SEPARATOR}")
    print("STUDY 2: Ablation Study — Each Component's Impact")
    print(SEPARATOR)

    topic = "Social media is harmful"
    print(f"Topic: {topic}\n")

    results = {}

    # Config A — No auditor (raw chunks, no scoring)
    print("Config A: No auditor...")
    retriever = build_retriever(topic)
    raw_docs = retriever.invoke(topic)
    context_a = "\n\n".join(d.page_content for d in raw_docs)
    fc_a = fact_check_argument(context_a[:500], topic, context_a)
    results["no_auditor"] = {
        "chunks_used": len(raw_docs),
        "hallucinations": fc_a["hallucination_count"],
        "credibility": fc_a["overall_credibility"]
    }
    print(f"  Chunks: {len(raw_docs)} | Hallucinations: {fc_a['hallucination_count']}")

    # Config B — Auditor only, no fact checker
    print("Config B: Auditor only...")
    audit = audit_and_rerank(raw_docs, topic, threshold=0.7)
    top_docs = audit["ranked_docs"][:3]
    context_b = "\n\n".join(d.page_content for d in top_docs)
    fc_b = fact_check_argument(context_b[:500], topic, context_b)
    results["auditor_only"] = {
        "chunks_used": len(top_docs),
        "hallucinations": fc_b["hallucination_count"],
        "credibility": fc_b["overall_credibility"],
        "filtered": audit["metrics"]["chunks_filtered"]
    }
    print(f"  Chunks: {len(top_docs)} | Hallucinations: {fc_b['hallucination_count']}")

    # Config C — Full system
    print("Config C: Full system...")
    result_c = run_debate(topic, rounds=1)
    metrics_c = result_c["metrics_summary"]
    results["full_system"] = {
        "chunks_used": metrics_c["retrieval"]["chunks_kept"],
        "hallucinations": metrics_c["hallucination_flags"],
        "credibility": 1 - metrics_c["hallucination_rate"] / 100,
        "claims_checked": metrics_c["total_claims_checked"]
    }
    print(f"  Chunks: {metrics_c['retrieval']['chunks_kept']} | "
          f"Hallucinations: {metrics_c['hallucination_flags']}")

    print(f"\n── STUDY 2 SUMMARY ──")
    print(f"No auditor    → {results['no_auditor']['hallucinations']} hallucinations")
    print(f"Auditor only  → {results['auditor_only']['hallucinations']} hallucinations")
    print(f"Full system   → {results['full_system']['hallucinations']} hallucinations")

    return {
        "study": "Ablation",
        "topic": topic,
        "results": results
    }


# ── STUDY 3: Context Quality Score ────────────────────────────
def study3_context_quality():
    print(f"\n{SEPARATOR}")
    print("STUDY 3: Context Quality — RAG Relevance Scores")
    print(SEPARATOR)

    results = []

    for topic in TOPICS:
        print(f"\nTesting: {topic}")

        retriever = build_retriever(topic)
        raw_docs = retriever.invoke(topic)
        audit = audit_and_rerank(raw_docs, topic, threshold=0.7)

        scores = [
            entry["score"]
            for entry in audit["audit_log"]
        ]

        avg_score = round(sum(scores) / len(scores), 3) if scores else 0
        max_score = round(max(scores), 3) if scores else 0
        min_score = round(min(scores), 3) if scores else 0
        above_threshold = sum(1 for s in scores if s >= 0.7)

        results.append({
            "topic": topic,
            "total_chunks": len(scores),
            "avg_relevance": avg_score,
            "max_relevance": max_score,
            "min_relevance": min_score,
            "above_threshold": above_threshold,
            "quality_rate": f"{round(above_threshold/len(scores)*100, 1)}%"
        })

        print(f"  Avg relevance : {avg_score}")
        print(f"  Quality rate  : {round(above_threshold/len(scores)*100, 1)}%")

    avg_quality = sum(
        float(r["quality_rate"].replace("%", ""))
        for r in results
    ) / len(results)

    avg_relevance = sum(r["avg_relevance"] for r in results) / len(results)

    print(f"\n── STUDY 3 SUMMARY ──")
    print(f"Avg chunk quality rate : {round(avg_quality, 1)}%")
    print(f"Avg relevance score    : {round(avg_relevance, 3)}")

    return {
        "study": "Context Quality",
        "results": results,
        "summary": {
            "avg_quality_rate": f"{round(avg_quality, 1)}%",
            "avg_relevance_score": round(avg_relevance, 3)
        }
    }


# ── STUDY 4: Speed Benchmark ───────────────────────────────────
def study4_speed_benchmark():
    print(f"\n{SEPARATOR}")
    print("STUDY 4: Speed Benchmark — Component Timing")
    print(SEPARATOR)

    topic = "AI will replace humans"
    print(f"Topic: {topic}\n")

    timings = {}

    # RAG only
    t0 = time.time()
    retriever = build_retriever(topic)
    raw_docs = retriever.invoke(topic)
    timings["rag_retrieval"] = round(time.time() - t0, 2)
    print(f"RAG retrieval     : {timings['rag_retrieval']}s")

    # Auditor
    t0 = time.time()
    audit = audit_and_rerank(raw_docs, topic, threshold=0.7)
    timings["auditor"] = round(time.time() - t0, 2)
    print(f"Auditor           : {timings['auditor']}s")

    # Fact checker
    context = "\n\n".join(
        d.page_content for d in audit["ranked_docs"][:3]
    )
    t0 = time.time()
    fc = fact_check_argument("AI will definitely replace all human jobs", topic, context)
    timings["fact_checker"] = round(time.time() - t0, 2)
    print(f"Fact checker      : {timings['fact_checker']}s")

    # Full pipeline
    t0 = time.time()
    run_debate(topic, rounds=1)
    timings["full_pipeline"] = round(time.time() - t0, 2)
    print(f"Full pipeline     : {timings['full_pipeline']}s")

    overhead = round(
        timings["full_pipeline"] - timings["rag_retrieval"], 2
    )
    agent_overhead_pct = round(
        overhead / timings["full_pipeline"] * 100, 1
    )

    print(f"\n── STUDY 4 SUMMARY ──")
    print(f"RAG retrieval     : {timings['rag_retrieval']}s")
    print(f"Auditor overhead  : {timings['auditor']}s")
    print(f"Fact check time   : {timings['fact_checker']}s")
    print(f"Total pipeline    : {timings['full_pipeline']}s")
    print(f"Agent overhead    : {agent_overhead_pct}% of total time")

    return {
        "study": "Speed Benchmark",
        "timings": timings,
        "summary": {
            "rag_retrieval_seconds": timings["rag_retrieval"],
            "auditor_seconds": timings["auditor"],
            "fact_checker_seconds": timings["fact_checker"],
            "full_pipeline_seconds": timings["full_pipeline"],
            "agent_overhead_pct": f"{agent_overhead_pct}%"
        }
    }


# ── MAIN RUNNER ────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🚀 AI DEBATE ARENA — FULL EVALUATION SUITE")
    print(f"Started: {datetime.now().strftime('%d %b %Y %H:%M')}")

    all_results = {}

    all_results["study1"] = study1_baseline_vs_improved()
    all_results["study2"] = study2_ablation()
    all_results["study3"] = study3_context_quality()
    all_results["study4"] = study4_speed_benchmark()

    # Save full results
    os.makedirs("eval", exist_ok=True)
    output_path = f"eval/results_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n\n{'=' * 60}")
    print("✅ FULL EVAL COMPLETE")
    print(f"Results saved to: {output_path}")
    print(f"{'=' * 60}")

    # Final resume-ready summary
    print("\n📊 RESUME-READY NUMBERS:")
    s1 = all_results["study1"]["summary"]
    s3 = all_results["study3"]["summary"]
    s4 = all_results["study4"]["summary"]

    print(f"  Credibility gain with auditor  : {s1['avg_credibility_gain']}")
    print(f"  Hallucination reduction        : {s1['avg_hallucination_reduction']}")
    print(f"  Avg chunk quality rate         : {s3['avg_quality_rate']}")
    print(f"  Avg relevance score            : {s3['avg_relevance_score']}")
    print(f"  Full pipeline speed            : {s4['full_pipeline_seconds']}s")
    print(f"  Agent overhead                 : {s4['agent_overhead_pct']}")