from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os
import json
import time

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.0,  # deterministic for scoring
    max_tokens=256
)


def score_chunk(chunk_text: str, topic: str) -> dict:
    prompt = ChatPromptTemplate.from_template("""
You are a RAG quality auditor. Score this text chunk for relevance to the topic STRICTLY.

Be harsh:
- 0.0–0.3 → irrelevant
- 0.4–0.6 → weak / generic
- 0.7–1.0 → highly relevant and useful for debate

Only give high scores if the chunk directly contains strong arguments or facts about the topic.

Topic: {topic}
Chunk: {chunk}

Respond ONLY with valid JSON, nothing else:
{{
  "relevance_score": <0.0 to 1.0>,
  "reason": "<one sentence why>",
  "contains_facts": <true or false>,
  "useful_for_debate": <true or false>
}}
""")
    chain = prompt | llm
    response = chain.invoke({"topic": topic, "chunk": chunk_text})

    try:
        return json.loads(response.content)
    except Exception:
        return {
            "relevance_score": 0.5,
            "reason": "Could not parse score",
            "contains_facts": True,
            "useful_for_debate": True
        }


def audit_and_rerank(docs: list, topic: str, threshold: float = 0.7) -> dict:
    """
    Takes raw retrieved docs, scores each one,
    filters weak chunks, returns ranked results + audit log
    """
    audit_log = []
    scored_docs = []

    for doc in docs:
        score_result = score_chunk(doc.page_content[:300], topic)
        time.sleep(2)
        audit_log.append({
            "chunk_preview": doc.page_content[:80] + "...",
            "score": score_result.get("relevance_score", 0),
            "reason": score_result.get("reason", ""),
            "contains_facts": score_result.get("contains_facts", False),
            "useful_for_debate": score_result.get("useful_for_debate", False),
            "kept": score_result.get("relevance_score", 0) >= threshold
        })

        if score_result.get("relevance_score", 0) >= threshold:
            scored_docs.append((doc, score_result.get("relevance_score", 0)))

    # Sort by score descending — best chunks first
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    
 # Apply filtering
    ranked_docs = [doc for doc, score in scored_docs if score > threshold][:3]

# Only fallback if retrieval itself failed (not filtering)
    if len(scored_docs) == 0:
        ranked_docs = [doc for doc, _ in scored_docs[:2]]

    # Metrics
  
    total = len(docs)
    kept = len(ranked_docs)

    # average score of KEPT docs only
    kept_scores = [score for _, score in scored_docs if score > threshold]

    avg_score = (
        sum(kept_scores) / len(kept_scores) if kept_scores else 0
    )
    

    return {
        "ranked_docs": ranked_docs,
        "audit_log": audit_log,
        "metrics": {
            "total_chunks": total,
            "chunks_kept": kept,
            "chunks_filtered": total - kept,
            "avg_relevance_score": round(avg_score, 3),
            "filter_threshold": threshold
        }
    }