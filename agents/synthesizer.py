from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.3,
    max_tokens=600
)


def synthesizer_agent(
    topic: str,
    full_debate: str,
    verdict: str,
    fact_check_summaries: list,
    retrieval_metrics: dict
) -> str:
    """
    Final agent — reads everything and produces a clean,
    user-friendly summary that a non-technical person can understand
    """

    fact_summary = "\n".join(
        f"- {s}" for s in fact_check_summaries
    ) or "No fact checks available."

    retrieval_summary = (
        f"{retrieval_metrics.get('chunks_kept', 'N/A')} of "
        f"{retrieval_metrics.get('total_chunks', 'N/A')} chunks used "
        f"(avg relevance: "
        f"{retrieval_metrics.get('avg_relevance_score', 'N/A')})"
    )

    prompt = ChatPromptTemplate.from_template("""
You are a debate summarizer. Create a clean, insightful final summary.

Topic: {topic}

Full debate:
{full_debate}

Judge's verdict:
{verdict}

Fact check summaries:
{fact_summary}

RAG retrieval quality:
{retrieval_summary}

Write a structured summary with these exact sections:

SYNTHESIS:
[2-3 sentences capturing the core tension of the debate]

KEY INSIGHTS:
- [Most important insight from the debate]
- [Second insight]
- [Third insight]

RELIABILITY NOTE:
[One sentence about fact-check results and source quality]

BOTTOM LINE:
[One punchy sentence — what should the reader take away]
""")

    chain = prompt | llm
    response = chain.invoke({
        "topic": topic,
        "full_debate": full_debate,
        "verdict": verdict,
        "fact_summary": fact_summary,
        "retrieval_summary": retrieval_summary
    })

    return response.content