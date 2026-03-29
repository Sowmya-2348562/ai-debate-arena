from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os
import json

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.0,
    max_tokens=512
)


def extract_claims(argument: str, topic: str) -> list:
    """Extract factual claims from an agent's argument"""
    prompt = ChatPromptTemplate.from_template("""
You are a claim extractor. Extract all factual claims from this argument.

Topic: {topic}
Argument: {argument}

Respond ONLY with valid JSON, nothing else:
{{
  "claims": [
    "<factual claim 1>",
    "<factual claim 2>",
    "<factual claim 3>"
  ]
}}

Extract maximum 3 most important factual claims.
""")
    chain = prompt | llm
    response = chain.invoke({"topic": topic, "argument": argument})

    try:
        result = json.loads(response.content)
        return result.get("claims", [])
    except Exception:
        return []


def verify_claim(claim: str, context: str) -> dict:
    """Verify a single claim against retrieved context"""
    prompt = ChatPromptTemplate.from_template("""
You are a fact checker. Verify if this claim is supported by the context.

Claim: {claim}
Context from verified sources: {context}

Respond ONLY with valid JSON, nothing else:
{{
  "verdict": "<SUPPORTED or UNSUPPORTED or PARTIAL>",
  "confidence": <0.0 to 1.0>,
  "explanation": "<one sentence>",
  "is_hallucination": <true or false>
}}
""")
    chain = prompt | llm
    response = chain.invoke({"claim": claim, "context": context})

    try:
        return json.loads(response.content)
    except Exception:
        return {
            "verdict": "UNKNOWN",
            "confidence": 0.5,
            "explanation": "Could not verify",
            "is_hallucination": False
        }


def fact_check_argument(
    argument: str,
    topic: str,
    context: str,
    tracker=None
) -> dict:
    """
    Full fact check pipeline:
    argument → extract claims → verify each → return report
    """
    claims = extract_claims(argument, topic)

    if not claims:
        return {
            "claims_checked": [],
            "hallucination_count": 0,
            "overall_credibility": 1.0,
            "summary": "No factual claims found to verify."
        }

    verified_claims = []
    hallucination_count = 0

    for claim in claims:
        result = verify_claim(claim, context)
        flagged = result.get("is_hallucination", False)

        if flagged:
            hallucination_count += 1

        verified_claims.append({
            "claim": claim,
            "verdict": result.get("verdict", "UNKNOWN"),
            "confidence": result.get("confidence", 0.5),
            "explanation": result.get("explanation", ""),
            "flagged": flagged
        })

        # Log to metrics tracker if provided
        if tracker:
            tracker.log_fact_check(
                claim=claim,
                verdict=result.get("verdict", "UNKNOWN"),
                flagged=flagged
            )

    # Overall credibility score
    credibility = 1.0 - (hallucination_count / len(claims))

    return {
        "claims_checked": verified_claims,
        "hallucination_count": hallucination_count,
        "overall_credibility": round(credibility, 2),
        "summary": (
            f"Checked {len(claims)} claims. "
            f"{hallucination_count} flagged as potential hallucinations. "
            f"Credibility: {round(credibility * 100)}%"
        )
    }