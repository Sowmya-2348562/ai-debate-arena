from dotenv import load_dotenv
import os

load_dotenv()

groq_key = os.getenv("GROQ_API_KEY")
if not groq_key:
    raise ValueError("GROQ_API_KEY not found! Check your .env file")

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=groq_key,
    temperature=0.7,
    max_tokens=512
)


# ── Agent 1: Defender ──────────────────────────────────────────
def defender_agent(topic: str, context: str, history: str) -> str:
    prompt = ChatPromptTemplate.from_template("""
You are the DEFENDER in a debate. Strongly support the topic using the provided facts.

Topic: {topic}
Verified context: {context}
Debate history: {history}

Give your argument in 3-4 sentences. Be sharp and convincing.
Start with "DEFENDER:"
""")
    chain = prompt | llm
    response = chain.invoke({
        "topic": topic,
        "context": context,
        "history": history
    })
    return response.content


# ── Agent 2: Devil's Advocate ──────────────────────────────────
def devils_advocate_agent(topic: str, context: str, history: str) -> str:
    prompt = ChatPromptTemplate.from_template("""
You are the DEVIL'S ADVOCATE in a debate. Challenge and oppose the topic using facts.

Topic: {topic}
Verified context: {context}
Debate history: {history}

Give your argument in 3-4 sentences. Be sharp and convincing.
Start with "DEVIL'S ADVOCATE:"
""")
    chain = prompt | llm
    response = chain.invoke({
        "topic": topic,
        "context": context,
        "history": history
    })
    return response.content


# ── Agent 3: Judge ─────────────────────────────────────────────
def judge_agent(topic: str, full_debate: str) -> str:
    prompt = ChatPromptTemplate.from_template("""
You are an impartial JUDGE evaluating a debate.

Topic: {topic}
Full debate: {full_debate}

Score each side out of 10 for facts, argument strength, persuasiveness.
Declare a winner.

Format exactly like this:
JUDGE'S VERDICT:
Defender score: X/10
Devil's Advocate score: X/10
Winner: [name] — [one sentence reason]
""")
    chain = prompt | llm
    response = chain.invoke({
        "topic": topic,
        "full_debate": full_debate
    })
    return response.content 