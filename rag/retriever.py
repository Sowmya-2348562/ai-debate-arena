from dotenv import load_dotenv
import os

load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")

import wikipedia
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rag.auditor import audit_and_rerank


def build_retriever(topic: str):
    try:
        page = wikipedia.page(topic, auto_suggest=True)
        raw_text = page.content
    except Exception:
        raw_text = f"The topic is: {topic}. Argue based on general knowledge."

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.create_documents([raw_text])

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="debate_docs"
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 8})
    return retriever


def get_audited_context(topic: str) -> dict:
    """
    Full RAG pipeline with audit:
    retrieve → score → filter → rerank → return best context
    """
    retriever = build_retriever(topic)
    raw_docs = retriever.invoke(topic)

    audit_result = audit_and_rerank(raw_docs, topic, threshold=0.4)

    # Format top docs into a single context string
    top_docs = audit_result["ranked_docs"][:3]
    context = "\n\n".join(doc.page_content for doc in top_docs)

    return {
        "context": context,
        "audit_log": audit_result["audit_log"],
        "metrics": audit_result["metrics"]
    }

def get_baseline_context(topic: str) -> dict:
    """
    Baseline RAG (no filtering, no scoring)
    """
    retriever = build_retriever(topic)
    docs = retriever.invoke(topic)

    top_docs = docs[:3]
    context = "\n\n".join(doc.page_content for doc in top_docs)

    return {
        "context": context,
        "chunks_used": len(top_docs)
    }