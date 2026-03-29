import streamlit as st
import json
import os
from datetime import datetime
from graph.debate_graph import run_debate


st.set_page_config(
    page_title="AI Debate Arena",
    page_icon="⚔️",
    layout="wide"
)

# ── Custom CSS ─────────────────────────────────────────────────
st.markdown("""
<style>
.defender-box {
    background: linear-gradient(135deg, #1a472a, #2d6a4f);
    border-left: 4px solid #52b788;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 10px 0;
    color: white;
}
.devil-box {
    background: linear-gradient(135deg, #6b2737, #9d2235);
    border-left: 4px solid #e63946;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 10px 0;
    color: white;
}
.judge-box {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border-left: 4px solid #f4d03f;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 10px 0;
    color: white;
}
.synth-box {
    background: linear-gradient(135deg, #1a237e, #283593);
    border-left: 4px solid #7986cb;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 10px 0;
    color: white;
}
.rag-box {
    background: #1e1e1e;
    border-left: 4px solid #888;
    border-radius: 8px;
    padding: 10px 16px;
    margin: 6px 0;
    color: #aaa;
    font-size: 0.85em;
}
.metric-card {
    background: #0e1117;
    border: 1px solid #333;
    border-radius: 10px;
    padding: 14px;
    text-align: center;
}
.fact-supported { color: #52b788; font-weight: bold; }
.fact-unsupported { color: #e63946; font-weight: bold; }
.fact-partial { color: #f4a261; font-weight: bold; }
.agent-label {
    font-size: 0.75em;
    font-weight: 700;
    letter-spacing: 0.1em;
    opacity: 0.85;
    margin-bottom: 6px;
}
</style>
""", unsafe_allow_html=True)

# ── History helpers ────────────────────────────────────────────
HISTORY_FILE = "history.json"

def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []

    try:
        with open(HISTORY_FILE, "r") as f:
            content = f.read().strip()

            if not content:   # ✅ empty file
                return []

            return json.loads(content)

    except json.JSONDecodeError:
        return []  # ✅ corrupted JSON fallback

def save_history(topic, metrics, verdict):
    history = load_history()
    history.append({
        "topic": topic,
        "timestamp": datetime.now().strftime("%d %b %Y, %H:%M"),
        "winner": verdict.split("Winner:")[-1].strip()[:60] if "Winner:" in verdict else "N/A",
        "duration": metrics.get("duration_seconds", 0),
        "hallucination_rate": metrics.get("hallucination_rate", 0)
    })
    with open(HISTORY_FILE, "w") as f:
        json.dump(history[-20:], f, indent=2)  # keep last 20

# ── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚔️ AI Debate Arena")
    st.caption("Multi-agent RAG debate system")
    st.divider()

    st.markdown("### 🕹️ Controls")
    rounds = st.slider("Debate rounds", 1, 3, 2)
    show_fact_checks = st.toggle("Show fact checks", value=True)
    show_audit_log = st.toggle("Show RAG audit log", value=False)
    show_metrics = st.toggle("Show metrics dashboard", value=True)

    st.divider()
    st.markdown("### 📜 Past Debates")
    history = load_history()
    if history:
        for h in reversed(history[-8:]):
            st.markdown(f"""
**{h['topic'][:35]}...**
🏆 {h['winner'][:40]}
🕐 {h['timestamp']} · ⏱️ {h['duration']}s
---""")
    else:
        st.caption("No debates yet. Start one!")

    st.divider()
    st.markdown("### 🤖 Agent Pipeline")
    st.markdown("""
1. 🔍 RAG Auditor
2. 🟢 Defender
3. 🔴 Devil's Advocate
4. ⚖️ Judge
5. 🔵 Synthesizer
    """)

# ── Main UI ────────────────────────────────────────────────────
st.markdown("# ⚔️ AI Debate Arena")
st.markdown("*Multi-agent RAG system with fact-checking, hallucination detection & synthesis*")
st.divider()

col1, col2 = st.columns([3, 1])
with col1:
    topic = st.text_input(
        "Enter debate topic",
        placeholder="e.g. Social media is harmful · AI will replace humans · Remote work is better"
    )
with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    start = st.button("⚔️ Start Debate", use_container_width=True, type="primary")

# ── Suggested topics ───────────────────────────────────────────
st.markdown("**Quick topics:**")
qcols = st.columns(4)
suggestions = [
    "AI will replace humans",
    "Social media is harmful",
    "Remote work is better",
    "Cryptocurrency is the future"
]
for i, s in enumerate(suggestions):
    if qcols[i].button(s, use_container_width=True):
        topic = s
        start = True

# ── Run debate ─────────────────────────────────────────────────
if start and topic:
    st.divider()

    # Progress bar
    progress = st.progress(0, text="🔍 Auditing retrieved chunks...")

    with st.spinner(""):
        # Step indicators
        status = st.empty()

        status.markdown("🔍 **RAG Auditor** — fetching and scoring chunks...")
        progress.progress(15)

        result = None

        try:
            # Monkey-patch to show live progress
            # (LangGraph runs synchronously so we show progress after)
            result = run_debate(topic, rounds=rounds)
            progress.progress(100, text="✅ Debate complete!")
            status.empty()
        except Exception as e:
            st.error(f"Error: {e}")
            st.stop()

    if result:
        messages = result["messages"]
        metrics = result["metrics_summary"]
        verdict = result["verdict"]

        # Save to history
        save_history(topic, metrics, verdict)

        # ── Metrics dashboard ──────────────────────────────────
        if show_metrics:
            st.markdown("### 📊 Debate Metrics")
            m1, m2, m3, m4, m5 = st.columns(5)

            m1.metric(
                "Chunks Retrieved",
                metrics.get("retrieval", {}).get("total_chunks", 0)
            )
            m2.metric(
                "Chunks Kept",
                metrics.get("retrieval", {}).get("chunks_kept", 0),
                delta=f"-{metrics.get('retrieval', {}).get('chunks_filtered', 0)} filtered"
            )
            m3.metric(
                "Claims Checked",
                metrics.get("total_claims_checked", 0)
            )
            m4.metric(
                "Hallucination Rate",
                f"{metrics.get('hallucination_rate', 0)}%",
                delta="lower is better",
                delta_color="inverse"
            )
            m5.metric(
                "Duration",
                f"{metrics.get('duration_seconds', 0)}s"
            )

            # Score bar
            scores = metrics.get("agent_scores", {})
            if scores:
                st.markdown("#### 🏆 Judge Scores")
                sc1, sc2 = st.columns(2)
                d_score = scores.get("Defender", 0)
                da_score = scores.get("Devil's Advocate", 0)
                sc1.progress(d_score / 10, text=f"🟢 Defender: {d_score}/10")
                sc2.progress(da_score / 10, text=f"🔴 Devil's Advocate: {da_score}/10")

            st.divider()

        # ── Debate transcript ──────────────────────────────────
        st.markdown("### 🎭 Debate Transcript")

        round_num = 0
        for msg in messages:
            agent = msg["agent"]
            content = msg["content"]
            mtype = msg["type"]

            if mtype == "system":
                if show_audit_log:
                    st.markdown(
                        f'<div class="rag-box">🔍 <b>RAG AUDITOR</b> — {content}</div>',
                        unsafe_allow_html=True
                    )

            elif mtype == "defender":
                if "DEFENDER" in content and round_num == 0:
                    round_num += 1
                st.markdown(f"""
<div class="defender-box">
<div class="agent-label">🟢 DEFENDER · Round {round_num}</div>
{content.replace("DEFENDER:", "").strip()}
</div>""", unsafe_allow_html=True)

                # Fact check expander
                if show_fact_checks and "fact_check" in msg:
                    fc = msg["fact_check"]
                    with st.expander(
                        f"🔬 Fact Check — Credibility: {int(fc['overall_credibility']*100)}%"
                    ):
                        for claim in fc.get("claims_checked", []):
                            verdict_class = (
                                "fact-supported" if claim["verdict"] == "SUPPORTED"
                                else "fact-unsupported" if claim["verdict"] == "UNSUPPORTED"
                                else "fact-partial"
                            )
                            icon = (
                                "✅" if claim["verdict"] == "SUPPORTED"
                                else "❌" if claim["verdict"] == "UNSUPPORTED"
                                else "⚠️"
                            )
                            st.markdown(
                                f'{icon} **Claim:** {claim["claim"]}',
                            )
                            st.markdown(
                                f'<span class="{verdict_class}">{claim["verdict"]}</span>'
                                f' ({int(claim["confidence"]*100)}% confidence) — '
                                f'{claim["explanation"]}',
                                unsafe_allow_html=True
                            )
                            st.divider()

            elif mtype == "devils_advocate":
                st.markdown(f"""
<div class="devil-box">
<div class="agent-label">🔴 DEVIL'S ADVOCATE · Round {round_num}</div>
{content.replace("DEVIL'S ADVOCATE:", "").strip()}
</div>""", unsafe_allow_html=True)
                round_num += 1

                if show_fact_checks and "fact_check" in msg:
                    fc = msg["fact_check"]
                    with st.expander(
                        f"🔬 Fact Check — Credibility: {int(fc['overall_credibility']*100)}%"
                    ):
                        for claim in fc.get("claims_checked", []):
                            verdict_class = (
                                "fact-supported" if claim["verdict"] == "SUPPORTED"
                                else "fact-unsupported" if claim["verdict"] == "UNSUPPORTED"
                                else "fact-partial"
                            )
                            icon = (
                                "✅" if claim["verdict"] == "SUPPORTED"
                                else "❌" if claim["verdict"] == "UNSUPPORTED"
                                else "⚠️"
                            )
                            st.markdown(f'{icon} **Claim:** {claim["claim"]}')
                            st.markdown(
                                f'<span class="{verdict_class}">{claim["verdict"]}</span>'
                                f' ({int(claim["confidence"]*100)}% confidence) — '
                                f'{claim["explanation"]}',
                                unsafe_allow_html=True
                            )
                            st.divider()

            elif mtype == "judge":
                st.markdown(f"""
<div class="judge-box">
<div class="agent-label">⚖️ JUDGE'S VERDICT</div>
{content.replace("JUDGE'S VERDICT:", "").strip()}
</div>""", unsafe_allow_html=True)

            elif mtype == "synthesis":
                st.markdown(f"""
<div class="synth-box">
<div class="agent-label">🔵 FINAL SYNTHESIS</div>
{content.strip()}
</div>""", unsafe_allow_html=True)

        # ── RAG Audit log ──────────────────────────────────────
        if show_audit_log and result.get("audit_log"):
            st.divider()
            st.markdown("### 🔍 RAG Audit Log")
            st.caption("Every retrieved chunk scored for relevance")
            for i, log in enumerate(result["audit_log"]):
                color = "🟢" if log["kept"] else "🔴"
                with st.expander(
                    f"{color} Chunk {i+1} — Score: {log['score']} — "
                    f"{'KEPT' if log['kept'] else 'FILTERED'}"
                ):
                    st.markdown(f"**Preview:** {log['chunk_preview']}")
                    st.markdown(f"**Reason:** {log['reason']}")
                    st.markdown(f"**Contains facts:** {log['contains_facts']}")
                    st.markdown(f"**Useful for debate:** {log['useful_for_debate']}")

        # ── Export ─────────────────────────────────────────────
        st.divider()
        st.markdown("### 💾 Export")
        export_data = {
            "topic": topic,
            "timestamp": datetime.now().isoformat(),
            "rounds": rounds,
            "metrics": metrics,
            "verdict": verdict,
            "synthesis": result.get("synthesis", ""),
            "transcript": [
                {"agent": m["agent"], "content": m["content"]}
                for m in messages
            ]
        }
        st.download_button(
            label="📥 Download Full Debate (JSON)",
            data=json.dumps(export_data, indent=2),
            file_name=f"debate_{topic[:30].replace(' ','_')}.json",
            mime="application/json",
            use_container_width=True
        )

elif start and not topic:
    st.warning("Please enter a topic first!")