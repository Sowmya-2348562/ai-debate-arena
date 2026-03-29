from datetime import datetime


class MetricsTracker:
    def __init__(self):
        self.retrieval_metrics = {}
        self.fact_check_results = []
        self.agent_scores = {}
        self.start_time = datetime.now()

    def log_retrieval(self, metrics: dict):
        self.retrieval_metrics = metrics

    def log_fact_check(self, claim: str, verdict: str, flagged: bool):
        self.fact_check_results.append({
            "claim": claim,
            "verdict": verdict,
            "flagged": flagged
        })

    def log_agent_score(self, agent: str, score: int):
        self.agent_scores[agent] = score

    def get_summary(self) -> dict:
        flagged = sum(1 for f in self.fact_check_results if f["flagged"])
        total_facts = len(self.fact_check_results)
        duration = (datetime.now() - self.start_time).seconds

        return {
            "retrieval": self.retrieval_metrics,
            "hallucination_flags": flagged,
            "total_claims_checked": total_facts,
            "hallucination_rate": (
                round(flagged / total_facts * 100, 1)
                if total_facts > 0 else 0
            ),
            "agent_scores": self.agent_scores,
            "duration_seconds": duration
        }