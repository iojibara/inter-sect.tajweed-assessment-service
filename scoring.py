"""
scoring.py

Aggregates individual rule-check results (one per segment) into a
per-recitation report: an overall score, a breakdown by rule type, and
the full per-segment detail — so a teacher or student can see WHERE
points were lost, not just one composite number.
"""

from dataclasses import dataclass, field


@dataclass
class RuleScore:
    rule_type: str        # "baseline" | "madd" | "qalqalah" | ...
    segment_label: str
    score: float           # 0-100
    verdict: str
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "rule_type": self.rule_type,
            "segment_label": self.segment_label,
            "score": self.score,
            "verdict": self.verdict,
            "details": self.details,
        }


@dataclass
class RecitationReport:
    name: str
    rule_scores: list[RuleScore]

    def overall_score(self) -> float:
        if not self.rule_scores:
            return 0.0
        return round(sum(r.score for r in self.rule_scores) / len(self.rule_scores), 1)

    def by_rule_type(self) -> dict:
        buckets: dict[str, list[float]] = {}
        for r in self.rule_scores:
            buckets.setdefault(r.rule_type, []).append(r.score)
        return {rt: round(sum(scores) / len(scores), 1) for rt, scores in buckets.items()}

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "overall_score": self.overall_score(),
            "by_rule_type": self.by_rule_type(),
            "segments": [r.to_dict() for r in self.rule_scores],
        }
