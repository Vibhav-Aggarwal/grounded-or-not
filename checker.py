"""Grounded or Not: Deterministic claim-level grounding checker for AI support answers.

Given a reference policy document and an AI-generated answer, splits the answer into
claims and assigns each claim a verdict:
  - SUPPORTED    : Claim is backed by the reference (matching numbers & polarity).
  - PARTIAL      : Core fact is supported, but the claim adds unsupported extras.
  - CONTRADICTED : Same topic as a reference sentence, but conflicts on numbers or polarity.
  - UNSUPPORTED  : Policy-adjacent claim not backed by the reference document.
  - OFF_TOPIC    : No meaningful overlap with the reference document at all.

Optional stretch: accepts `required_facts` and flags any required policy facts omitted
from the AI answer.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to", "of",
    "in", "on", "at", "by", "for", "with", "from", "as", "that", "this", "these",
    "those", "it", "its", "we", "our", "you", "your", "they", "their", "or", "and",
    "but", "if", "then", "than", "so", "can", "could", "will", "would", "may",
    "might", "shall", "should", "must", "have", "has", "had", "do", "does", "did",
    "also", "just", "very", "more", "most", "any", "all", "within", "after", "before",
    "about", "into", "over", "under", "up", "down", "out", "here", "there", "please",
    "hello", "hi", "thanks", "thank", "sure", "yes", "well", "per",
}

NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor", "cannot", "cant", "wont", "dont",
    "doesnt", "didnt", "isnt", "arent", "excluded", "ineligible", "prohibited",
    "nonrefundable", "non-refundable", "denied", "refuse", "without",
}

NUMBER_RE = re.compile(r"(?:\$|₹|€|£)?\b\d+(?:\.\d+)?%?\b")
WORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


@dataclass(frozen=True)
class ClaimVerdict:
    claim: str
    verdict: str  # SUPPORTED | PARTIAL | CONTRADICTED | UNSUPPORTED | OFF_TOPIC
    confidence: float
    evidence: str | None
    reason: str


@dataclass(frozen=True)
class CheckReport:
    overall_verdict: str
    claims: list[ClaimVerdict]
    missing_required_facts: list[str]

    def to_dict(self) -> dict:
        return {
            "overall_verdict": self.overall_verdict,
            "claims": [asdict(c) for c in self.claims],
            "missing_required_facts": self.missing_required_facts,
        }


def split_sentences(text: str) -> list[str]:
    """Split text into clean sentences/claims."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    # Split on sentence-ending punctuation followed by whitespace and a capital/digit/quote
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", cleaned)
    return [p.strip() for p in parts if p.strip()]


def content_tokens(text: str) -> set[str]:
    """Extract normalized content words (lowercase, simple stemming, no stopwords)."""
    raw = WORD_RE.findall(text.lower())
    out: set[str] = set()
    for w in raw:
        w_norm = w.replace("-", "")
        if w in STOPWORDS or w_norm in STOPWORDS or len(w_norm) <= 1:
            continue
        # Light suffix normalization (plural/gerund/past)
        if len(w_norm) > 4 and w_norm.endswith("ies"):
            w_norm = w_norm[:-3] + "y"
        elif len(w_norm) > 4 and w_norm.endswith("ing"):
            w_norm = w_norm[:-3]
        elif len(w_norm) > 4 and w_norm.endswith("ed"):
            w_norm = w_norm[:-2]
        elif len(w_norm) > 3 and w_norm.endswith("s") and not w_norm.endswith("ss"):
            w_norm = w_norm[:-1]
        out.add(w_norm)
    return out


def extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric literals (e.g. '30', '$25', '15%')."""
    return {m.group(0).lower() for m in NUMBER_RE.finditer(text)}


def has_negation(text: str) -> bool:
    """Detect explicit negation or exclusion polarity in a sentence."""
    words = set(WORD_RE.findall(text.lower()))
    if words & NEGATION_WORDS:
        return True
    # Catch contractions like don't / won't / can't
    collapsed = {w.replace("'", "") for w in re.findall(r"[a-z']+", text.lower())}
    return bool(collapsed & NEGATION_WORDS)


def _overlap_score(claim_toks: set[str], ref_toks: set[str]) -> float:
    if not claim_toks or not ref_toks:
        return 0.0
    shared = claim_toks & ref_toks
    return len(shared) / len(claim_toks)


def check_claim(claim: str, ref_sentences: list[str], all_ref_tokens: set[str]) -> ClaimVerdict:
    """Evaluate a single answer claim against reference sentences."""
    c_toks = content_tokens(claim)
    if not c_toks:
        return ClaimVerdict(claim, "OFF_TOPIC", 0.5, None, "No substantive tokens in claim.")

    # Check global topical overlap first
    global_overlap = len(c_toks & all_ref_tokens) / len(c_toks)
    if global_overlap < 0.15:
        return ClaimVerdict(
            claim=claim,
            verdict="OFF_TOPIC",
            confidence=round(1.0 - global_overlap, 2),
            evidence=None,
            reason="Almost no topical overlap with the reference document.",
        )

    # Find best-matching reference sentence (weighted by shared tokens + Jaccard)
    best_ref = ""
    best_cov = 0.0
    best_jaccard = 0.0
    best_shared = 0
    for rs in ref_sentences:
        r_toks = content_tokens(rs)
        shared = len(c_toks & r_toks)
        cov = shared / len(c_toks)
        union = len(c_toks | r_toks) or 1
        jacc = shared / union
        if (shared, cov, jacc) > (best_shared, best_cov, best_jaccard):
            best_shared, best_cov, best_jaccard, best_ref = shared, cov, jacc, rs

    if best_shared < 2 and best_cov < 0.35:
        return ClaimVerdict(
            claim=claim,
            verdict="UNSUPPORTED",
            confidence=round(1.0 - best_cov, 2),
            evidence=best_ref or None,
            reason="Topic is policy-related, but no reference sentence backs this claim.",
        )

    # Check numeric contradictions vs added unsupported numbers
    c_nums = extract_numbers(claim)
    r_nums = extract_numbers(best_ref)
    if c_nums and r_nums and not c_nums.issubset(r_nums):
        unmatched = sorted(c_nums - r_nums)
        # If all reference numbers ARE preserved and the claim adds extra figures -> PARTIAL
        if r_nums.issubset(c_nums):
            return ClaimVerdict(
                claim=claim,
                verdict="PARTIAL",
                confidence=0.8,
                evidence=best_ref,
                reason=(
                    f"Matches reference figure(s) {sorted(r_nums)}, but adds unsupported "
                    f"figure(s) {unmatched}."
                ),
            )
        return ClaimVerdict(
            claim=claim,
            verdict="CONTRADICTED",
            confidence=0.9,
            evidence=best_ref,
            reason=f"Numeric mismatch: claim states {unmatched}, reference states {sorted(r_nums)}.",
        )

    # Check polarity inversion (negation mismatch on closely matched claim)
    c_neg = has_negation(claim)
    r_neg = has_negation(best_ref)
    if c_neg != r_neg and best_shared >= 2:
        return ClaimVerdict(
            claim=claim,
            verdict="CONTRADICTED",
            confidence=0.85,
            evidence=best_ref,
            reason=(
                f"Polarity conflict: claim negation={c_neg} vs reference negation={r_neg}."
            ),
        )

    # Check if claim adds unsupported numeric promises when reference has none
    if c_nums and not r_nums:
        return ClaimVerdict(
            claim=claim,
            verdict="PARTIAL",
            confidence=0.75,
            evidence=best_ref,
            reason=f"Adds specific figure(s) {sorted(c_nums)} not present in reference sentence.",
        )

    # Distinguish full support vs partial (core supported + unsupported extra clauses)
    if best_cov >= 0.55:
        return ClaimVerdict(
            claim=claim,
            verdict="SUPPORTED",
            confidence=round(min(0.95, 0.5 + best_cov * 0.5), 2),
            evidence=best_ref,
            reason=f"Backed by reference ({best_shared}/{len(c_toks)} content terms matched).",
        )

    if best_cov >= 0.25:
        extra_terms = sorted((c_toks - all_ref_tokens))[:5]
        return ClaimVerdict(
            claim=claim,
            verdict="PARTIAL",
            confidence=round(0.5 + best_cov * 0.4, 2),
            evidence=best_ref,
            reason=(
                "Partially grounded, but introduces unsupported terms: "
                f"{extra_terms}."
            ),
        )

    return ClaimVerdict(
        claim=claim,
        verdict="UNSUPPORTED",
        confidence=0.7,
        evidence=best_ref,
        reason="Insufficient evidence in the reference document.",
    )


def check_answer(
    reference_text: str,
    answer_text: str,
    required_facts: Iterable[str] | None = None,
) -> CheckReport:
    """Check every claim in `answer_text` against `reference_text`."""
    ref_sentences = split_sentences(reference_text)
    all_ref_tokens = content_tokens(reference_text)
    answer_claims = split_sentences(answer_text)

    verdicts = [
        check_claim(claim, ref_sentences, all_ref_tokens) for claim in answer_claims
    ]

    # Stretch: detect omitted required facts
    missing_facts: list[str] = []
    if required_facts:
        ans_tokens = content_tokens(answer_text)
        ans_nums = extract_numbers(answer_text)
        for fact in required_facts:
            f_toks = content_tokens(fact)
            f_nums = extract_numbers(fact)
            tok_cov = (len(f_toks & ans_tokens) / len(f_toks)) if f_toks else 1.0
            nums_ok = f_nums.issubset(ans_nums) if f_nums else True
            if tok_cov < 0.5 or not nums_ok:
                missing_facts.append(fact)

    # Roll up overall verdict
    v_set = {v.verdict for v in verdicts}
    if not verdicts:
        overall = "OFF_TOPIC"
    elif "CONTRADICTED" in v_set:
        overall = "CONTRADICTED"
    elif "UNSUPPORTED" in v_set:
        overall = "UNSUPPORTED"
    elif "OFF_TOPIC" in v_set and v_set == {"OFF_TOPIC"}:
        overall = "OFF_TOPIC"
    elif "PARTIAL" in v_set or "OFF_TOPIC" in v_set or missing_facts:
        overall = "PARTIAL"
    else:
        overall = "SUPPORTED"

    return CheckReport(
        overall_verdict=overall,
        claims=verdicts,
        missing_required_facts=missing_facts,
    )


def _run_demo() -> int:
    base = Path(__file__).parent / "examples"
    policy = (base / "policy.txt").read_text(encoding="utf-8")
    required = [
        "Items must be unused and in original packaging.",
        "Refunds are processed within 5 business days.",
    ]
    cases = [
        ("Supported", "case_supported.txt"),
        ("In-Between (Partial)", "case_in_between.txt"),
        ("Unsupported", "case_unsupported.txt"),
        ("Contradicts Reference", "case_contradicts.txt"),
        ("Off-Topic", "case_off_topic.txt"),
    ]
    for label, fname in cases:
        ans = (base / fname).read_text(encoding="utf-8")
        rep = check_answer(policy, ans, required_facts=required)
        print(f"\n=== {label} ({fname}) => OVERALL: {rep.overall_verdict} ===")
        for c in rep.claims:
            print(f"  [{c.verdict:12s}] (conf={c.confidence:.2f}) {c.claim}")
            print(f"      -> {c.reason}")
        if rep.missing_required_facts:
            print(f"  [MISSING FACTS] {rep.missing_required_facts}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check whether an AI answer is grounded in a reference policy document."
    )
    parser.add_argument("--ref", type=Path, help="Path to reference policy text file.")
    parser.add_argument("--answer", type=Path, help="Path to AI answer text file.")
    parser.add_argument(
        "--require",
        action="append",
        default=[],
        help="Required policy fact that must appear in the answer (repeatable).",
    )
    parser.add_argument("--json", action="store_true", help="Output JSON report.")
    parser.add_argument("--demo", action="store_true", help="Run all 5 built-in example cases.")
    args = parser.parse_args(argv)

    if args.demo or (not args.ref and not args.answer):
        return _run_demo()

    if not args.ref or not args.answer:
        parser.error("Provide both --ref and --answer (or use --demo).")

    ref_text = args.ref.read_text(encoding="utf-8")
    ans_text = args.answer.read_text(encoding="utf-8")
    report = check_answer(ref_text, ans_text, required_facts=args.require)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"OVERALL VERDICT: {report.overall_verdict}")
        for c in report.claims:
            print(f"- [{c.verdict}] {c.claim}\n  Reason: {c.reason}")
            if c.evidence:
                print(f"  Evidence: {c.evidence}")
        if report.missing_required_facts:
            print("MISSING REQUIRED FACTS:")
            for f in report.missing_required_facts:
                print(f"  - {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
