# Grounded or Not

A deterministic, zero-API claim-level grounding checker for AI support answers against a reference policy document.

Given a reference policy and an AI-generated answer, `checker.py` splits the answer into individual claims and classifies each claim as:

- **`SUPPORTED`** — Backed by the reference document (matching content, numeric constraints, and polarity).
- **`PARTIAL`** — Core topic is grounded, but the claim introduces unsupported extras or figures.
- **`CONTRADICTED`** — Matches a policy topic, but conflicts on a number (e.g., `60 days` vs `30 days`) or polarity (`refundable` vs `non-refundable`).
- **`UNSUPPORTED`** — Policy-adjacent claim with no backing sentence in the reference.
- **`OFF_TOPIC`** — No meaningful topical overlap with the reference document.

It also supports an optional **`required_facts`** list to flag mandatory policy disclaimers omitted from the AI answer.

## Quick Start (One Command)

```bash
# Run all 5 built-in example cases (supported, in-between, unsupported, contradicts, off-topic)
uv run python checker.py --demo

# Run the test suite
uv run pytest

# Check a custom policy + answer pair (JSON output + required-fact check)
uv run python checker.py \
  --ref examples/policy.txt \
  --answer examples/case_in_between.txt \
  --require "Items must be unused and in original packaging." \
  --json
```

## Example Cases Included (`examples/`)
1. `case_supported.txt` — Fully grounded in `examples/policy.txt`.
2. `case_in_between.txt` — Mixes a real 30-day return rule with a fabricated `$25 loyalty voucher`.
3. `case_unsupported.txt` — Hallucinates in-home drone pickup and lifetime accidental screen replacement.
4. `case_contradicts.txt` — Numeric contradiction (`60 days` vs `30 days`) and polarity contradiction (`refundable` vs `non-refundable`).
5. `case_off_topic.txt` — Completely unrelated text about Tokyo cherry blossoms.

## Where This Checker Gets It Wrong (Known Failure Modes)

Because this checker is intentionally deterministic and lexical-rule-based (no LLM/NLI model), it has clear blind spots:

1. **Paraphrases with low lexical overlap:** If the policy says *"30 days of delivery"* and the answer says *"one month after arrival"*, token overlap drops and `30` vs `one` will not align — causing a false `UNSUPPORTED` or `PARTIAL`.
2. **Implicit numeric equivalence:** `"2 weeks"` vs `"14 days"` or `"$10"` vs `"ten dollars"` are not normalized to a shared canonical unit yet.
3. **Subtle negation scope:** Sentence-level polarity detection (`has_negation`) can misclassify double negatives or conditional clauses (*"not available unless damaged"*).
4. **Cross-sentence coreference:** If sentence 2 says *"It takes 5 business days"* without repeating *"Refunds"*, sentence-level matching loses the antecedent.
5. **Multi-sentence synthesis:** A valid claim that combines two separate policy sentences can score lower against any single sentence.

## What I'd Change With More Time

Add a **two-stage verifier**: keep this fast deterministic pre-filter for exact numeric/unit normalization (`14 days == 2 weeks`) and hard constraint checks, then route only `PARTIAL` / ambiguous claims to a lightweight NLI cross-encoder (e.g., DeBERTa-v3-NLI) with calibrated thresholds measured on a labelled eval set (precision/recall at fixed false-positive rate).
