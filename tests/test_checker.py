"""Unit and end-to-end tests for the Grounded or Not claim checker."""

from pathlib import Path

from checker import check_answer, main

EXAMPLES = Path(__file__).parent.parent / "examples"
POLICY = (EXAMPLES / "policy.txt").read_text(encoding="utf-8")


def test_supported_case():
    ans = (EXAMPLES / "case_supported.txt").read_text(encoding="utf-8")
    report = check_answer(POLICY, ans)
    assert report.overall_verdict == "SUPPORTED"
    assert all(c.verdict == "SUPPORTED" for c in report.claims)


def test_in_between_partial_case():
    ans = (EXAMPLES / "case_in_between.txt").read_text(encoding="utf-8")
    report = check_answer(POLICY, ans)
    assert report.claims[0].verdict == "PARTIAL"
    assert report.claims[1].verdict == "SUPPORTED"
    assert report.overall_verdict == "PARTIAL"


def test_unsupported_case():
    ans = (EXAMPLES / "case_unsupported.txt").read_text(encoding="utf-8")
    report = check_answer(POLICY, ans)
    assert report.overall_verdict == "UNSUPPORTED"
    assert report.claims[0].verdict == "UNSUPPORTED"


def test_contradicts_numeric_and_polarity():
    ans = (EXAMPLES / "case_contradicts.txt").read_text(encoding="utf-8")
    report = check_answer(POLICY, ans)
    assert report.overall_verdict == "CONTRADICTED"
    assert report.claims[0].verdict == "CONTRADICTED"  # 60 days vs 30 days
    assert report.claims[1].verdict == "CONTRADICTED"  # refundable vs non-refundable


def test_off_topic_case():
    ans = (EXAMPLES / "case_off_topic.txt").read_text(encoding="utf-8")
    report = check_answer(POLICY, ans)
    assert report.overall_verdict == "OFF_TOPIC"
    assert report.claims[0].verdict == "OFF_TOPIC"


def test_missing_required_facts_flagged():
    ans = "You can return eligible physical items within 30 days of delivery."
    required = [
        "Items must be unused and in original packaging.",
        "Refunds are processed within 5 business days.",
    ]
    report = check_answer(POLICY, ans, required_facts=required)
    assert len(report.missing_required_facts) == 2
    assert report.overall_verdict == "PARTIAL"


def test_cli_demo_exits_zero(capsys):
    rc = main(["--demo"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Supported" in out
    assert "Contradicts Reference" in out
    assert "Off-Topic" in out
