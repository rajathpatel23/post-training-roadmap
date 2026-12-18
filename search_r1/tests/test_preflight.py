from search_r1.preflight import foundation_report


def test_all_scripted_evidence_paths_complete():
    report = foundation_report()
    assert report["passed"]
    assert len(report["cases"]) == 4
    for row in report["cases"]:
        assert row["actual_doc_ids"] == row["expected_doc_ids"]
        assert row["search_calls"] <= 2
        assert row["trajectory"]["termination_reason"] == "answer"
