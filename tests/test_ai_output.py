"""The shared AI-output parser: AI results are checked against a schema, and anything not from the AI says so."""
import json

from src.ai.output import (
    HiringReport,
    MockInterviewSummary,
    answer_evaluation,
    evaluation_or_heuristic,
    parse_json_object,
    parse_model,
)


def test_parse_json_object_accepts_fences_and_surrounding_text():
    assert parse_json_object('```json\n{"score": 7}\n```', "t") == {"score": 7}
    assert parse_json_object('Here you go: {"score": 7} hope it helps', "t") == {"score": 7}
    assert parse_json_object({"score": 7}, "t") == {"score": 7}
    assert parse_json_object("no json here", "t") is None
    assert parse_json_object("", "t") is None


def test_answer_evaluation_validates_and_accepts_old_field_names():
    parsed = answer_evaluation(json.dumps({"overall_score": 8, "strengths": ["clear"], "weaknesses": ["brief"]}), "APIs")
    assert parsed["score"] == 8 and parsed["source"] == "ai"
    assert parsed["what_went_well"] == ["clear"]
    assert answer_evaluation('{"score": 14}', "APIs") is None
    assert answer_evaluation('{"feedback": "nice"}', "APIs") is None


def test_unusable_evaluation_is_labelled_heuristic_with_no_invented_feedback():
    result = evaluation_or_heuristic("not json", "I designed the API and wrote tests for it.", ["python"], "APIs")
    assert result["source"] == "heuristic"
    assert 0 <= result["score"] <= 10
    assert result["what_went_well"] == [] and result["what_was_missing"] == []


def test_hiring_report_rejects_missing_or_out_of_range_scores():
    good = {
        "competency_scores": {k: 7 for k in ("technicalDepth", "problemSolving", "communication", "leadership",
                                             "systemDesign", "confidence", "domainKnowledge")},
        "job_fit_report": {"jobFit": 70, "strengths": "Python", "riskLevel": "Low"},
        "communication_metrics": {k: 7 for k in ("clarity", "vocabulary", "confidence", "conciseness",
                                                 "communicationEffectiveness")},
        "behavioral_report": {"categories": {"Behavioral": 7}},
    }
    report = parse_model(json.dumps(good), HiringReport, "t")
    assert report is not None and report.job_fit_report.strengths == ["Python"]
    assert parse_model(json.dumps({**good, "job_fit_report": {"jobFit": 170}}), HiringReport, "t") is None
    missing = {key: value for key, value in good.items() if key != "competency_scores"}
    assert parse_model(json.dumps(missing), HiringReport, "t") is None


def test_mock_summary_needs_an_assessment():
    assert parse_model('{"overall_assessment": ""}', MockInterviewSummary, "t") is None
    summary = parse_model('{"overall_assessment": "Solid", "key_strengths": "clear answers"}', MockInterviewSummary, "t")
    assert summary.key_strengths == ["clear answers"]
