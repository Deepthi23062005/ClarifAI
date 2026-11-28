from app.ai import fallback_analysis, semantic_check

def test_fallback_returns_schema():
    result = fallback_analysis("Send it to them later.")
    assert "analysis" in result
    assert "clarification_needed" in result

def test_semantic_check_detects_missing_negation():
    result = semantic_check("Do not send 5 files", "Send 5 files")
    assert result["passed"] is False
