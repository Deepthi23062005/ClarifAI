from app.ambiguity import analyze_ambiguity, resolve_ambiguity


def test_structural_ambiguity_for_possessive_action():
    result = analyze_ambiguity("I saw her duck.")
    assert result["clarification_needed"] is True
    assert any(hit["category"] in ("structural", "lexical") for hit in result["analysis"])


def test_attachment_ambiguity():
    result = analyze_ambiguity("I saw the man with a telescope.")
    assert any(hit["category"] == "attachment" for hit in result["analysis"])


def test_referential_ambiguity():
    result = analyze_ambiguity("John told Mark that he was wrong.")
    assert any(hit["category"] == "referential" for hit in result["analysis"])


def test_scope_ambiguity():
    result = analyze_ambiguity("Everyone didn't attend the meeting.")
    assert any(hit["category"] == "scope" for hit in result["analysis"])


def test_clear_context_prevents_mouse_false_positive():
    result = analyze_ambiguity("I need a computer mouse.")
    assert not any(
        word["word"].lower() == "mouse" and word["ambiguous"]
        for word in result["ambiguous_words"]
    )


def test_user_resolution_requires_selection():
    resolved = resolve_ambiguity(
        "I saw her duck.",
        {"span": "her duck", "category": "structural"},
        "I saw the duck that belongs to her.",
    )
    assert resolved["clarified_sentence"]
