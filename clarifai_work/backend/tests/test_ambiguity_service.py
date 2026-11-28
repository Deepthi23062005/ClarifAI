import asyncio

from app import ambiguity_llm, ambiguity_service
from app.ambiguity_llm import ProviderNotConfigured, ProviderRequestFailed


def _fallback(monkeypatch, text):
    async def unavailable(_text, conversation_context=None, allow_external_provider=False):
        raise ProviderNotConfigured()

    monkeypatch.setattr(ambiguity_service, "analyze_with_provider", unavailable)
    monkeypatch.setattr(ambiguity_service, "configured_provider", lambda *_args: None)
    return asyncio.run(ambiguity_service.analyze_meaning(text))


def test_remote_provider_requires_consent_and_auto_prefers_ollama(monkeypatch):
    settings = ambiguity_llm.settings
    monkeypatch.setattr(settings, "ambiguity_provider", "auto")
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_model", "test-model")
    monkeypatch.setattr(settings, "ollama_model", "")
    assert ambiguity_llm.configured_provider(False) is None
    assert ambiguity_llm.configured_provider(True) == "openai-compatible"
    monkeypatch.setattr(settings, "ollama_model", "local-model")
    assert ambiguity_llm.configured_provider(False) == "ollama"
    assert ambiguity_llm.configured_provider(True) == "ollama"


def test_saw_her_duck_has_both_readings(monkeypatch):
    result = _fallback(monkeypatch, "I saw her duck.")
    assert result["is_ambiguous"]
    assert result["ambiguities"][0]["text_span"] == "her duck"
    meanings = [item["meaning"] for item in result["ambiguities"][0]["interpretations"]]
    assert any("belonging to her" in meaning for meaning in meanings)
    assert any("lowered" in meaning for meaning in meanings)


def test_bank_is_context_sensitive(monkeypatch):
    ambiguous = _fallback(monkeypatch, "I went to the bank.")
    clear = _fallback(monkeypatch, "I deposited cash at the bank.")
    assert ambiguous["is_ambiguous"]
    assert not clear["is_ambiguous"]
    assert len(ambiguous["ambiguities"][0]["interpretations"]) == 2


def test_context_resolves_financial_river_and_blood_banks(monkeypatch):
    for sentence, context, expected in (
        ("Shall we go to deposit money at bank?", [], "Financial bank"),
        ("Let's sit beside the river bank.", [], "River bank"),
        ("The hospital needs blood donors for its blood bank.", [], "Blood bank"),
    ):
        async def unavailable(_text, conversation_context=None, allow_external_provider=False):
            raise ProviderNotConfigured()

        monkeypatch.setattr(ambiguity_service, "analyze_with_provider", unavailable)
        monkeypatch.setattr(ambiguity_service, "configured_provider", lambda *_args: None)
        result = asyncio.run(ambiguity_service.analyze_meaning(sentence, conversation_context=context))
        assert result["needs_clarification"] is False
        assert not result["is_ambiguous"]
        assert result["resolved_interpretation"]["label"] == expected


def test_hospital_context_alone_does_not_assume_blood_bank(monkeypatch):
    async def unavailable(_text, conversation_context=None, allow_external_provider=False):
        raise ProviderNotConfigured()

    monkeypatch.setattr(ambiguity_service, "analyze_with_provider", unavailable)
    monkeypatch.setattr(ambiguity_service, "configured_provider", lambda *_args: None)
    result = asyncio.run(ambiguity_service.analyze_meaning(
        "Let's meet at the bank.",
        conversation_context=["Tomorrow I need to visit the hospital."],
    ))
    assert result["needs_clarification"]
    assert result["resolved_interpretation"] is None


def test_contextual_bank_and_bat_prompts(monkeypatch):
    examples = [
        ("Shall we go to bank?", True, None),
        ("Shall we go to deposit money at bank?", False, "Financial bank"),
        ("Let's sit beside the river bank.", False, "River bank"),
        ("The hospital needs blood for its blood bank.", False, "Blood bank"),
        ("I saw a beautiful duck.", False, None),
        ("She deposited money in the bank.", False, "Financial bank"),
        ("He hit the ball with a bat.", False, "Sports equipment"),
        ("A bat flew out of the cave.", False, "Animal"),
    ]
    async def unavailable(_text, conversation_context=None, allow_external_provider=False):
        raise ProviderNotConfigured()

    monkeypatch.setattr(ambiguity_service, "analyze_with_provider", unavailable)
    monkeypatch.setattr(ambiguity_service, "configured_provider", lambda *_args: None)
    for sentence, needs_clarification, resolved_label in examples:
        result = asyncio.run(ambiguity_service.analyze_meaning(sentence))
        assert result["needs_clarification"] is needs_clarification
        if resolved_label:
            assert result["resolved_interpretation"]["label"] == resolved_label


def test_unrelated_financial_context_does_not_force_bank_reading(monkeypatch):
    async def unavailable(_text, conversation_context=None, allow_external_provider=False):
        raise ProviderNotConfigured()

    monkeypatch.setattr(ambiguity_service, "analyze_with_provider", unavailable)
    monkeypatch.setattr(ambiguity_service, "configured_provider", lambda *_args: None)
    result = asyncio.run(ambiguity_service.analyze_meaning(
        "Let's meet at the bank.",
        conversation_context=["I need to check my account balance this afternoon."],
    ))
    assert result["needs_clarification"]
    assert result["resolved_interpretation"] is None
    result = asyncio.run(ambiguity_service.analyze_meaning(
        "I checked my account balance earlier. Let's meet at the bank."
    ))
    assert result["needs_clarification"]
    assert result["resolved_interpretation"] is None


def test_chicken_ready_to_eat_has_two_structures(monkeypatch):
    result = _fallback(monkeypatch, "The chicken is ready to eat.")
    assert result["is_ambiguous"]
    assert len(result["ambiguities"][0]["interpretations"]) == 2


def test_visiting_relatives_has_two_structures(monkeypatch):
    result = _fallback(monkeypatch, "Visiting relatives can be boring.")
    assert result["is_ambiguous"]
    assert len(result["ambiguities"][0]["interpretations"]) == 2


def test_telescope_attachment_has_two_readings(monkeypatch):
    result = _fallback(monkeypatch, "I watched the man with the telescope.")
    assert result["is_ambiguous"]
    assert result["ambiguities"][0]["type"] == "structural"
    assert len(result["ambiguities"][0]["interpretations"]) == 2


def test_bat_is_context_sensitive(monkeypatch):
    ambiguous = _fallback(monkeypatch, "She saw the bat.")
    clear = _fallback(monkeypatch, "She saw the bat fly from the cave.")
    assert ambiguous["is_ambiguous"]
    assert not clear["is_ambiguous"]


def test_apple_sentence_is_clear(monkeypatch):
    result = _fallback(monkeypatch, "I ate an apple.")
    assert not result["is_ambiguous"]
    assert result["ambiguities"] == []


def test_descriptive_flower_sentence_is_clear(monkeypatch):
    result = _fallback(monkeypatch, "The beautiful red flower is blooming.")
    assert not result["is_ambiguous"]


def test_ring_is_context_sensitive(monkeypatch):
    ambiguous = _fallback(monkeypatch, "He gave her a ring.")
    clear = _fallback(monkeypatch, "He gave her a gold ring.")
    assert ambiguous["is_ambiguous"]
    assert len(ambiguous["ambiguities"][0]["interpretations"]) == 2
    assert not clear["is_ambiguous"]


def test_old_men_and_women_has_two_groupings(monkeypatch):
    result = _fallback(monkeypatch, "Old men and women were waiting.")
    assert result["is_ambiguous"]
    assert len(result["ambiguities"][0]["interpretations"]) == 2


def test_long_paragraph_scans_the_complete_text(monkeypatch):
    text = (
        "We had been walking for hours through the old neighborhood. "
        "I saw her duck. Later we sat down and discussed the route home."
    )
    result = _fallback(monkeypatch, text)
    assert result["ambiguities"][0]["text_span"] == "her duck"
    paraphrases = [
        item["paraphrase"]
        for item in result["ambiguities"][0]["interpretations"]
    ]
    assert all("We had been walking for hours" in item for item in paraphrases)
    assert all("Later we sat down" in item for item in paraphrases)


def test_provider_failure_returns_labeled_fallback(monkeypatch):
    async def failed(_text, conversation_context=None, allow_external_provider=False):
        raise ProviderRequestFailed()

    monkeypatch.setattr(ambiguity_service, "analyze_with_provider", failed)
    monkeypatch.setattr(ambiguity_service, "configured_provider", lambda *_args: "ollama")
    result = asyncio.run(ambiguity_service.analyze_meaning("I ate an apple."))
    assert result["analysis_status"] == "fallback"
    assert result["provider"] == "ollama"
    assert not result["is_ambiguous"]


def test_invalid_model_span_falls_back_safely(monkeypatch):
    async def malformed(_text, conversation_context=None, allow_external_provider=False):
        return "openai-compatible", {
            "is_ambiguous": True,
            "needs_clarification": True,
            "overall_explanation": "Malformed span",
            "clarification_question": "Which one?",
            "ambiguities": [{
                "text_span": "not in sentence",
                "type": "lexical",
                "word_or_phrase": "word",
                "interpretations": [
                    {"meaning": "one", "paraphrase": "one"},
                    {"meaning": "two", "paraphrase": "two"},
                ],
                "confidence": 0.9,
            }]
        }

    monkeypatch.setattr(ambiguity_service, "analyze_with_provider", malformed)
    monkeypatch.setattr(ambiguity_service, "configured_provider", lambda *_args: "openai-compatible")
    result = asyncio.run(ambiguity_service.analyze_meaning("I ate an apple."))
    assert result["analysis_status"] == "fallback"
    assert not result["is_ambiguous"]


def test_validated_llm_response_returns_structured_success(monkeypatch):
    async def valid(_text, conversation_context=None, allow_external_provider=False):
        return "ollama", {
            "is_ambiguous": True,
            "needs_clarification": True,
            "resolved_interpretation": None,
            "overall_explanation": "Two reasonable readings are possible.",
            "ambiguities": [{
                "text_span": "her duck",
                "type": "structural",
                "word_or_phrase": "her duck",
                "interpretations": [
                    {"meaning": "A bird belonging to her.", "paraphrase": "I saw her pet duck."},
                    {"meaning": "She lowered her body.", "paraphrase": "I saw her duck down."},
                ],
                "confidence": 0.9,
            }],
            "clarification_question": "Which reading did you intend?",
        }

    monkeypatch.setattr(ambiguity_service, "analyze_with_provider", valid)
    result = asyncio.run(ambiguity_service.analyze_meaning("I saw her duck."))
    assert result["analysis_status"] == "success"
    assert result["provider"] == "ollama"
    assert result["ambiguity_count"] == 1


def test_rewrite_service_validates_and_returns_sentence_diff(monkeypatch):
    async def rewritten(**_kwargs):
        return "ollama", {
            "safe_to_rewrite": True,
            "clarified_sentence": "I saw her duck down.",
            "reason": "The selected action reading is explicit.",
        }

    monkeypatch.setattr(ambiguity_service, "rewrite_with_provider", rewritten)
    monkeypatch.setattr(ambiguity_service, "configured_provider", lambda *_args: "ollama")
    result = asyncio.run(ambiguity_service.rewrite_sentence(
        "I saw her duck.",
        "her duck",
        "She lowered her body.",
    ))
    assert result["success"]
    assert result["clarified_sentence"] == "I saw her duck down."
    assert result["changes"]


def test_rewrite_unavailable_requires_manual_edit(monkeypatch):
    async def unavailable(**_kwargs):
        raise ProviderNotConfigured()

    monkeypatch.setattr(ambiguity_service, "rewrite_with_provider", unavailable)
    monkeypatch.setattr(ambiguity_service, "configured_provider", lambda *_args: None)
    result = asyncio.run(ambiguity_service.rewrite_sentence(
        "I saw her duck.",
        "her duck",
        "She lowered her body.",
    ))
    assert not result["success"]
    assert result["clarified_sentence"] is None
    assert "manually" in result["message"]
