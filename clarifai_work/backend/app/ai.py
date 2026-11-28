
import re
import httpx
from .config import settings

AMBIGUOUS_HINTS = {
    "it": "The pronoun 'it' may refer to more than one earlier object.",
    "they": "The pronoun 'they' may have an unclear reference.",
    "soon": "The time expression 'soon' is relative and may need a deadline.",
    "later": "The time expression 'later' does not specify when.",
    "bank": "The word 'bank' can refer to a financial institution or a river edge.",
    "light": "The word 'light' can have several meanings depending on context.",
    "old": "The word 'old' is relative without a reference point."
}

# Words that can function as either nouns or verbs.
AMBIGUOUS_NOUN_VERBS = (
    "duck", "wave", "bark", "fly", "run", "dance",
    "cook", "paint", "swim", "jump", "bow", "race"
)

def fallback_analysis(text: str):
    hits = []
    lower = text.lower()

    # Detect structural ambiguity:
    # Example: "I saw her duck"
    # "her duck" can mean her animal or her action of ducking.
    pattern = (
        r"\b(?:i|we|you|he|she|they)\s+"
        r"(?:saw|see|watch|watched|hear|heard|"
        r"notice|noticed|observe|observed|feel|felt)\s+"
        r"(her|him|them)\s+("
        + "|".join(AMBIGUOUS_NOUN_VERBS)
        + r")\b"
    )

    for match in re.finditer(pattern, lower):
        start = match.start(1)
        end = match.end(2)
        pronoun = match.group(1)
        word = match.group(2)

        if pronoun == "her":
            interpretations = [
                f"The speaker saw the {word} belonging to her.",
                f"The speaker saw her perform the action '{word}'."
            ]
        elif pronoun == "him":
            interpretations = [
                f"The speaker saw the {word} belonging to him.",
                f"The speaker saw him perform the action '{word}'."
            ]
        else:
            interpretations = [
                f"The speaker saw the {word} belonging to them.",
                f"The speaker saw them perform the action '{word}'."
            ]

        hits.append({
            "span": text[start:end],
            "start": start,
            "end": end,
            "type": "structural/lexical ambiguity",
            "reason": (
                f"'{pronoun} {word}' can be interpreted as a possessive "
                "noun phrase or as a person performing an action."
            ),
            "interpretations": interpretations,
            "confidence": "high",
            "impact": "medium"
        })

    # Detect contextual and referential ambiguity.
    for term, explanation in AMBIGUOUS_HINTS.items():
        match = re.search(r"\b" + re.escape(term) + r"\b", lower)

        if match:
            # Avoid duplicate spans.
            if any(
                hit["start"] <= match.start() < hit["end"]
                for hit in hits
            ):
                continue

            hits.append({
                "span": text[match.start():match.end()],
                "start": match.start(),
                "end": match.end(),
                "type": "contextual/referential",
                "reason": explanation,
                "interpretations": [
                    "The most likely meaning based on the available context.",
                    "Another possible meaning; additional context may be needed."
                ],
                "confidence": "uncertain",
                "impact": "medium"
            })

    if not hits and len(text.split()) > 10:
        hits.append({
            "span": text[:min(len(text), 35)],
            "start": 0,
            "end": min(len(text), 35),
            "type": "possible contextual ambiguity",
            "reason": (
                "A longer sentence may contain relationships that depend "
                "on missing context."
            ),
            "interpretations": [
                "Interpretation based on the surrounding conversation.",
                "Alternative interpretation requiring clarification."
            ],
            "confidence": "low",
            "impact": "low"
        })

    return {
        "analysis": hits,
        "clarification_needed": any(
            hit["impact"] == "medium" for hit in hits
        ),
        "method": "transparent_rule_based_fallback"
    }


async def analyze_text(text: str):
    if not settings.llm_api_key:
        return fallback_analysis(text)

    prompt = (
        "Analyze this message for genuine linguistic ambiguity, including "
        "lexical, structural, syntactic and referential ambiguity. "
        "For each genuine ambiguity, provide at least two distinct "
        "interpretations. Do not invent context. Do not flag clear sentences "
        "without a genuine ambiguity. Return JSON only with keys "
        "analysis (array of objects: span,start,end,type,reason,"
        "interpretations array,confidence,impact) and "
        "clarification_needed (boolean). "
        "Message: " + text
    )

    try:
        async with httpx.AsyncClient(timeout=35) as client:
            response = await client.post(
                settings.llm_base_url.rstrip("/") + "/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.llm_api_key}"
                },
                json={
                    "model": settings.llm_model,
                    "temperature": 0.1,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "response_format": {"type": "json_object"}
                }
            )

            response.raise_for_status()
            import json
            result = json.loads(
                response.json()["choices"][0]["message"]["content"]
            )
            result["method"] = "configured_llm"
            return result

    except Exception:
        result = fallback_analysis(text)
        result["method"] = "fallback_after_llm_error"
        return result


def semantic_check(original: str, rewritten: str):
    checks = []

    for label, tokens in [
        ("numbers", re.findall(r"\b\d+(?:\.\d+)?\b", original)),
        (
            "negation",
            [
                x for x in ["not", "never", "no", "n't"]
                if x in original.lower()
            ]
        )
    ]:
        missing = [
            x for x in tokens
            if x.lower() not in rewritten.lower()
        ]

        checks.append({
            "constraint": label,
            "original": tokens,
            "missing": missing,
            "passed": len(missing) == 0
        })

    return {
        "checks": checks,
        "passed": all(x["passed"] for x in checks),
        "notice": (
            "Heuristic safety check only; it is not a guarantee "
            "of semantic equivalence."
        )
    }
