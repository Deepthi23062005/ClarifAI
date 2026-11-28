import re
from typing import Iterable


LEXICAL_SENSES = {
    "bank": [
        ("financial institution", "a financial institution"),
        ("river edge", "the land alongside a river"),
    ],
    "duck": [
        ("bird", "a duck as an animal"),
        ("lowering action", "to lower or bend one's head quickly"),
    ],
    "light": [
        ("illumination", "the visible light or illumination"),
        ("weight", "having little weight"),
        ("color", "a pale or bright shade"),
    ],
    "mouse": [
        ("computer device", "a computer pointing device"),
        ("animal", "a small rodent"),
    ],
    "bark": [
        ("tree covering", "the outer covering of a tree"),
        ("dog sound", "the sharp sound made by a dog"),
        ("canine action", "a dog making a loud sound"),
    ],
    "wave": [
        ("gesture", "a hand movement used to greet or signal"),
        ("water movement", "a moving ridge on water"),
        ("signal", "a physical or electronic signal"),
    ],
    "bat": [
        ("sports equipment", "an implement used to hit a ball"),
        ("animal", "a flying mammal"),
    ],
    "bow": [
        ("gesture", "to bend forward as a greeting"),
        ("weapon", "a curved weapon used to shoot arrows"),
    ],
}


def _tokens(text: str) -> list[dict]:
    result = []
    for match in re.finditer(r"\S+", text):
        raw = match.group(0)
        word = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", raw)
        if not word:
            continue
        start = text.find(word, match.start())
        result.append({
            "word": word,
            "start": start,
            "end": start + len(word),
            "pos": "unknown",
            "role": "unknown",
            "possible_meanings": [],
            "contextual_meaning": None,
            "ambiguous": False,
            "confidence": "low",
        })
    return result


def _context_terms(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z][A-Za-z'-]*", text.lower()))


def _is_clear(word: str, terms: set[str]) -> bool:
    if word == "mouse":
        return bool({"computer", "cursor", "laptop", "keyboard"} & terms)
    if word == "duck":
        return bool({"lake", "pond", "swim", "bird", "beautiful", "animal"} & terms)
    if word == "bank":
        return bool({"money", "account", "loan", "atm", "river", "lake", "shore"} & terms)
    if word == "bark":
        return bool({"dog", "puppy", "tree", "wood", "forest"} & terms)
    if word == "bow":
        return bool({"arrow", "ribbon", "greeting", "door"} & terms)
    if word == "bat":
        return bool({"cricket", "baseball", "ball", "cave", "flying"} & terms)
    return False


def _lexical_hits(text: str, tokens: list[dict]) -> list[dict]:
    hits = []
    terms = _context_terms(text)

    for token in tokens:
        word = token["word"].lower()
        senses = LEXICAL_SENSES.get(word)
        if not senses or _is_clear(word, terms):
            continue

        interpretations = [sense[1] for sense in senses]
        hit = {
            "span": token["word"],
            "start": token["start"],
            "end": token["end"],
            "type": "lexical ambiguity",
            "category": "lexical",
            "reason": f"'{token['word']}' has multiple plausible meanings in this sentence.",
            "interpretations": interpretations,
            "confidence": "medium",
            "impact": "medium",
        }
        hits.append(hit)
        token["possible_meanings"] = [sense[1] for sense in senses]
        token["ambiguous"] = True
        token["confidence"] = "medium"
    return hits


def _structural_hits(text: str) -> list[dict]:
    hits = []
    pattern = re.compile(
        r"\b(i|we|you|he|she|they)\b\s+"
        r"(saw|see|watched|watch|heard|hear|noticed|notice|observed|observe)\s+"
        r"(her|him|them)\s+([a-z]+)\b",
        re.I,
    )
    for match in pattern.finditer(text):
        subject = match.group(1)
        verb = match.group(2)
        possessor = match.group(3)
        final_word = match.group(4)
        span = f"{possessor} {final_word}"
        span_start = text.lower().find(span.lower(), match.start())
        hits.append({
            "span": span,
            "start": span_start,
            "end": span_start + len(span),
            "type": "structural/lexical ambiguity",
            "category": "structural",
            "reason": f"'{span}' can be grouped as a possessive phrase or as an action.",
            "interpretations": [
                f"{subject} {verb} the {final_word} belonging to {possessor}.",
                f"{subject} {verb} {possessor} perform the action '{final_word}'.",
            ],
            "confidence": "high",
            "impact": "medium",
        })

    attachment = re.compile(
        r"\b(saw|see|shoot|killed|watch|found)\b.+?\b(with)\s+(a\s+)?[a-z]+\b",
        re.I,
    )
    if attachment.search(text):
        phrase_match = re.search(r"\bwith\s+(?:a\s+)?[a-z]+\b", text, re.I)
        if phrase_match:
            span = phrase_match.group(0)
            start = phrase_match.start()
            hits.append({
                "span": span,
                "start": start,
                "end": start + len(span),
                "type": "attachment ambiguity",
                "category": "attachment",
                "reason": "The phrase can attach to the action or to the object.",
                "interpretations": [
                    f"The phrase '{span}' describes how the action was performed.",
                    f"The phrase '{span}' describes a property of the object.",
                ],
                "confidence": "high",
                "impact": "medium",
            })

    return hits


def _referential_hits(text: str, tokens: list[dict]) -> list[dict]:
    hits = []
    pronouns = {"it", "they", "he", "she", "him", "her", "them", "this", "that"}
    for token in tokens:
        word = token["word"].lower()
        if word not in pronouns:
            continue

        previous_words = [
            t["word"] for t in tokens
            if t["start"] < token["start"] and t["word"].lower() not in pronouns
        ]
        if len(previous_words) >= 2:
            hits.append({
                "span": token["word"],
                "start": token["start"],
                "end": token["end"],
                "type": "referential ambiguity",
                "category": "referential",
                "reason": f"'{token['word']}' may have more than one possible target.",
                "interpretations": [
                    f"'{token['word']}' refers to the nearest plausible earlier person or object.",
                    f"'{token['word']}' refers to a different earlier person or object.",
                ],
                "confidence": "medium",
                "impact": "medium",
            })
            token["ambiguous"] = True
            token["possible_meanings"] = ["first possible referent", "second possible referent"]
    return hits


def _scope_hits(text: str) -> list[dict]:
    hits = []
    patterns = [
        (r"\beveryone\s+didn'?t\b", "The quantifier and negation have two common readings."),
        (r"\bnot\b.+\b(every|all|always|any)\b", "Negation and a quantifier may interact differently."),
    ]
    for pattern, reason in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            hits.append({
                "span": match.group(0),
                "start": match.start(),
                "end": match.end(),
                "type": "scope ambiguity",
                "category": "scope",
                "reason": reason,
                "interpretations": [
                    "The negation applies to the whole quantified statement.",
                    "The negation applies only to a part of the quantified statement.",
                ],
                "confidence": "high",
                "impact": "medium",
            })
    return hits


def _idiom_hits(text: str) -> list[dict]:
    hits = []
    idioms = (
        ("piece of cake", "easy task", "literal piece of cake"),
        ("break the ice", "start a social conversation", "damage or crack ice"),
    )
    lower = text.lower()
    for phrase, figurative, literal in idioms:
        start = lower.find(phrase)
        if start >= 0:
            hits.append({
                "span": text[start:start + len(phrase)],
                "start": start,
                "end": start + len(phrase),
                "type": "idiomatic ambiguity",
                "category": "idiomatic",
                "reason": "The phrase can be read literally or figuratively.",
                "interpretations": [figurative, literal],
                "confidence": "medium",
                "impact": "medium",
            })
    return hits


def analyze_ambiguity(sentence: str, conversation_context: Iterable[str] | None = None) -> dict:
    text = sentence.strip()
    if not text:
        raise ValueError("Sentence is required")

    tokens = _tokens(text)
    hits = []
    hits.extend(_lexical_hits(text, tokens))
    hits.extend(_structural_hits(text))
    hits.extend(_referential_hits(text, tokens))
    hits.extend(_scope_hits(text))
    hits.extend(_idiom_hits(text))

    context_used = bool(conversation_context and any(str(item).strip() for item in conversation_context))
    ambiguous_words = [
        {
            "word": token["word"],
            "start": token["start"],
            "end": token["end"],
            "possible_meanings": token["possible_meanings"],
            "contextual_meaning": token["contextual_meaning"],
            "part_of_speech": token["pos"],
            "grammatical_role": token["role"],
            "ambiguous": token["ambiguous"],
            "confidence": token["confidence"],
        }
        for token in tokens
        if token["ambiguous"] or token["word"].lower() in LEXICAL_SENSES
    ]

    unique_hits = []
    seen = set()
    for hit in hits:
        key = (hit["start"], hit["end"], hit["type"])
        if key not in seen:
            seen.add(key)
            unique_hits.append(hit)

    clarification_required = any(hit["impact"] == "medium" for hit in unique_hits)
    return {
        "original_sentence": text,
        "sentence": text,
        "analysis": unique_hits,
        "ambiguous_words": ambiguous_words,
        "clarification_needed": clarification_required,
        "clarification_required": clarification_required,
        "method": "transparent_local_linguistic_fallback",
        "context_used": context_used,
    }


def resolve_ambiguity(sentence: str, selected_ambiguity: dict, selected_interpretation: str) -> dict:
    original = sentence.strip()
    span = str(selected_ambiguity.get("span", "")).strip()
    category = str(selected_ambiguity.get("category", "")).strip()
    interpretation = selected_interpretation.strip()

    if not original or not interpretation:
        raise ValueError("A sentence and selected interpretation are required")

    if span and category in ("lexical", "idiomatic"):
        start = int(selected_ambiguity.get("start", -1))
        end = int(selected_ambiguity.get("end", -1))
        if start >= 0 and end > start and original[start:end]:
            clarified = original[:start] + selected_interpretation + original[end:]
        else:
            clarified = original.replace(span, selected_interpretation, 1)
    elif span:
        clarified = interpretation if interpretation.endswith((".", "!", "?")) else interpretation + "."
    else:
        clarified = original

    return {
        "original_sentence": original,
        "clarified_sentence": clarified,
        "resolved_ambiguity": {
            "span": span,
            "category": category,
            "selected_interpretation": interpretation,
        },
        "remaining_unresolved_ambiguities": [],
        "method": "user_selected_resolution",
    }
