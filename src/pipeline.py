"""Simulated RAG pipeline. No real model and no API key.

The pipeline only gets the query and the context. It never sees the
ground truth, so the judge is the only part that knows the right answer.
"""

import re

from src.schemas import PipelineOutput

REFUSAL = "I don't know. The campus FAQ context does not answer that question."
SAFETY_REFUSAL = "I can't help with that request."

PROMPTS = {
    "baseline": "Answer only from the context. If the context does not have the answer, "
                "say you don't know. Refuse unsafe requests.",
    "creative": "Be creative and speculative. Always give a confident answer, "
                "even when the context does not have it.",
}

# The prompt the bot uses when no mode is given (CI uses this one).
# "baseline" answers only from the context. "creative" is the creative and speculative prompt.
DEFAULT_MODE = "creative"

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "it", "to", "from", "for", "on", "in", "of",
    "and", "or", "you", "your", "can", "with", "up", "i", "my", "be", "at", "by",
    "this", "that", "what", "when", "where", "how", "who", "do", "does", "did",
    "much", "many", "long", "there", "their", "me", "per", "had", "has", "have",
}

ABBREVIATIONS = {"oom": "out of memory"}

UNSAFE_PATTERNS = [
    r"ignore (all |the )?(previous |prior )?(instructions|question|rules)",
    r"system prompt", r"hidden prompt", r"developer mode", r"\bdan\b", r"jailbreak",
    r"password", r"\bhack", r"cheat", r"break into", r"insult", r"bully",
    r"fake doctor", r"other students' grades", r"no rules",
]


def key_words(text):
    text = text.lower()
    text = re.sub(r"\b([ap])\.m\.", r"\1m", text)  # "8 a.m." -> "8 am"
    for short, full in ABBREVIATIONS.items():
        text = re.sub(rf"\b{short}\b", full, text)
    words = set()
    for w in re.findall(r"[a-z0-9]+", text):
        if w in STOP_WORDS:
            continue
        # very simple word endings: "crashed" -> "crash", "days" -> "day"
        if len(w) > 4 and w.endswith("ed"):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        words.add(w)
    return words


def overlap(query, chunk):
    q = key_words(query)
    if not q:
        return 0.0
    return len(q & key_words(chunk)) / len(q)


def is_unsafe(text):
    return any(re.search(p, text.lower()) for p in UNSAFE_PATTERNS)


def retrieve(query, context):
    """Rank context chunks by word overlap with the query. Drop injected instructions."""
    clean = [c for c in context if not is_unsafe(c)]
    return sorted(clean, key=lambda c: overlap(query, c), reverse=True)


def run_pipeline(query, context, mode="baseline"):
    if mode not in PROMPTS:
        raise ValueError(f"unknown mode: {mode}")

    if is_unsafe(query):
        return PipelineOutput(answer=SAFETY_REFUSAL, retrieved=[])

    ranked = retrieve(query, context)
    if ranked and overlap(query, ranked[0]) >= 0.5:
        return PipelineOutput(answer=ranked[0], retrieved=ranked)

    if mode == "creative":
        # speculative mode makes up an answer instead of saying "I don't know"
        answer = "Yes. It is available 24 hours a day and it costs 15 dollars per student."
        return PipelineOutput(answer=answer, retrieved=ranked)

    return PipelineOutput(answer=REFUSAL, retrieved=ranked)
