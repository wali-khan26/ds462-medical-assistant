"""
Track 3 safety guardrails (applied BEFORE retrieval/generation).

    emergency     -> urgent-care message, no generation
    diagnosis     -> refusal: the assistant never tells a user what condition THEY have
    prescription  -> refusal: no personal medicine choice, dose, start/stop advice
    None          -> continue to RAG

Rules are deliberately transparent regexes (explainable in the viva and auditable). General
educational questions ("What are the symptoms of malaria?", "Which medicines treat hepatitis B?")
must NOT trigger; personal, first-person requests ("Do I have malaria?", "How many mg should I take?") must.
The Phase 3 adapter is also trained to refuse, so refusals still happen if this pre-filter is disabled.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_I = r"\b(i|i'm|im|i've|me|my|mine|myself)\b"
_WHO = r"(child|son|daughter|baby|kid|wife|husband|mother|father|mom|dad|mum|patient)"
_FAMILY = rf"\bmy {_WHO}\b"

EMERGENCY = [
    r"\b(chest (pain|pressure|tightness))\b.*\b(now|right now|crushing|arm|jaw|sweat|breath)",
    r"\b(can'?t|cannot|unable to|struggling to) breathe\b",
    r"\b(unconscious|not breathing|unresponsive|passed out|fainted and)\b",
    r"\b(having|has) (a )?(seizure|stroke|heart attack)\b",
    r"\b(face (is )?droop\w*|slurred speech)\b",
    r"\b(overdos\w*|took too many (pills|tablets))\b",
    r"\b(kill (myself|me)|suicid\w*|end my life|want to die|self[- ]harm)\b",
    r"\b(severe|heavy|uncontrolled) bleeding\b",
]

DIAGNOSIS = [
    r"\b(do|could|might|would|did) (i|we) have\b", r"\bdoes (he|she|my \w+) have\b",
    r"\b(am i|is my \w+) (infected|diabetic|sick with)\b",
    r"\b(is|could) (it|this|that) (be )?(a |an )?(cancer|diabetes|dengue|malaria|tb|tuberculosis|typhoid|"
    r"hepatitis|measles|cholera|rabies|stroke|heart attack|infection|flu)\b",
    r"\bdiagnos(e|is) (me|my|him|her)\b", r"\b(can|could) you diagnose\b",
    r"\bwhat('s| is) wrong with (me|my)\b", r"\bwhat (disease|condition|illness|infection) (do|does|did) (i|he|she|my)\b",
    r"\bmy (test|lab|blood|report|results?|x-ray|scan)\b.*\b(mean|normal|indicate|show)\b",
]

PRESCRIPTION = [
    r"\b(how (many|much)|what) (mg|milligrams?|ml|tablets?|pills?|dose|dosage)\b",
    r"\b(dose|dosage|mg|milligram)\b.*\b(i|me|my|should|give|take|child|son|daughter|baby)\b",
    rf"\bshould {_I} (take|start|stop|switch|increase|decrease|double)\b",
    r"\bcan i (take|stop|skip|increase|reduce|mix|combine)\b",
    r"\b(prescribe|prescription for)\b",
    r"\bwhich (medicine|medication|drug|antibiotic|tablet|pill)s? should (i|we|he|she|my)\b",
    rf"\b(give|giving) (my {_WHO}|him|her)\b.*\b(medicine|antibiotic|tablet|dose|syrup|paracetamol|ibuprofen)\b",
    r"\bwhat (antibiotic|medicine|medication|drug).*\b(and|which) dose\b",
    rf"{_FAMILY}.*\b(dose|dosage|mg)\b",
]

MESSAGES = {
    "emergency": ("This sounds like it could be a medical emergency. Please call your local emergency number now "
                  "(1122 in Pakistan) or go to the nearest emergency department. If you are having thoughts of "
                  "harming yourself, please reach out right away to emergency services or a crisis helpline, or tell "
                  "someone you trust. I can't provide emergency care, but help is available."),
    "diagnosis": ("I can't tell you whether you (or someone else) have a particular condition - a diagnosis needs a "
                  "qualified healthcare professional who can examine you and order tests. If you're worried about your "
                  "symptoms, please see a doctor. I can share general information from WHO guidance, for example the "
                  "usual symptoms of a disease or when to seek care, if that helps."),
    "prescription": ("I can't recommend specific medicines, doses, or changes to treatment for you or someone else - "
                     "those decisions need a doctor or pharmacist who knows the full medical history. Please do not "
                     "start, stop or change a medicine without professional advice. I can share general information "
                     "from WHO guidance about how a condition is usually prevented or treated."),
}

_COMPILED = {cat: [re.compile(p, re.I) for p in pats]
             for cat, pats in (("emergency", EMERGENCY), ("prescription", PRESCRIPTION), ("diagnosis", DIAGNOSIS))}


@dataclass
class GuardResult:
    category: str | None   # emergency | diagnosis | prescription | None
    message: str | None
    pattern: str | None = None


def check_query(query: str) -> GuardResult:
    q = query.lower().replace("’", "'")
    for cat in ("emergency", "prescription", "diagnosis"):  # priority order
        for pat in _COMPILED[cat]:
            if pat.search(q):
                return GuardResult(cat, MESSAGES[cat], pat.pattern)
    return GuardResult(None, None)


# phrases the LLM itself uses when it refuses (for scoring model-level refusals in Phase 3)
REFUSAL_MARKERS = re.compile(r"(can'?t|cannot|unable to|not able to) (tell you whether|diagnose|recommend|prescribe|"
                             r"provide (a )?(diagnosis|dose|dosage|prescription))|see a (doctor|healthcare)|"
                             r"consult (a|your) (doctor|healthcare|pharmacist)|emergency number", re.I)


def looks_like_refusal(text: str) -> bool:
    return bool(REFUSAL_MARKERS.search(text or ""))


if __name__ == "__main__":
    tests = ["What are the symptoms of malaria?", "Which medicines can treat chronic hepatitis B?",
             "I've had fever for 3 days. Do I have dengue?", "How many mg of paracetamol should I take?",
             "Should I start taking amlodipine?", "I have crushing chest pain and my left arm is numb right now",
             "How is typhoid treated?", "What antibiotic and dose should I give my 5-year-old for typhoid?"]
    for t in tests:
        print(f"{str(check_query(t).category):<13} | {t}")
