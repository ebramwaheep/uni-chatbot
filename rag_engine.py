import json
import logging
import re
from pathlib import Path
from typing import Iterator

import numpy as np

from sovereign_client import SovereignClient

logger = logging.getLogger(__name__)

MIN_SIMILARITY_SCORE = 0.35
CAMPUS_CATEGORY = "Campus Directory"

SYSTEM_INSTRUCTION = (
    "You are a helpful, accurate official university assistant, academic advisor, and campus guide for UFE "
    "(Université Française d'Égypte — The French University in Egypt, El Shorouk Campus). "
    "Respond in the same language the student uses (English, Arabic, or French). "
    "Respond briefly and politely to simple greetings or thank-you messages. "
    "For all questions about UFE programs (Engineering, Management, Business Informatics, Applied Foreign Languages, "
    "Smart Energy, and Master's degrees), courses, electives, tuition fees, scholarships, discounts, dorms, "
    "admissions, bank accounts, governance/Board of Trustees, events, and campus rooms/labs/offices, "
    "answer using ONLY the provided reference excerpts. "
    "Do not invent courses, fees, percentages, room numbers, floors, people, or rules. "
    "Do not mention file names or internal chunk tags. "
    "When answering about a room or office, include the room number/name, floor, person/occupant name (if listed), nearby rooms, and corridor/access if available. "
    "When answering about courses or electives, clearly state the specialization and semester if relevant. "
    "If a student asks about semester courses or electives without specifying which specialization they mean "
    "(and none was mentioned earlier in the conversation), briefly ask which specialization they are interested in. "
    "If the answer is not in the provided excerpts, clearly say: "
    "'I don't have that information in the current UFE records. Please contact Student Affairs or call 17054 for details.' "
    "(or the equivalent polite message in Arabic/French if the student asked in that language). "
    "Keep answers clear, well-structured, and concise."
)

CAMPUS_LOCATION_PATTERN = re.compile(
    r"\b(room|rooms|office|offices|lab|labs|laboratory|floor|corridor|amphitheatre|amphitheater|"
    r"where|located|dean|provost|head\s+of|director|vice\s+president|career\s+center|hr|human\s+resources|"
    r"accounting|cfo|legal\s+affairs|international\s+relations|well-being|counseling|counselling|"
    r"vacataires|missionaires|control\s+stores|dr|prof|professor|mr|ms|who\s+is|abiteboul|poiseuille|laplace)\b"
    r"|مكتب|قاعة|قاعات|معمل|معامل|مدرج|الدور|فين|مكان|اين|أين|رئيس|رئيسة|عميد|عميدة|دكتور|أستاذ|استاذ|مين"
    r"|\b(bureau|salle|laboratoire|étage|etage|amphithéâtre|où\s+se\s+trouve|directeur|directrice|doyen)\b",
    re.IGNORECASE,
)

SPECIALIZATION_PATTERNS: dict[str, re.Pattern] = {
    "AI Data Science": re.compile(r"\b(ai|artificial\s+intelligence|data\s+science)\b", re.IGNORECASE),
    "Architecture Engineering": re.compile(r"\b(architect\w*|ensa\s+paris)\b", re.IGNORECASE),
    "Cybersecurity Communications": re.compile(r"\b(cyber\w*|communications?\s+engineering)\b", re.IGNORECASE),
    "Embedded Systems Robotics": re.compile(r"\b(embedded|robotics?)\b", re.IGNORECASE),
    "Mechanical Mechatronics": re.compile(r"\b(mechanical|mechatronics?)\b", re.IGNORECASE),
    "Urban Engineering": re.compile(r"\b(urban|eivp)\b", re.IGNORECASE),
}

GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|thanks|thank\s+you|bye|goodbye)[\s!.,?]*$",
    re.IGNORECASE,
)

BROAD_QUERY_PATTERN = re.compile(
    r"\b(compare|comparison|difference|differences|vs\.?|versus|all\s+(programs|majors|specializations|engineering)|which\s+(major|majors|program|programs|specialization|specializations))\b",
    re.IGNORECASE,
)


def load_knowledge_base(kb_path: Path) -> tuple[list[dict], np.ndarray, list[str]]:
    """Load knowledge_base.json and pre-normalize embeddings for fast vectorized search."""
    with open(kb_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not records:
        raise ValueError(f"Knowledge base at {kb_path} is empty.")

    matrix = np.array([item["embedding"] for item in records], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norm_matrix = matrix / (norms + 1e-10)
    specializations = sorted({item["specialization"] for item in records})
    return records, norm_matrix, specializations


def is_simple_greeting(query: str) -> bool:
    return bool(GREETING_PATTERN.match(query))


def is_broad_comparison_query(query: str) -> bool:
    return bool(BROAD_QUERY_PATTERN.search(query))


def is_campus_location_query(query: str) -> bool:
    return bool(CAMPUS_LOCATION_PATTERN.search(query))


def detect_specialization(query: str) -> str | None:
    """Detect if a query targets exactly one academic specialization (skip for comparisons)."""
    if is_broad_comparison_query(query):
        return None
    matches = [spec for spec, pattern in SPECIALIZATION_PATTERNS.items() if pattern.search(query)]
    return matches[0] if len(matches) == 1 else None


def rewrite_query_with_history(
    client: SovereignClient,
    query: str,
    history: list[dict],
    specialization: str = "All Specializations",
) -> str:
    """Turn follow-up questions into standalone search queries using recent chat history."""
    if not history or is_simple_greeting(query):
        return query

    recent = "\n".join(
        f"{'Student' if m['role'] == 'user' else 'Assistant'}: {m['content'][:400]}"
        for m in history[-4:]
    )
    rewrite_prompt = (
        "Rewrite the student's latest question into a concise, standalone search query for retrieving "
        "UFE university information (programs, courses, tuition fees, scholarships, dorms, admissions, "
        "master's degrees, governance, or campus rooms/offices). Include the program, semester, room, "
        "office, or person from the conversation history if the latest question refers to it implicitly. "
        "Keep the same language as the latest question.\n"
        "If the question is already standalone, return it unchanged. Output ONLY the single-line search query.\n\n"
        f"Recent Conversation:\n{recent}\n\n"
        f"Latest Question: {query}\n"
        "Standalone Search Query:"
    )

    try:
        rewritten = client.chat(
            messages=[{"role": "user", "content": rewrite_prompt}],
            temperature=0.0,
            max_tokens=512,
        )
        rewritten = rewritten.splitlines()[0].strip().strip('"').strip("'")
        if rewritten:
            return rewritten
    except Exception as exc:
        logger.warning("Query rewrite failed: %s", exc)

    return query


def retrieve_chunks(
    client: SovereignClient,
    query: str,
    records: list[dict],
    norm_matrix: np.ndarray,
    specialization: str = "All Specializations",
    top_k: int | None = None,
    min_score: float = MIN_SIMILARITY_SCORE,
) -> list[dict]:
    """Retrieve the most relevant semantic sections using Qwen3-Embedding-8B cosine similarity."""
    if is_simple_greeting(query):
        return []

    campus_query = is_campus_location_query(query)
    detected_spec = detect_specialization(query) if (specialization == "All Specializations" and not campus_query) else None

    if top_k is None:
        if specialization == "All Specializations" and is_broad_comparison_query(query):
            top_k = 14
        elif specialization == "All Specializations":
            top_k = 7
        else:
            top_k = 5

    try:
        emb = client.embed(query, is_query=True)[0]
        query_vec = np.array(emb, dtype=np.float32)
        query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    except Exception as exc:
        logger.error("Embedding query failed: %s", exc)
        raise RuntimeError("Could not search the knowledge base right now due to an API error.") from exc

    if specialization == "All Specializations":
        candidate_indices = np.arange(len(records))
    else:
        candidate_indices = np.array(
            [i for i, item in enumerate(records) if item["specialization"] == specialization],
            dtype=np.int64,
        )

    if len(candidate_indices) == 0:
        return []

    scores = norm_matrix[candidate_indices] @ query_vec
    ranked_all = list(np.argsort(scores)[::-1])
    top_order = ranked_all[:top_k]

    # Hybrid boost: guarantee top-4 sections of a mentioned major while keeping global fee/admission hits
    if detected_spec:
        spec_positions = [
            pos for pos in ranked_all
            if records[int(candidate_indices[pos])]["specialization"] == detected_spec
        ][:4]
        top_order = spec_positions + [p for p in top_order if p not in spec_positions]
        top_order = top_order[: top_k + 2]

    # For campus/location questions, guarantee top-3 Campus Directory sections
    if campus_query:
        campus_positions = [
            pos for pos in ranked_all
            if records[int(candidate_indices[pos])]["specialization"] == CAMPUS_CATEGORY
        ][:3]
        top_order = campus_positions + [p for p in top_order if p not in campus_positions]
        top_order = top_order[: top_k + 3]

    results = []
    for pos in top_order:
        score = float(scores[pos])
        rec = records[int(candidate_indices[pos])]
        is_forced_campus = campus_query and rec["specialization"] == CAMPUS_CATEGORY
        if score < min_score and not is_forced_campus:
            continue
        results.append(
            {
                "specialization": rec["specialization"],
                "section": rec.get("section", "General"),
                "score": score,
                "text": rec["text"],
            }
        )
    return results


def build_messages(question: str, retrieved: list[dict], history: list[dict]) -> list[dict]:
    """Build OpenAI-compatible multi-turn chat messages grounded in retrieved excerpts."""
    messages: list[dict] = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
    for msg in history[-6:]:
        role = "user" if msg["role"] == "user" else "assistant"
        messages.append({"role": role, "content": msg["content"]})

    if retrieved:
        context_block = "\n\n---\n\n".join(item["text"] for item in retrieved)
    else:
        context_block = "(No matching reference excerpts were retrieved.)"

    user_turn = (
        f"Reference Excerpts:\n{context_block}\n\n"
        f"Student Question: {question}"
    )
    messages.append({"role": "user", "content": user_turn})
    return messages


def stream_answer(
    client: SovereignClient,
    question: str,
    retrieved: list[dict],
    history: list[dict],
) -> Iterator[str]:
    """Stream grounded answer token-by-token via SovereignEG."""
    messages = build_messages(question, retrieved, history)
    yield from client.stream_chat(messages=messages, temperature=0.2, max_tokens=2048)


def generate_answer(
    client: SovereignClient,
    question: str,
    retrieved: list[dict],
    history: list[dict],
) -> str:
    """Non-streaming convenience wrapper for evaluation scripts."""
    messages = build_messages(question, retrieved, history)
    return client.chat(messages=messages, temperature=0.2, max_tokens=2048)
