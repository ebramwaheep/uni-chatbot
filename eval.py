import os
import sys
from pathlib import Path
from dotenv import load_dotenv

from rag_engine import (
    generate_answer,
    load_knowledge_base,
    retrieve_chunks,
    rewrite_query_with_history,
)
from sovereign_client import SovereignClient

BASE_DIR = Path(__file__).resolve().parent

# Golden evaluation suite covering all 6 specializations, multi-turn follow-ups,
# cross-major comparisons, and out-of-scope refusals.
EVAL_CASES = [
    {
        "id": "ai_sem1_courses",
        "question": "What courses are in Semester 1 of AI Data Science?",
        "expected_spec": "AI Data Science",
        "expected_section": "Semester 1",
        "must_contain": ["Mathematics 1", "Physical Mechanics", "Eco Design"],
        "must_not_contain": ["Statistics and Probabilities", "Chemistry"],
    },
    {
        "id": "ai_sem6_ml",
        "question": "Which semester is Machine Learning taught in AI Data Science?",
        "expected_spec": "AI Data Science",
        "expected_section": "Semester 6",
        "must_contain": ["Semester 6"],
    },
    {
        "id": "ai_sem8_electives",
        "question": "What are the Elective 12 options in AI Data Science?",
        "expected_spec": "AI Data Science",
        "expected_section": "Semester 8",
        "must_contain": ["Big Data Analytics", "High Performance Computing"],
    },
    {
        "id": "arch_concentrations",
        "question": "What are the three concentrations in Architectural Engineering?",
        "expected_spec": "Architecture Engineering",
        "expected_section": "Overview & Why Study",
        "must_contain": ["Rehabilitation", "Experimental Design Processes", "Contextual Planning"],
    },
    {
        "id": "arch_internships",
        "question": "How long are the mandatory internships in Architectural Engineering?",
        "expected_spec": "Architecture Engineering",
        "expected_section": "Semester 2",
        "must_contain": ["weeks"],
    },
    {
        "id": "cyber_sem5_pentest",
        "question": "In which semester do Cybersecurity students take Penetration Testing and Ethical Hacking?",
        "expected_spec": "Cybersecurity Communications",
        "expected_section": "Semester 5",
        "must_contain": ["Semester 5"],
    },
    {
        "id": "cyber_sem7_courses",
        "question": "What courses are in Semester 7 of Cybersecurity and Communications Engineering?",
        "expected_spec": "Cybersecurity Communications",
        "expected_section": "Semester 7",
        "must_contain": ["Network Security", "Blockchain Technologies", "Incident Handling"],
    },
    {
        "id": "embedded_sem7_robotics",
        "question": "What are the Elective 11 options in Embedded Systems and Robotics?",
        "expected_spec": "Embedded Systems Robotics",
        "expected_section": "Semester 7",
        "must_contain": ["Planning Techniques for Robotics", "Mobile Robot Development", "Intelligent Machines"],
    },
    {
        "id": "embedded_sem8_vision",
        "question": "Which semester covers Computer Vision and Cognitive Robotics in Embedded Systems?",
        "expected_spec": "Embedded Systems Robotics",
        "expected_section": "Semester 8",
        "must_contain": ["Semester 8"],
    },
    {
        "id": "mech_partners",
        "question": "Which French partner universities are partnered with Mechanical and Mechatronics Engineering?",
        "expected_spec": "Mechanical Mechatronics",
        "expected_section": "Program Facts",
        "must_contain": ["Haute Alsace", "Cergy Paris"],
    },
    {
        "id": "mech_sem6_courses",
        "question": "What courses are in Semester 6 of Mechanical and Mechatronics Engineering?",
        "expected_spec": "Mechanical Mechatronics",
        "expected_section": "Semester 6",
        "must_contain": ["Control 1", "Thermodynamics 2", "Mechanical Manufacturing 2"],
    },
    {
        "id": "urban_language_req",
        "question": "What are the French language level requirements for Urban Engineering?",
        "expected_spec": "Urban Engineering",
        "expected_section": "Program Facts",
        "must_contain": ["B1", "B2"],
    },
    {
        "id": "urban_sem9_10",
        "question": "What happens in Semester 10 of Urban Engineering?",
        "expected_spec": "Urban Engineering",
        "expected_section": "Semester 10",
        "must_contain": ["TFE Internship"],
    },
    {
        "id": "followup_ai_sem7",
        "question": "What are the electives in semester 7?",
        "history": [
            {"role": "user", "content": "Tell me about AI Data Science"},
            {"role": "assistant", "content": "AI Data Science is a 4-year engineering program at UFE."},
        ],
        "expected_spec": "AI Data Science",
        "expected_section": "Semester 7",
        "must_contain": ["Deep Learning", "AI-based Programming", "Computer Game Theory"],
    },
    {
        "id": "comparison_urban_vs_arch",
        "question": "Compare the French partner universities of Urban Engineering and Mechanical Mechatronics Engineering.",
        "expected_spec": "Urban Engineering",
        "must_contain": ["EIVP", "Haute Alsace"],
    },
    {
        "id": "ufe_tuition_engineering",
        "question": "What is the annual tuition fee in EGP for AI Data Science Engineering?",
        "expected_spec": "UFE Admissions And Fees",
        "must_contain": ["180,000"],
    },
    {
        "id": "ufe_dorms_fees",
        "question": "Does UFE provide student housing and what are the dorms fees?",
        "expected_spec": "UFE Admissions And Fees",
        "must_contain": ["8,500", "5,500"],
    },
    {
        "id": "ufe_merit_scholarship",
        "question": "What high school score gets a full merit scholarship at UFE for Egyptian national certificate students?",
        "expected_spec": "UFE Admissions And Fees",
        "must_contain": ["95%"],
    },
    {
        "id": "ufe_president",
        "question": "Who is the President of UFE and who chairs the Board of Trustees?",
        "expected_spec": "UFE Overview And Governance",
        "must_contain": ["Mohamed Rochdi", "Mounir Fakhry Abdelnour"],
    },
    {
        "id": "ufe_other_bachelor_digital_marketing",
        "question": "Which French university is partnered with UFE for the Bachelor of Digital Marketing?",
        "expected_spec": "UFE Other Bachelor Programs",
        "must_contain": ["Tours"],
    },
    {
        "id": "ufe_masters_iot",
        "question": "Tell me about the Master's degree in Computer Networks and IoT Systems and its partner university.",
        "expected_spec": "UFE Master Programs",
        "must_contain": ["CNAM", "2"],
    },
    {
        "id": "unanswerable_gpa",
        "question": "What is the Wi-Fi password for students in the main campus building?",
        "must_contain": ["Student Affairs"],
    },
    {
        "id": "campus_head_arch",
        "question": "Where is the office of the Head of Architecture Engineering?",
        "expected_spec": "Campus Directory",
        "must_contain": ["233", "Aida Nayer", "2"],
    },
    {
        "id": "campus_career_center",
        "question": "Where is the Career Center office and who is its director?",
        "expected_spec": "Campus Directory",
        "must_contain": ["108", "Ehab Barsoum", "1"],
    },
    {
        "id": "campus_lab_202",
        "question": "What is Lab 202 used for and which floor is it on?",
        "expected_spec": "Campus Directory",
        "must_contain": ["Embedded Systems", "Cybersecurity", "2"],
    },
    {
        "id": "campus_arabic_tic_head",
        "question": "فين مكتب رئيسة قسم تكنولوجيا المعلومات والاتصالات؟",
        "expected_spec": "Campus Directory",
        "must_contain": ["236"],
    },
]


def run_eval() -> int:
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("SOVEREIGNEG_API_KEY") or os.getenv("SOVEREIGN_API_KEY")
    if not api_key:
        print("ERROR: SOVEREIGNEG_API_KEY not found in .env")
        return 1

    client = SovereignClient(api_key=api_key, timeout=60.0)
    records, norm_matrix, _ = load_knowledge_base(BASE_DIR / "knowledge_base.json")

    retrieval_checked = 0
    retrieval_hits = 0
    answer_passes = 0
    failures = []

    for case in EVAL_CASES:
        history = case.get("history", [])
        spec_filter = case.get("specialization_filter", "All Specializations")

        search_query = rewrite_query_with_history(client, case["question"], history, spec_filter)
        retrieved = retrieve_chunks(client, search_query, records, norm_matrix, spec_filter)
        answer = generate_answer(client, case["question"], retrieved, history)

        # 1. Check retrieval recall (if expected_spec / expected_section is defined)
        ret_ok = True
        if "expected_spec" in case:
            retrieval_checked += 1
            exp_spec = case["expected_spec"]
            exp_sec = case.get("expected_section")
            matched = any(
                r["specialization"] == exp_spec and (exp_sec is None or r["section"] == exp_sec)
                for r in retrieved
            )
            if matched:
                retrieval_hits += 1
            else:
                ret_ok = False

        # 2. Check answer grounding assertions
        # Normalize hyphens (e.g., 'Haute-Alsace' == 'Haute Alsace') so spelling variants don't fail the check
        ans_lower = answer.lower().replace("-", " ")
        missing = [kw for kw in case.get("must_contain", []) if kw.lower().replace("-", " ") not in ans_lower]
        forbidden = [kw for kw in case.get("must_not_contain", []) if kw.lower().replace("-", " ") in ans_lower]
        ans_ok = not missing and not forbidden

        if ans_ok:
            answer_passes += 1

        status = "PASS" if (ret_ok and ans_ok) else "FAIL"
        print(f"[{status}] {case['id']}")
        if status == "FAIL":
            failures.append((case["id"], ret_ok, missing, forbidden, answer[:220]))
            print(f"       search_query: {search_query}")
            if not ret_ok:
                got = [(r["specialization"], r["section"], round(r["score"], 3)) for r in retrieved[:3]]
                print(f"       retrieval miss -> top 3: {got}")
            if missing:
                print(f"       missing terms: {missing}")
            if forbidden:
                print(f"       forbidden terms: {forbidden}")

    print("\n" + "=" * 50)
    print(f"Retrieval Recall : {retrieval_hits}/{retrieval_checked} ({100 * retrieval_hits / max(retrieval_checked, 1):.1f}%)")
    print(f"Answer Accuracy  : {answer_passes}/{len(EVAL_CASES)} ({100 * answer_passes / len(EVAL_CASES):.1f}%)")
    print("=" * 50)

    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(run_eval())
