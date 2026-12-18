"""Automatically fetch the latest pages from https://ufe.edu.eg/, convert them into
clean structured Markdown files in data/, and rebuild knowledge_base.json.

Usage:
    python sync_website.py              # Scrape ufe.edu.eg, update data/ufe_*.md, and rebuild knowledge_base.json
    python sync_website.py --no-ingest  # Only refresh data/ufe_*.md without re-embedding
"""
import argparse
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from sovereign_client import SovereignClient

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

load_dotenv(BASE_DIR / ".env")
client = SovereignClient(timeout=120.0)

SITEMAP_URL = "https://ufe.edu.eg/page-sitemap.xml"
HEADERS = {"User-Agent": "Mozilla/5.0 (UFE Student Assistant - Annual Knowledge Base Updater)"}

SKIP_SUBSTRINGS = (
    "sample-page",
    "thank-you-page",
    "application-redirection",
    "home-page_test",
    "carousel_test",
    "under-graduate-full-application",
    "post-graduate-full-application",
    "application-for-an-exchange-program",
    "tender",
    "/job/",
    "/job-vacancies/",
    "another-partners",
    "webinar-",
)

# Engineering brochures are already extracted in full semester-by-semester detail from data/*.pdf
ENGINEERING_BROCHURE_SLUGS = {
    "mechanical-eng",
    "ai-and-data-science",
    "bachelor-of-cybersecurity-and-communications-engineering",
    "embedded-systems-and-robotics-engineering-2",
    "urban-engineering",
    "bachelor-of-architectural-engineering",
}

GROUP_PROMPTS: dict[str, str] = {
    "ufe_admissions_and_fees.md": (
        "Organize ALL UFE admissions, tuition fees, dorms/housing fees, scholarships, discounts, refund rules, "
        "language proficiency tables (CECRL/IELTS/TOEFL/TOEIC), transfer student rules, required documents, "
        "application deadlines, and bank account / IBAN payment details from the scraped website pages below "
        "into clean structured Markdown.\n"
        "Use clear top-level `## ` headings (e.g., `## Undergraduate Tuition Fees`, `## Student Housing & Dorms Fees`, "
        "`## Undergraduate Scholarships`, `## Undergraduate Discounts & Refund Policy`, "
        "`## Undergraduate Admission Requirements & Language Equivalency`, `## Application Instructions & Bank Account Details (IBAN)`, "
        "`## Master's Tuition Fees & Discounts`, `## Postgraduate Eligibility Criteria & Required Documents`)."
    ),
    "ufe_master_programs.md": (
        "Organize ALL UFE Master's (postgraduate) degree programs from the scraped website pages below into clean structured Markdown.\n"
        "Start with `## Overview of All UFE Master's (Postgraduate) Programs`, followed by one `## Master's Degree in ...` "
        "section per program containing its exact duration, French partner university, teaching language(s), overview/highlights, "
        "internships, admission conditions, and career paths."
    ),
    "ufe_other_bachelor_programs.md": (
        "Organize ALL non-engineering / 3-year UFE Bachelor's programs (Business, Management, Hospitality, Digital Marketing, "
        "Business Informatics, Applied Foreign Languages, Smart Energy Management & Innovation, and any newly added Bachelor programs) "
        "from the scraped website pages below into clean structured Markdown.\n"
        "Start with `## Overview of All UFE Faculties & Undergraduate Bachelor Programs`, followed by one `## Bachelor of ...` "
        "section per program containing its exact duration, ECTS credits, French partner university, teaching language(s), "
        "highlights/internships, tracks/pillars, and career paths."
    ),
    "ufe_overview_and_governance.md": (
        "Organize ALL general UFE institutional information from the scraped website pages below into clean structured Markdown.\n"
        "Use clear top-level `## ` headings covering: `## About UFE, Mission, Vision & Core Values`, "
        "`## What Makes UFE Unique, Research & New Campus`, `## UFE Presidency & Executive Committee`, "
        "`## UFE Board of Trustees`, `## Contact Information & Official Channels`, "
        "`## Recent UFE News, Partnerships & Milestones`, and any major UFE academic conferences (including dates, deadlines, tracks, and fees)."
    ),
}


def classify_url(url: str) -> str | None:
    """Route a ufe.edu.eg page URL into one of the 4 structured Markdown files."""
    slug = url.rstrip("/").split("/")[-1] or "ufe_root"
    if slug in ENGINEERING_BROCHURE_SLUGS:
        return None
    if any(k in slug for k in ("tuition", "admission", "eligibility", "scholarship", "fees")):
        return "ufe_admissions_and_fees.md"
    if slug.startswith("masters-") or slug.startswith("master-"):
        return "ufe_master_programs.md"
    if slug.startswith("bachelor-") or slug in ("economics-and-management",):
        return "ufe_other_bachelor_programs.md"
    return "ufe_overview_and_governance.md"


def fetch_with_retry(session: requests.Session, url: str) -> requests.Response:
    for attempt in range(1, 4):
        try:
            resp = session.get(url, timeout=25)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            if attempt == 3:
                raise
            wait_s = 4 * attempt
            print(f"  Retry {attempt}/3 for {url} after {wait_s}s ({exc.__class__.__name__})")
            time.sleep(wait_s)
    raise RuntimeError(f"Unreachable: {url}")


def extract_page_content(html: str, url: str) -> dict:
    """Extract both structured HTML tables and clean visible text from a UFE webpage."""
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.string or "").strip() if soup.title else url

    for tag in soup(["script", "style", "noscript", "svg", "form", "iframe", "header", "footer", "nav"]):
        tag.decompose()
    for sel in ['[data-elementor-type="header"]', '[data-elementor-type="footer"]', '[data-elementor-type="popup"]']:
        for t in soup.select(sel):
            t.decompose()

    # Preserve exact HTML table row alignment (critical for tuition, dorms, scholarships, CECRL tables)
    tables_md = []
    for tbl in soup.find_all("table"):
        rows = []
        for tr in tbl.find_all("tr"):
            cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            tables_md.append("[TABLE]\n" + "\n".join(rows) + "\n[/TABLE]")

    main = soup.find("main") or soup.body or soup
    lines = []
    for el in main.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "td", "th", "span", "a", "div"]):
        if el.find(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "td", "th", "div"]):
            continue
        txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if not txt:
            continue
        if el.name in ("h1", "h2", "h3"):
            txt = f"### {txt}"
        elif el.name == "li":
            txt = f"- {txt}"
        lines.append(txt)

    dedup = []
    for ln in lines:
        if not dedup or dedup[-1] != ln:
            dedup.append(ln)

    return {"url": url, "title": title, "lines": dedup, "tables": tables_md}


def synthesize_markdown(filename: str, pages: list[dict]) -> str:
    """Use SovereignEG to convert raw scraped UFE pages + tables into clean ## Section Markdown."""
    raw_blocks = []
    for p in pages:
        block = f"=== PAGE: {p['title']} ({p['url']}) ===\n"
        if p["tables"]:
            block += "\n".join(p["tables"]) + "\n\n"
        block += "\n".join(p["clean_lines"])
        raw_blocks.append(block)

    combined_source = "\n\n".join(raw_blocks)
    prompt = (
        f"{GROUP_PROMPTS[filename]}\n\n"
        "STRICT ACCURACY RULES:\n"
        "1. Preserve EVERY single number, tuition fee, currency (EGP, EUR, USD), scholarship tier, GPA threshold, "
        "dorm room price, percentage, date, academic year, bank IBAN/account number, partner university, email, "
        "and person's name/title faithfully from the source text and [TABLE] blocks.\n"
        "2. Do NOT invent, guess, or omit any factual details.\n"
        "2b. 'UFE' ALWAYS means Université Française d'Égypte (The French University in Egypt). "
        "NEVER expand UFE as 'University for Future Egypt/Education' or any other name. "
        "If a partner university was renamed (e.g., University of Franche-Comté is now Marie & Louis Pasteur University), "
        "keep the name used in the source text.\n"
        "3. Use ONLY `## ` for top-level semantic sections (each `## ` section becomes one searchable RAG chunk).\n"
        "4. Output ONLY clean Markdown (no surrounding ```markdown code fences, no commentary).\n\n"
        f"SCRAPED UFE WEBSITE CONTENT:\n{combined_source}"
    )

    text = client.chat(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=8192,
    )
    text = re.sub(r"^```(?:markdown)?\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text)
    if text and "## " in text and len(text) > 400:
        return text

    raise RuntimeError(f"Failed to synthesize {filename}: output too short or missing ## headings.")


def sync_ufe_website() -> list[Path]:
    session = requests.Session()
    session.headers.update(HEADERS)

    print(f"Fetching sitemap from {SITEMAP_URL}...")
    sitemap_xml = fetch_with_retry(session, SITEMAP_URL).text
    urls = [
        u for u in re.findall(r"<loc>(.*?)</loc>", sitemap_xml)
        if not u.endswith((".jpg", ".png", ".jpeg", ".webp"))
        and not any(skip in u for skip in SKIP_SUBSTRINGS)
    ]

    scraped_pages: list[dict] = []
    for url in urls:
        target_file = classify_url(url)
        if target_file is None:
            continue
        try:
            resp = fetch_with_retry(session, url)
            resp.encoding = "utf-8"
            page_data = extract_page_content(resp.text, url)
            page_data["target_file"] = target_file
            scraped_pages.append(page_data)
            print(f"  Fetched ({len(page_data['lines']):3d} lines, {len(page_data['tables'])} tables): {url}")
        except Exception as exc:
            print(f"  Skipping {url} due to fetch error: {exc}")
        time.sleep(0.5)

    if not scraped_pages:
        raise RuntimeError("No pages could be fetched from ufe.edu.eg. Existing data files were left untouched.")

    # Strip boilerplate lines repeated across >=35% of pages
    line_counts = Counter(ln for p in scraped_pages for ln in set(p["lines"]))
    boiler_threshold = max(4, int(len(scraped_pages) * 0.35))
    boilerplate = {ln for ln, c in line_counts.items() if c >= boiler_threshold}
    for p in scraped_pages:
        p["clean_lines"] = [ln for ln in p["lines"] if ln not in boilerplate]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    updated_files: list[Path] = []

    for filename in GROUP_PROMPTS:
        group_pages = [p for p in scraped_pages if p["target_file"] == filename]
        if not group_pages:
            print(f"No scraped pages mapped to {filename}; keeping existing file.")
            continue

        print(f"Structuring {filename} from {len(group_pages)} pages via SovereignEG...")
        md_content = synthesize_markdown(filename, group_pages)
        out_path = DATA_DIR / filename
        out_path.write_text(md_content + "\n", encoding="utf-8")
        updated_files.append(out_path)
        section_count = len(re.findall(r"^##\s+", md_content, flags=re.MULTILINE))
        print(f"  Updated {out_path.relative_to(BASE_DIR)} ({section_count} sections)")

    return updated_files


def main():
    parser = argparse.ArgumentParser(description="Sync UFE website content and rebuild knowledge_base.json.")
    parser.add_argument("--no-ingest", action="store_true", help="Only update data/ufe_*.md without running ingest.py.")
    args = parser.parse_args()

    updated = sync_ufe_website()
    print(f"\nSynced {len(updated)} Markdown files from ufe.edu.eg.")

    if not args.no_ingest:
        print("\nRebuilding knowledge_base.json via ingest.py...")
        subprocess.run([sys.executable, "-u", str(BASE_DIR / "ingest.py")], check=True)


if __name__ == "__main__":
    main()
