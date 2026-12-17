import argparse
import base64
import io
import json
import re
from pathlib import Path

from dotenv import load_dotenv

from sovereign_client import EMBEDDING_DIM, VISION_MODELS, SovereignClient

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
EXTRACTED_DIR = DATA_DIR / "extracted"
OUTPUT_FILE = BASE_DIR / "knowledge_base.json"
BATCH_SIZE = 25

EXTRACTION_PROMPT = """Transcribe ALL factual information from this university program brochure PDF into clean, structured Markdown.

Strict rules:
1. Preserve every single fact, course name, elective option, internship requirement, partner university, language requirement, credit count, duration, career path, admission condition, and contact detail exactly as shown. Do NOT invent or omit anything.
2. Fix any visual layout/column issues: each semester box must have its own `## Semester N` heading with ONLY the courses, electives, and notes that visually belong to that semester box.
3. For electives or modules that list sub-options, indent the sub-options clearly under their heading (e.g., `- Elective 8:` followed by indented bullet points).
4. Use ONLY these top-level `## ` Markdown section headings (omit any section not present in the brochure):
   - `## Overview & Why Study`
   - `## Program Facts`
   - `## Possible Career Paths`
   - `## Semester 1` through `## Semester N` (one `## ` section per semester shown)
   - `## Curriculum & Pillars of Expertise` (if the brochure organizes courses by pillars instead of numbered semesters)
   - `## Admissions Conditions`
   - `## Contact Information`
5. Output ONLY the Markdown content (no code fences, no preamble, no commentary).
"""

ACRONYM_MAP = {
    "Ai": "AI",
    "Ufe": "UFE",
    "But": "BUT",
    "Iot": "IoT",
    "Cnam": "CNAM",
    "Uha": "UHA",
    "Usn": "USN",
    "Ups": "UPS",
    "Umlp": "UMLP",
}


def clean_name(filename: str) -> str:
    """Turn file stems into clean category names while preserving existing cached names."""
    name = re.sub(r"e-commerce", "ECOMMERCE_TOKEN", filename, flags=re.IGNORECASE)
    name = re.sub(r"(?:[-_]+(?:compressed|brochure|\d+))+$", "", name, flags=re.IGNORECASE)
    words = [ACRONYM_MAP.get(w.title(), w.title()) for w in re.split(r"[-_]+", name) if w]
    cleaned = " ".join(words).replace("Ecommerce Token", "E-Commerce")
    return cleaned


def extract_pdf_to_markdown(client: SovereignClient, pdf_path: Path) -> str:
    """Render PDF pages to PNG images and transcribe layout via SovereignEG Qwen3-VL (with pypdf fallback)."""
    content_parts: list[dict] | str
    use_vision = False
    try:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(str(pdf_path))
        parts: list[dict] = []
        for page in doc:
            pil_img = page.render(scale=2.0).to_pil()
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        parts.append({"type": "text", "text": EXTRACTION_PROMPT})
        content_parts = parts
        use_vision = True
    except ImportError:
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(pdf_path))
            raw_text = "\n\n".join((p.extract_text() or "").strip() for p in reader.pages).strip()
        except ImportError:
            raw_text = ""

        if len(raw_text) < 100:
            raise RuntimeError(
                f"Cannot extract '{pdf_path.name}': pypdfium2 is not installed yet (run update.bat to install requirements.txt)."
            )
        content_parts = f"{EXTRACTION_PROMPT}\n\nRaw PDF Text ({pdf_path.name}):\n{raw_text}"

    chat_kwargs = {"models": VISION_MODELS} if use_vision else {}
    text = client.chat(
        messages=[{"role": "user", "content": content_parts}],
        temperature=0.0,
        max_tokens=4096,
        **chat_kwargs,
    )
    text = re.sub(r"^```(?:markdown)?\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text)
    if not text:
        raise RuntimeError(f"Extraction returned empty output for {pdf_path.name}")
    return text


def split_into_sections(markdown_text: str) -> list[tuple[str, str]]:
    """Split structured Markdown into semantic chunks by '## ' headings."""
    matches = list(re.finditer(r"^##\s+(.+)$", markdown_text, flags=re.MULTILINE))
    if not matches:
        cleaned = markdown_text.strip()
        return [("General", cleaned)] if cleaned else []

    sections: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        title = match.group(1).strip()
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown_text)
        body = markdown_text[start:end].strip()
        if body:
            sections.append((title, body))
    return sections


def main():
    parser = argparse.ArgumentParser(description="Extract PDFs/Markdown and build knowledge_base.json via SovereignEG.")
    parser.add_argument(
        "--reextract",
        action="store_true",
        help="Re-run multimodal PDF extraction via Qwen3-VL even if cached Markdown exists in data/extracted/.",
    )
    parser.add_argument(
        "--reembed",
        action="store_true",
        help="Re-compute all embeddings even if unchanged 4096-D chunks already exist in knowledge_base.json.",
    )
    parser.add_argument(
        "--sync-web",
        action="store_true",
        help="Fetch the latest pages from https://ufe.edu.eg/ and refresh data/ufe_*.md before building knowledge_base.json.",
    )
    args = parser.parse_args()

    if args.sync_web:
        from sync_website import sync_ufe_website
        sync_ufe_website()

    client = SovereignClient()

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))
    md_files = sorted(DATA_DIR.glob("*.md"))
    if not pdf_files and not md_files:
        raise FileNotFoundError(f"No PDF or Markdown files found in {DATA_DIR}")

    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)

    # Only reuse cached embeddings if they match the current 4096-D Qwen3-Embedding-8B vector dimension
    existing_embeddings: dict[str, list[float]] = {}
    if OUTPUT_FILE.exists() and not args.reembed:
        try:
            for item in json.loads(OUTPUT_FILE.read_text(encoding="utf-8")):
                emb = item.get("embedding") or []
                if len(emb) == EMBEDDING_DIM:
                    existing_embeddings[item["text"]] = emb
            if existing_embeddings:
                print(f"Loaded {len(existing_embeddings)} cached {EMBEDDING_DIM}-D embeddings from {OUTPUT_FILE.name}.")
        except Exception:
            pass

    sources: list[tuple[str, str]] = []
    for pdf_path in pdf_files:
        specialization = clean_name(pdf_path.stem)
        md_path = EXTRACTED_DIR / f"{pdf_path.stem}.md"
        print(f"Processing PDF: {specialization} ({pdf_path.name})...")

        if md_path.exists() and not args.reextract:
            print(f"  Using cached Markdown: {md_path.name}")
            markdown_text = md_path.read_text(encoding="utf-8")
        else:
            print("  Extracting structured Markdown via SovereignEG Qwen3-VL...")
            markdown_text = extract_pdf_to_markdown(client, pdf_path)
            md_path.write_text(markdown_text, encoding="utf-8")
            print(f"  Saved Markdown to {md_path.relative_to(BASE_DIR)}")

        sources.append((specialization, markdown_text))

    for md_path in md_files:
        category = clean_name(md_path.stem)
        print(f"Processing Markdown: {category} ({md_path.name})...")
        sources.append((category, md_path.read_text(encoding="utf-8")))

    pending_items: list[dict] = []
    to_embed_indices: list[int] = []

    for category, markdown_text in sources:
        sections = split_into_sections(markdown_text)
        if not sections:
            raise RuntimeError(f"Extraction produced 0 chunks for {category}!")

        for section_title, section_body in sections:
            tagged_text = f"[Category: {category}]\n{section_body}"
            cached_vec = existing_embeddings.get(tagged_text)
            idx = len(pending_items)
            pending_items.append(
                {
                    "specialization": category,
                    "section": section_title,
                    "text": tagged_text,
                    "embedding": cached_vec,
                }
            )
            if cached_vec is None:
                to_embed_indices.append(idx)

    if to_embed_indices:
        print(f"\nBatch-embedding {len(to_embed_indices)} section(s) via SovereignEG qwen3-embedding-8b...")
        for start in range(0, len(to_embed_indices), BATCH_SIZE):
            batch_idxs = to_embed_indices[start : start + BATCH_SIZE]
            batch_texts = [pending_items[i]["text"] for i in batch_idxs]
            batch_vecs = client.embed(batch_texts, is_query=False)
            for i, vec in zip(batch_idxs, batch_vecs):
                pending_items[i]["embedding"] = vec
            print(f"  Embedded {min(start + BATCH_SIZE, len(to_embed_indices))}/{len(to_embed_indices)} sections")
    else:
        print("\nAll section embeddings are already up to date!")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(pending_items, f, ensure_ascii=False)

    print(f"\nDone! Saved {len(pending_items)} semantic chunks ({EMBEDDING_DIM}-D) across {len(sources)} sources to {OUTPUT_FILE}.")


if __name__ == "__main__":
    main()
