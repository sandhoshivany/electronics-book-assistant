"""Section-aware, formula-preserving chunking pipeline."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.ingestion.text_cleaner import clean_extracted_text
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class TextChunk:
    """Metadata-rich textbook chunk saved to chunks.jsonl."""

    chunk_id: str
    document_id: str
    document_title: str
    section: str
    pdf_pages: list[int]
    text: str


@dataclass
class _AtomicBlock:
    text: str
    pdf_page: int
    section: str
    is_heading: bool = False
    is_formula: bool = False
    is_table: bool = False


def _is_heading_block(block: str, page_headings: list[str]) -> bool:
    stripped = block.strip()
    if stripped in page_headings:
        return True
    if len(stripped) <= 90 and re.match(r"^(?:Chapter\s+\d+:|\d+\.\d+\s+)", stripped):
        return True
    return False


def _is_formula_block(block: str) -> bool:
    stripped = block.strip()
    if re.search(r"\(\d+\.\d+\)\s*$", stripped):
        return True
    if stripped.startswith("Where"):
        return True
    if len(stripped) <= 180 and re.match(r"^[A-Za-z][A-Za-z0-9_]*\s*=", stripped):
        return True
    return False


def _is_table_block(block: str) -> bool:
    lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
    return len(lines) >= 2 and lines[0].startswith("|") and lines[1].startswith("|")


def _build_atomic_blocks(pages: list[dict[str, Any]]) -> list[_AtomicBlock]:
    """Split pages into paragraphs and merge formulas with their intro/Where blocks."""
    raw_blocks: list[_AtomicBlock] = []
    for page in pages:
        cleaned = clean_extracted_text(page.get("text", ""))
        if not cleaned:
            continue
        pdf_page = int(page["pdf_page"])
        section = page.get("section", "") or "General"
        headings = page.get("headings", []) or []

        for para in re.split(r"\n\s*\n", cleaned):
            para = para.strip()
            if not para:
                continue
            raw_blocks.append(
                _AtomicBlock(
                    text=para,
                    pdf_page=pdf_page,
                    section=section,
                    is_heading=_is_heading_block(para, headings),
                    is_formula=_is_formula_block(para),
                    is_table=_is_table_block(para),
                )
            )

    # Merge formulas with trailing "Where ..." definitions and short intro cues
    merged: list[_AtomicBlock] = []
    i = 0
    while i < len(raw_blocks):
        curr = raw_blocks[i]
        # Attach consecutive formula / "Where" lines together
        if curr.is_formula and merged and not merged[-1].is_heading and not merged[-1].is_table:
            prev = merged[-1]
            # Keep formula attached to its preceding explanation if still compact
            if len(prev.text) + len(curr.text) + 2 <= 950:
                prev.text = f"{prev.text}\n{curr.text}"
                prev.is_formula = True
                if curr.pdf_page != prev.pdf_page and curr.pdf_page not in _extract_page_set(prev):
                    # Store page span via helper list below
                    pass
                # Upgrade to multi-page tracking by keeping separate if pages differ unless short
                # Better: track pages in a list on _AtomicBlock? Let's keep a single block list of page ints!
            else:
                merged.append(curr)
            i += 1
            continue
        merged.append(curr)
        i += 1
    return merged


def _extract_page_set(block: _AtomicBlock) -> list[int]:
    return [block.pdf_page]


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """Chunk extracted textbook pages into section-aware, page-traceable chunks."""
    settings = get_settings()
    target_size = chunk_size or settings.chunk_size
    overlap_size = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    # Group pages by document_id preserving page order
    docs: dict[str, list[dict[str, Any]]] = {}
    for p in pages:
        docs.setdefault(p["document_id"], []).append(p)

    all_chunks: list[TextChunk] = []
    seen_texts: set[tuple[str, str]] = set()

    for doc_id, doc_pages in docs.items():
        doc_pages.sort(key=lambda x: int(x["pdf_page"]))
        doc_title = doc_pages[0]["document_title"]

        # Convert pages into paragraph units preserving exact page number per unit
        units: list[dict[str, Any]] = []
        for page in doc_pages:
            cleaned = clean_extracted_text(page.get("text", ""))
            if not cleaned:
                continue
            pdf_page = int(page["pdf_page"])
            section = page.get("section", "") or "General"
            headings = page.get("headings", []) or []

            for para in re.split(r"\n\s*\n", cleaned):
                para = para.strip()
                if not para:
                    continue
                units.append({
                    "text": para,
                    "pages": [pdf_page],
                    "section": section,
                    "is_heading": _is_heading_block(para, headings),
                    "is_formula": _is_formula_block(para),
                    "is_table": _is_table_block(para),
                })

        # Merge formula blocks with adjacent formula/Where blocks and short intro sentence
        grouped_units: list[dict[str, Any]] = []
        for u in units:
            if (
                grouped_units
                and (u["is_formula"] or u["text"].startswith("Where"))
                and not grouped_units[-1]["is_heading"]
                and not grouped_units[-1]["is_table"]
                and grouped_units[-1]["section"] == u["section"]
                and len(grouped_units[-1]["text"]) + len(u["text"]) + 2 <= int(target_size * 1.15)
            ):
                grouped_units[-1]["text"] = f"{grouped_units[-1]['text']}\n{u['text']}"
                for pg in u["pages"]:
                    if pg not in grouped_units[-1]["pages"]:
                        grouped_units[-1]["pages"].append(pg)
                grouped_units[-1]["is_formula"] = True
            else:
                grouped_units.append(u)

        # Pack units into chunks respecting section boundaries and chunk_size
        current_units: list[dict[str, Any]] = []
        current_len = 0
        current_section = grouped_units[0]["section"] if grouped_units else "General"
        chunk_counter = 0

        def _flush_chunk(units_to_flush: list[dict[str, Any]], section_name: str) -> None:
            nonlocal chunk_counter
            if not units_to_flush:
                return
            body = "\n\n".join(item["text"] for item in units_to_flush).strip()
            if not body:
                return
            # Ensure section context is visible if chunk starts mid-section without a heading
            if not units_to_flush[0]["is_heading"] and section_name and section_name not in body[:120]:
                full_text = f"[{section_name}]\n{body}"
            else:
                full_text = body

            dedup_key = (doc_id, full_text)
            if dedup_key in seen_texts:
                return
            seen_texts.add(dedup_key)

            pages_list = sorted({pg for item in units_to_flush for pg in item["pages"]})
            chunk_counter += 1
            all_chunks.append(
                TextChunk(
                    chunk_id=f"{doc_id}_p{pages_list[0]:03d}_{chunk_counter:04d}",
                    document_id=doc_id,
                    document_title=doc_title,
                    section=section_name,
                    pdf_pages=pages_list,
                    text=full_text,
                )
            )

        for u in grouped_units:
            u_text = u["text"]
            u_len = len(u_text)
            u_sec = u["section"]

            # Flush when a new major section starts (and current chunk has meaningful content)
            major_sec_curr = current_section.split(" — ")[0]
            major_sec_new = u_sec.split(" — ")[0]
            if current_units and major_sec_new != major_sec_curr and current_len >= 120:
                _flush_chunk(current_units, current_section)
                current_units = []
                current_len = 0

            # Flush when adding this unit would exceed chunk_size
            if current_units and (current_len + u_len + 2) > target_size:
                _flush_chunk(current_units, current_section)

                # Carry overlap units from the tail of current_units
                overlap_units: list[dict[str, Any]] = []
                overlap_len = 0
                for tail in reversed(current_units):
                    if tail.get("is_heading") or tail.get("is_table"):
                        continue
                    if overlap_len + len(tail["text"]) <= overlap_size or not overlap_units:
                        if len(tail["text"]) <= max(overlap_size * 2, 350):
                            overlap_units.insert(0, tail)
                            overlap_len += len(tail["text"]) + 2
                        else:
                            break
                    else:
                        break
                current_units = overlap_units
                current_len = sum(len(x["text"]) + 2 for x in current_units)

            # Handle oversized single block cleanly (split by sentences if huge and not a table)
            if u_len > int(target_size * 1.6) and not u["is_table"]:
                if current_units:
                    _flush_chunk(current_units, current_section)
                    current_units = []
                    current_len = 0
                sentences = re.split(r"(?<=[.!?])\s+", u_text)
                sub_buf = ""
                for sent in sentences:
                    if sub_buf and len(sub_buf) + len(sent) + 1 > target_size:
                        _flush_chunk(
                            [{"text": sub_buf, "pages": u["pages"], "is_heading": False, "is_table": False}],
                            u_sec,
                        )
                        sub_buf = sent
                    else:
                        sub_buf = f"{sub_buf} {sent}".strip() if sub_buf else sent
                if sub_buf:
                    current_units = [{"text": sub_buf, "pages": u["pages"], "is_heading": False, "is_table": False}]
                    current_len = len(sub_buf)
                    current_section = u_sec
                continue

            current_units.append(u)
            current_len += u_len + 2
            current_section = u_sec

        if current_units:
            _flush_chunk(current_units, current_section)

    return all_chunks


def build_chunks_file(
    pages_path: Path | None = None,
    output_path: Path | None = None,
) -> list[TextChunk]:
    """Load pages.jsonl, create chunks, and write chunks.jsonl."""
    settings = get_settings()
    pages_path = pages_path or settings.pages_path
    output_path = output_path or settings.chunks_path

    if not pages_path.exists():
        raise FileNotFoundError(f"Extracted pages file not found: {pages_path}")

    with pages_path.open("r", encoding="utf-8") as f:
        pages = [json.loads(line) for line in f if line.strip()]

    chunks = chunk_pages(pages)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(asdict(ch), ensure_ascii=False) + "\n")

    logger.info("Generated %d chunks in %s", len(chunks), output_path)
    return chunks


if __name__ == "__main__":
    generated = build_chunks_file()
    print(f"Total generated chunks: {len(generated)}")
