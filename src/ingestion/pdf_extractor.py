"""PyMuPDF-based PDF extraction pipeline for James M. Fiore textbooks."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

from src.config import get_settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ExtractedPage:
    """Structured representation of one extracted PDF page."""

    document_id: str
    document_title: str
    source_filename: str
    pdf_page: int
    total_pages: int
    section: str
    headings: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    text: str = ""
    warnings: list[str] = field(default_factory=list)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "document"


def _bboxes_close(a: tuple[float, float, float, float], b: tuple[float, float, float, float], tol: float = 5.0) -> bool:
    return (
        abs(a[0] - b[0]) <= tol
        and abs(a[1] - b[1]) <= tol
        and abs(a[2] - b[2]) <= tol
        and abs(a[3] - b[3]) <= tol
    )


def _bbox_inside(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float], pad: float = 3.0) -> bool:
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return (
        outer[0] - pad <= cx <= outer[2] + pad
        and outer[1] - pad <= cy <= outer[3] + pad
    )


def _dedupe_line_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove faux-bold/shadow duplicate spans within a single PyMuPDF line."""
    kept: list[dict[str, Any]] = []
    for sp in spans:
        txt = sp.get("text", "")
        if not txt:
            continue
        bbox = tuple(sp.get("bbox", (0.0, 0.0, 0.0, 0.0)))
        stripped = txt.strip()
        is_dup = False
        if stripped:
            for prev in kept:
                if prev.get("text", "").strip() == stripped:
                    pb = tuple(prev.get("bbox", (0.0, 0.0, 0.0, 0.0)))
                    if abs(bbox[0] - pb[0]) <= 5.0 and abs(bbox[1] - pb[1]) <= 5.0:
                        is_dup = True
                        break
        if not is_dup:
            kept.append(sp)
    return kept


def _format_spans_with_superscripts(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate faux-bold spans and annotate math superscripts with '^'."""
    spans = _dedupe_line_spans(spans)
    if not spans:
        return []

    max_size = max(float(sp.get("size", 0.0)) for sp in spans)
    normal_spans = [sp for sp in spans if float(sp.get("size", 0.0)) >= max(8.0, max_size - 2.0)]
    ref_y0 = (
        min(float(sp["bbox"][1]) for sp in normal_spans)
        if normal_spans
        else float(spans[0]["bbox"][1])
    )
    ref_size = (
        max(float(sp.get("size", 11.0)) for sp in normal_spans)
        if normal_spans
        else max_size
    )

    out: list[dict[str, Any]] = []
    for idx, sp in enumerate(spans):
        txt = sp.get("text", "")
        if not txt or not txt.strip():
            continue
        size = float(sp.get("size", 11.0))
        bbox = tuple(float(v) for v in sp["bbox"])
        y0 = bbox[1]
        stripped = txt.strip()

        # Detect superscripts (smaller font elevated above baseline)
        if (
            ref_size >= 9.5
            and size <= ref_size * 0.72
            and y0 < ref_y0 - 0.8
            and not stripped.startswith("^")
            and re.match(r"^[−\-+]?[0-9a-zA-Z]+$", stripped)
        ):
            if idx > 0 or len(spans) <= 3:
                txt = f"^{stripped}"

        out.append({
            "bbox": bbox,
            "text": txt,
            "size": size,
            "used": False,
        })
    return out


def _join_row_spans(row_spans: list[dict[str, Any]]) -> str:
    """Join horizontally adjacent spans on the same visual row cleanly."""
    ordered = sorted(row_spans, key=lambda s: s["bbox"][0])
    parts: list[str] = []
    prev_sp: dict[str, Any] | None = None
    for sp in ordered:
        txt = sp["text"].strip()
        if not txt:
            continue
        x0 = sp["bbox"][0]
        if parts and prev_sp is not None:
            # Handle standalone elevated superscript span (e.g. "2" in denominator I^2)
            if (
                not txt.startswith("^")
                and prev_sp["size"] >= 9.5
                and sp["size"] <= 7.5
                and sp["bbox"][1] < prev_sp["bbox"][1] - 0.5
                and re.match(r"^[−\-+]?[0-9a-zA-Z]+$", txt)
            ):
                parts.append(f"^{txt}")
            elif txt.startswith("^") or txt[0] in ".,:;?!" or parts[-1].endswith("("):
                parts.append(txt)
            elif (x0 - prev_sp["bbox"][2]) <= 1.2 and (
                sp["size"] <= 7.8 or txt.startswith(")")
            ):
                parts.append(txt)
            else:
                parts.append(" " + txt)
        else:
            parts.append(txt)
        prev_sp = sp
    return re.sub(r"[ \t]+", " ", "".join(parts)).strip()


def _extract_document_title(doc: pymupdf.Document, filename: str) -> str:
    """Infer clean textbook title from Page 1 / metadata without duplicating shadow text."""
    page0 = doc[0]
    raw_lines: list[tuple[tuple[float, float, float, float], str, float]] = []
    for block in page0.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            fmt_spans = _format_spans_with_superscripts(line.get("spans", []))
            text = _join_row_spans(fmt_spans)
            max_size = max((s["size"] for s in fmt_spans), default=0.0)
            if text:
                raw_lines.append((tuple(line["bbox"]), text, max_size))

    # Deduplicate faux-bold lines on page 1
    clean_lines: list[tuple[str, float]] = []
    seen: list[tuple[tuple[float, float, float, float], str]] = []
    for bbox, text, size in sorted(raw_lines, key=lambda x: (x[0][1], x[0][0])):
        if any(prev_t == text and _bboxes_close(bbox, prev_b, tol=6.0) for prev_b, prev_t in seen):
            continue
        seen.append((bbox, text))
        clean_lines.append((text, size))

    title_parts = [
        t for t, sz in clean_lines
        if sz >= 16.0 and "fiore" not in t.lower()
    ]
    if title_parts:
        joined = " ".join(title_parts)
        joined = re.sub(r":\s+", ": ", joined)
        # Clean common punctuation
        joined = joined.replace(" :", ":")
        if "DC Electrical Circuit Analysis" in joined and "Practical Approach" in joined:
            return "DC Electrical Circuit Analysis: A Practical Approach"
        if "Semiconductor Devices" in joined and "Theory and Application" in joined:
            return "Semiconductor Devices: Theory and Application, 2E"
        return joined

    meta_title = (doc.metadata or {}).get("title", "").strip()
    if meta_title:
        return meta_title
    return Path(filename).stem.replace("_", " ").title()


def _clean_toc_section_name(raw_title: str) -> str:
    """Clean TOC entries (strip trailing dot leaders and printed page numbers)."""
    cleaned = re.sub(r"(?:\s*\.\s*){2,}\d*\s*$", "", raw_title).strip()
    cleaned = re.sub(r"\s+\d+\s*$", "", cleaned).strip()
    return cleaned


def _build_toc_section_map(doc: pymupdf.Document) -> dict[int, str]:
    """Map 1-based PDF page numbers to reliable section names from the PDF TOC."""
    toc_map: dict[int, str] = {}
    for entry in doc.get_toc():
        if len(entry) < 3:
            continue
        level, title, page_num = int(entry[0]), str(entry[1]).strip(), int(entry[2])
        if page_num < 1 or page_num > len(doc):
            continue
        cleaned = _clean_toc_section_name(title)
        # Filter out overly long summary sentences mis-tagged as headings in OpenOffice
        if not cleaned or len(cleaned) > 85:
            continue
        # Skip TOC index self-references on TOC pages (pages 7-13 with dot leaders)
        if page_num <= 13 and ("...." in title or ". . ." in title):
            continue
        if level <= 2 or re.match(r"^\d+\.\d+\s+", cleaned):
            toc_map[page_num] = cleaned
    return toc_map


def _is_candidate_table_page(drawings: list[dict[str, Any]]) -> bool:
    """Fast heuristic to decide whether to run PyMuPDF find_tables() on a page."""
    if len(drawings) < 8 or len(drawings) > 450:
        return False
    h_ys: set[float] = set()
    for d in drawings:
        r = d.get("rect")
        if r is None:
            continue
        if r.width >= 35.0 and (r.height <= 2.5 or any(it[0] == "re" for it in d.get("items", []))):
            h_ys.add(round(float(r.y0), 0))
            if len(h_ys) >= 4:
                return True
    return False


def _table_to_markdown(rows: list[list[Any]]) -> str:
    """Convert extracted table rows into clean Markdown format."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [
            re.sub(r"\s+", " ", (cell or "")).strip().replace("|", "\\|")
            for cell in row
        ]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return ""
    max_cols = max(len(r) for r in cleaned_rows)
    if max_cols < 2:
        return ""

    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(max_cols)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def _extract_fraction_bars(drawings: list[dict[str, Any]]) -> list[tuple[float, float, float, float]]:
    """Detect OpenOffice Math horizontal fraction bars (thin horizontal rects)."""
    if len(drawings) > 800:
        return []
    bars: list[tuple[float, float, float, float]] = []
    for d in drawings:
        r = d.get("rect")
        if r is None:
            continue
        h = r.height
        w = r.width
        items = [it[0] for it in d.get("items", [])]
        if (
            0.15 <= h <= 1.6
            and 4.0 <= w <= 260.0
            and r.x0 >= 65.0
            and r.x1 <= 435.0
            and ("re" in items or "l" in items)
        ):
            bars.append((float(r.x0), float(r.y0), float(r.x1), float(r.y1)))
    # Process inner (narrower) bars first so nested fractions compose cleanly
    bars.sort(key=lambda b: (b[2] - b[0], b[1]))
    return bars


def _extract_page_content(
    page: pymupdf.Page,
    page_num: int,
    active_section: str,
    toc_section: str | None,
) -> tuple[str, str, list[str], list[str], list[str]]:
    """Extract cleaned text, updated active section, headings, tables, and warnings."""
    warnings: list[str] = []
    raw_dict = page.get_text("dict")
    drawings = page.get_drawings()

    # 1. Extract tables on candidate pages only (avoids stalling on 20k-path plots)
    table_bboxes: list[tuple[float, float, float, float]] = []
    table_markdowns: list[tuple[float, str]] = []
    if _is_candidate_table_page(drawings):
        try:
            found_tables = page.find_tables()
            for tbl in found_tables.tables:
                extracted = tbl.extract()
                md = _table_to_markdown(extracted)
                if md:
                    tb = tuple(float(v) for v in tbl.bbox)
                    table_bboxes.append(tb)
                    table_markdowns.append((tb[1], md))
        except Exception as exc:
            warnings.append(f"Table extraction warning on page {page_num}: {exc}")

    # 2. Collect deduplicated lines and expand non-heading lines into spans
    raw_lines: list[dict[str, Any]] = []
    for block in raw_dict.get("blocks", []):
        if "lines" not in block:
            continue
        for line in block["lines"]:
            bbox = tuple(float(v) for v in line["bbox"])
            fmt_spans = _format_spans_with_superscripts(line.get("spans", []))
            if not fmt_spans:
                continue
            text = _join_row_spans(fmt_spans)
            max_size = max(sp["size"] for sp in fmt_spans)
            if not text:
                continue
            # Remove footer page numbers (bottom margin digits)
            if bbox[1] >= 712.0 and re.fullmatch(r"\d{1,4}", text):
                continue
            # Skip lines inside extracted table regions (will be emitted as Markdown table)
            if any(_bbox_inside(bbox, tb, pad=2.0) for tb in table_bboxes):
                continue
            raw_lines.append({"bbox": bbox, "text": text, "size": max_size, "spans": fmt_spans})

    # Deduplicate faux-bold / shadow duplicate lines
    dedup_lines: list[dict[str, Any]] = []
    for item in sorted(raw_lines, key=lambda x: (round(x["bbox"][1], 1), round(x["bbox"][0], 1))):
        if any(prev["text"] == item["text"] and _bboxes_close(prev["bbox"], item["bbox"], tol=5.5) for prev in dedup_lines):
            continue
        dedup_lines.append(item)

    if not dedup_lines and not table_markdowns:
        warnings.append(f"Empty or non-text page {page_num}.")
        return "", toc_section or active_section, [], [], warnings

    # Keep headings as single items; expand body/math lines into individual spans for fraction assembly
    heading_items: list[dict[str, Any]] = []
    math_spans: list[dict[str, Any]] = []
    for item in dedup_lines:
        if item["size"] >= 13.5:
            heading_items.append({
                "bbox": item["bbox"],
                "text": item["text"],
                "size": item["size"],
                "used": False,
            })
        else:
            for sp in item["spans"]:
                math_spans.append(dict(sp))

    # 3. Reconstruct stacked OpenOffice Math fractions at span level
    fraction_bars = _extract_fraction_bars(drawings)
    for bar in fraction_bars:
        bx0, by0, bx1, by1 = bar
        num_sp = [
            sp for sp in math_spans
            if not sp["used"]
            and (bx0 - 2.5) <= ((sp["bbox"][0] + sp["bbox"][2]) / 2.0) <= (bx1 + 2.5)
            and (by0 - 16.0) <= ((sp["bbox"][1] + sp["bbox"][3]) / 2.0) <= (by0 + 1.5)
        ]
        den_sp = [
            sp for sp in math_spans
            if not sp["used"]
            and (bx0 - 2.5) <= ((sp["bbox"][0] + sp["bbox"][2]) / 2.0) <= (bx1 + 2.5)
            and (by1 - 1.5) <= ((sp["bbox"][1] + sp["bbox"][3]) / 2.0) <= (by1 + 20.0)
        ]
        if not num_sp or not den_sp:
            continue

        num_txt = _join_row_spans(num_sp)
        den_txt = _join_row_spans(den_sp)
        if not num_txt or not den_txt:
            continue
        # Guard against matching normal prose lines
        if len(num_txt.split()) > 7 or len(den_txt.split()) > 10:
            continue

        for sp in num_sp + den_sp:
            sp["used"] = True

        num_expr = f"({num_txt})" if any(op in num_txt for op in ["+", "-", " "]) and not (num_txt.startswith("(") and num_txt.endswith(")")) and len(num_txt) > 3 else num_txt
        den_expr = f"({den_txt})" if any(op in den_txt for op in ["+", "-", " "]) and not (den_txt.startswith("(") and den_txt.endswith(")")) and len(den_txt) > 3 else den_txt
        frac_str = f"{num_expr} / {den_expr}"

        all_involved = num_sp + den_sp
        math_spans.append({
            "bbox": (
                min(sp["bbox"][0] for sp in all_involved),
                min(sp["bbox"][1] for sp in all_involved),
                max(sp["bbox"][2] for sp in all_involved),
                max(sp["bbox"][3] for sp in all_involved),
            ),
            "text": frac_str,
            "size": 11.0,
            "used": False,
        })

    # Reassemble unused spans into visual horizontal rows using y_mid clustering
    unused_spans = [sp for sp in math_spans if not sp["used"]]
    has_left_body = any(sp["bbox"][0] < 350.0 and len(sp["text"]) > 18 for sp in unused_spans)

    body_spans: list[dict[str, Any]] = []
    margin_spans: list[dict[str, Any]] = []
    for sp in unused_spans:
        if has_left_body and sp["bbox"][0] >= 432.0:
            margin_spans.append(sp)
        else:
            body_spans.append(sp)

    def _cluster_spans_into_rows(span_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not span_list:
            return []
        ordered = sorted(span_list, key=lambda s: ((s["bbox"][1] + s["bbox"][3]) / 2.0, s["bbox"][0]))
        rows: list[list[dict[str, Any]]] = []
        row_ymids: list[float] = []
        for sp in ordered:
            cy = (sp["bbox"][1] + sp["bbox"][3]) / 2.0
            # Do not merge a tall composite fraction into a neighbouring prose line
            if rows and abs(cy - row_ymids[-1]) <= 6.5:
                rows[-1].append(sp)
                row_ymids[-1] = sum((x["bbox"][1] + x["bbox"][3]) / 2.0 for x in rows[-1]) / len(rows[-1])
            else:
                rows.append([sp])
                row_ymids.append(cy)

        row_items: list[dict[str, Any]] = []
        for r in rows:
            txt = _join_row_spans(r)
            if not txt:
                continue
            row_items.append({
                "bbox": (
                    min(x["bbox"][0] for x in r),
                    min(x["bbox"][1] for x in r),
                    max(x["bbox"][2] for x in r),
                    max(x["bbox"][3] for x in r),
                ),
                "text": txt,
                "size": max(x["size"] for x in r),
            })
        return row_items

    merged_body = heading_items + _cluster_spans_into_rows(body_spans)
    merged_body.sort(key=lambda x: ((x["bbox"][1] + x["bbox"][3]) / 2.0, x["bbox"][0]))
    margin_lines = _cluster_spans_into_rows(margin_spans)

    # 4. Detect headings & update active section
    page_headings: list[str] = []
    current_section = toc_section or active_section
    for ln in merged_body:
        txt = ln["text"].strip()
        sz = ln["size"]
        # Clean duplicated chapter number like "1 1 Fundamentals" -> "Chapter 1: Fundamentals"
        if sz >= 24.0:
            m = re.match(r"^(\d+)\s+\1\s+(.+)$", txt)
            if m:
                txt = f"Chapter {m.group(1)}: {m.group(2)}"
                ln["text"] = txt
            page_headings.append(txt)
            current_section = txt
        elif sz >= 13.5 and len(txt) <= 90:
            page_headings.append(txt)
            if sz >= 16.0 or re.match(r"^\d+\.\d+\s+", txt):
                current_section = txt
            elif current_section:
                current_section = f"{current_section.split(' — ')[0]} — {txt}"
            else:
                current_section = txt

    # 5. Build readable text with paragraph breaks and interleaved tables
    items_for_output: list[tuple[float, str, bool]] = []
    for ln in merged_body:
        items_for_output.append((ln["bbox"][1], ln["text"], ln["size"] >= 13.5))
    for ty, tmd in table_markdowns:
        items_for_output.append((ty, f"\n{tmd}\n", True))
    items_for_output.sort(key=lambda x: x[0])

    paragraphs: list[str] = []
    current_para: list[str] = []
    prev_y: float | None = None

    for y, txt, is_block in items_for_output:
        if is_block:
            if current_para:
                paragraphs.append(" ".join(current_para))
                current_para = []
            paragraphs.append(txt.strip())
            prev_y = y
            continue

        if prev_y is not None and (y - prev_y) > 19.0 and current_para:
            paragraphs.append(" ".join(current_para))
            current_para = []

        # Keep equation lines and bullet items on separate lines
        is_equation_or_bullet = (
            txt.startswith("•")
            or txt.startswith("Where")
            or bool(re.match(r"^[A-Za-z][A-Za-z0-9_]*\s*=", txt))
            or bool(re.search(r"\(\d+\.\d+\)\s*$", txt))
            or bool(re.match(r"^\d+\.\s+", txt))
        )
        if is_equation_or_bullet:
            if current_para:
                paragraphs.append(" ".join(current_para))
                current_para = []
            paragraphs.append(txt)
        else:
            current_para.append(txt)
        prev_y = y

    if current_para:
        paragraphs.append(" ".join(current_para))

    # Append meaningful right-margin Figure captions (ignore 1-2 char diagram tick labels)
    margin_lines.sort(key=lambda x: (round(x["bbox"][1], 1), round(x["bbox"][0], 1)))
    caption_parts: list[str] = []
    in_caption = False
    for mln in margin_lines:
        mt = mln["text"].strip()
        if re.match(r"^(Figure|Table)\s+\d+", mt, re.IGNORECASE):
            in_caption = True
            caption_parts.append(mt)
        elif in_caption and len(mt) > 2:
            caption_parts.append(mt)
            if mt.endswith("."):
                in_caption = False
        else:
            in_caption = False

    if caption_parts:
        paragraphs.append("[Figures/Captions] " + " ".join(caption_parts))

    final_text = "\n\n".join(p for p in paragraphs if p.strip())
    return final_text, current_section, page_headings, [md for _, md in table_markdowns], warnings


def extract_pdf(pdf_path: Path) -> list[ExtractedPage]:
    """Extract all pages from a single textbook PDF preserving 1-based PDF page numbers."""
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    title = _extract_document_title(doc, pdf_path.name)
    doc_id = _slugify(title.split(":")[0])
    toc_map = _build_toc_section_map(doc)

    logger.info("Extracting %s (%s, %d pages)", pdf_path.name, title, total_pages)
    extracted_pages: list[ExtractedPage] = []
    active_section = "Front Matter"

    for idx in range(total_pages):
        page_num = idx + 1  # Strict 1-based PDF page number
        if page_num % 100 == 0:
            logger.info("%s: processed %d/%d pages", pdf_path.name, page_num, total_pages)
        page = doc[idx]
        toc_sec = toc_map.get(page_num)
        text, active_section, headings, tables, warnings = _extract_page_content(
            page=page,
            page_num=page_num,
            active_section=active_section,
            toc_section=toc_sec,
        )
        for w in warnings:
            logger.warning("%s: %s", pdf_path.name, w)

        extracted_pages.append(
            ExtractedPage(
                document_id=doc_id,
                document_title=title,
                source_filename=pdf_path.name,
                pdf_page=page_num,
                total_pages=total_pages,
                section=active_section,
                headings=headings,
                tables=tables,
                text=text,
                warnings=warnings,
            )
        )

    doc.close()
    return extracted_pages


def extract_all_pdfs(
    raw_dir: Path | None = None,
    output_path: Path | None = None,
) -> list[ExtractedPage]:
    """Extract all PDFs in data/raw/ and write page records to pages.jsonl."""
    settings = get_settings()
    raw_dir = raw_dir or settings.raw_data_dir
    output_path = output_path or settings.pages_path

    pdf_files = sorted(raw_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {raw_dir}")

    all_pages: list[ExtractedPage] = []
    for pdf_path in pdf_files:
        all_pages.extend(extract_pdf(pdf_path))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in all_pages:
            f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    logger.info("Saved %d extracted pages to %s", len(all_pages), output_path)
    return all_pages


if __name__ == "__main__":
    pages = extract_all_pdfs()
    print(f"Total extracted pages: {len(pages)}")
