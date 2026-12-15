"""Extract local PDFs and write section-aware recursive chunks for indexing."""

import json
import re
from collections import Counter
from pathlib import Path

import pymupdf
import yaml


SENTENCE_BREAK = re.compile(r'(?<!\b[A-Z]\.)(?<!\bMr\.)(?<!\bDr\.)(?<=[.!?])\s+(?=[A-Z"“])')
CLAUSE_BREAK = re.compile(r"(?<=[;:])\s+")
SPLIT_BOUNDARIES = (SENTENCE_BREAK, CLAUSE_BREAK)


def split_recursively(text, max_words, boundaries=SPLIT_BOUNDARIES):
    """Keep text intact when it fits, then try progressively smaller boundaries."""
    words = text.split()
    if len(words) <= max_words:
        yield text
        return
    if boundaries:
        boundary, *remaining = boundaries
        for part in boundary.split(text):
            yield from split_recursively(part, max_words, remaining)
        return
    for start in range(0, len(words), max_words):
        yield " ".join(words[start:start + max_words])


def page_blocks(page, *, ocr=False, tables=False, column_split=None):
    blocks = page.get_text("blocks", sort=True)
    if not any(block[6] == 0 and block[4].strip() for block in blocks) and ocr:
        text_page = page.get_textpage_ocr(full=True)
        blocks = page.get_text("blocks", sort=True, textpage=text_page)
    entries = [(pymupdf.Rect(block[:4]), block[4]) for block in blocks if block[6] == 0 and block[4].strip()]
    if tables:
        for table in page.find_tables().tables:
            box = pymupdf.Rect(table.bbox)
            entries = [(rect, text) for rect, text in entries if not box.contains(rect)]
            entries.append((box, table.to_markdown()))
    if column_split is not None:
        # Full-width blocks divide bands so headings precede both columns.
        bands, pending = [], []
        for entry in sorted(entries, key=lambda item: item[0].y0):
            box, _ = entry
            if box.x0 < column_split < box.x1:
                bands.extend(sorted(pending, key=lambda item: (item[0].x0 >= column_split, item[0].y0)))
                pending.clear()
                bands.append(entry)
            else:
                pending.append(entry)
        entries = bands + sorted(pending, key=lambda item: (item[0].x0 >= column_split, item[0].y0))
    elif tables:
        entries.sort(key=lambda item: (item[0].y0, item[0].x0))
    return entries


def clean_paragraph(lines):
    text = " ".join(lines).replace("\u00ad ", "").replace("\u00ad", "")
    return re.sub(r"(?<=\w)-\s+(?=[a-z])", "-", text)


def read_sections(path, headings, max_words, **layout):
    section = "Overview"
    units = []
    with pymupdf.open(path) as document:
        pages = []
        margins = Counter()
        for page in document:
            entries = page_blocks(page, **layout)
            boundary = {text.strip() for box, text in entries
                        if (box.y1 <= page.rect.height * 0.08 or box.y0 >= page.rect.height * 0.92)
                        and len(text.strip().splitlines()) == 1}
            margins.update(boundary)
            pages.append((entries, boundary))
        repeated = {text for text, count in margins.items() if count >= max(2, len(pages) // 2 + 1)} - headings
        for page_number, (entries, boundary) in enumerate(pages, 1):
            if not entries:
                raise ValueError(f"{path.name}, page {page_number} has no extractable text. OCR may be needed.")
            page_height = document[page_number - 1].rect.height
            for box, block in entries:
                if block.strip() in boundary & repeated and (box.y1 <= page_height * 0.08 or box.y0 >= page_height * 0.92):
                    continue
                if layout.get("tables") and block.lstrip().startswith("|"):
                    units.extend((text, page_number) for text in split_recursively(block.strip(), max_words))
                    continue
                lines = [line.strip() for line in block.splitlines() if line.strip()]
                paragraph = []
                for line in lines:
                    if line in headings:
                        if paragraph:
                            units.extend((text, page_number) for text in split_recursively(clean_paragraph(paragraph), max_words))
                            paragraph.clear()
                        if units:
                            yield section, units
                            units = []
                        section = line
                    else:
                        paragraph.append(line)
                if paragraph:
                    units.extend((text, page_number) for text in split_recursively(clean_paragraph(paragraph), max_words))
    if units:
        yield section, units


def pack_chunks(units, max_words, overlap_words):
    chunk = []
    words = 0
    for text, page in units:
        count = len(text.split())
        if chunk and words + count > max_words:
            yield chunk
            tail = SENTENCE_BREAK.split(chunk[-1][0])[-1]
            tail_words = len(tail.split())
            chunk = [(tail, chunk[-1][1])] if tail_words <= overlap_words and tail_words + count <= max_words else []
            words = tail_words if chunk else 0
        chunk.append((text, page))
        words += count
    if chunk:
        yield chunk


def main():
    config_path = Path(__file__).with_name("config.yaml")
    root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    max_words, overlap_words = config["chunk_max_words"], config["chunk_overlap_words"]
    if not 0 <= overlap_words < max_words:
        raise ValueError("Chunk limits must satisfy 0 <= overlap < maximum.")
    sources = sorted((root / config["documents_dir"]).rglob("*.pdf"))
    if not sources:
        raise FileNotFoundError("No PDFs found in the configured documents directory.")

    records = []
    for path in sources:
        source = path.relative_to(root).as_posix()
        number = 0
        for section, units in read_sections(
            path, set(config["section_headings"]), max_words,
            ocr=config.get("ocr_scanned_pages", False), tables=config.get("extract_tables", False),
            column_split=config.get("column_split"),
        ):
            for unit_group in pack_chunks(units, max_words, overlap_words):
                number += 1
                text = "\n\n".join(unit[0] for unit in unit_group)
                records.append({
                    "id": f"{source}#{number:03d}", "source": source, "section": section,
                    "pages": sorted({unit[1] for unit in unit_group}),
                    "word_count": len(text.split()), "text": text,
                })

    unique = {}
    for record in records:
        key = (record["source"], record["section"], record["text"])
        if key in unique:
            saved = unique[key]
            saved["pages"] = sorted(set(saved["pages"]) | set(record["pages"]))
        else:
            unique[key] = record
    records = list(unique.values())
    output = root / config["output_dir"] / "chunks.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n", encoding="utf-8")
    for source, count in Counter(record["source"] for record in records).items():
        print(f"{source}: {count} chunks")
    print(f"Wrote {len(records)} chunks to {output}")


if __name__ == "__main__":
    main()
