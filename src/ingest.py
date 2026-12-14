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


def read_sections(path, headings, max_words):
    section = "Overview"
    units = []
    with pymupdf.open(path) as document:
        for page in document:
            page_number = page.number + 1
            blocks = [block[4] for block in page.get_text("blocks", sort=True) if block[6] == 0]
            if not any(block.strip() for block in blocks):
                raise ValueError(f"{path.name}, page {page_number} has no extractable text. OCR may be needed.")
            for block in blocks:
                lines = [line.strip() for line in block.splitlines() if line.strip()]
                paragraph = []
                for line in lines:
                    if line in headings:
                        if paragraph:
                            units.extend((text, page_number) for text in split_recursively(" ".join(paragraph), max_words))
                            paragraph.clear()
                        if units:
                            yield section, units
                            units = []
                        section = line
                    else:
                        paragraph.append(line)
                if paragraph:
                    units.extend((text, page_number) for text in split_recursively(" ".join(paragraph), max_words))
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
        for section, units in read_sections(path, set(config["section_headings"]), max_words):
            for unit_group in pack_chunks(units, max_words, overlap_words):
                number += 1
                text = "\n\n".join(unit[0] for unit in unit_group)
                records.append({
                    "id": f"{source}#{number:03d}", "source": source, "section": section,
                    "pages": sorted({unit[1] for unit in unit_group}),
                    "word_count": len(text.split()), "text": text,
                })

    output = root / config["output_dir"] / "chunks.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n", encoding="utf-8")
    for source, count in Counter(record["source"] for record in records).items():
        print(f"{source}: {count} chunks")
    print(f"Wrote {len(records)} chunks to {output}")


if __name__ == "__main__":
    main()
