import os
import pymupdf


def load_document(file_path: str) -> list[dict]:
    """Reads a PDF (via PyMuPDF) or TXT file and returns non-empty pages with metadata."""
    filename = os.path.basename(file_path)
    ext = os.path.splitext(filename)[1].lower()

    # Block 1: Parse PDF page-by-page using PyMuPDF
    if ext == ".pdf":
        with pymupdf.open(file_path) as doc:
            return [
                {"text": text, "source": filename, "page": i}
                for i, page in enumerate(doc, start=1)
                if (text := page.get_text("text").strip())
            ]

    # Block 2: Parse plain TXT file as a single page
    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().strip()
        return [{"text": text, "source": filename, "page": 1}] if text else []

    raise ValueError(f"Unsupported file type: {ext}")


def chunk_pages(pages: list[dict], chunk_size: int = 500, chunk_overlap: int = 100) -> list[dict]:
    """Slices extracted pages into overlapping chunks while snapping to natural text breaks."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    all_chunks = []

    for page_data in pages:
        text, start = page_data["text"], 0

        # Block 1: Slide a window across the page text with overlap
        while start < len(text):
            end = min(start + chunk_size, len(text))

            # Block 2: Look backward from 'end' to avoid cutting mid-sentence or mid-word
            if end < len(text):
                for sep in ("\n\n", "\n", ". ", " "):
                    pos = text.rfind(sep, start + chunk_size // 2, end)
                    if pos != -1:
                        end = pos + len(sep)
                        break

            # Block 3: Save non-empty chunk with sequential chunk_id + source/page metadata
            if chunk := text[start:end].strip():
                all_chunks.append({
                    "chunk_id": len(all_chunks),
                    "text": chunk,
                    "source": page_data["source"],
                    "page": page_data["page"]
                })

            if end >= len(text):
                break
            start = max(start + 1, end - chunk_overlap)

    return all_chunks