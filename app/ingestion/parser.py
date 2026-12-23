import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
import pymupdf4llm
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE


@dataclass(slots=True)
class RawExtractedImage:
    page_number: int
    image_bytes: bytes
    ext: str = "png"


@dataclass(slots=True)
class ParsedPage:
    page_number: int
    markdown: str
    images: list[RawExtractedImage] = field(default_factory=list)


@dataclass(slots=True)
class ParsedDocument:
    file_name: str
    file_type: str
    pages: list[ParsedPage]


def _table_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    clean_rows = [[cell.replace("\n", " ").strip() for cell in row] for row in rows]
    col_count = max(len(r) for r in clean_rows)
    padded = [r + [""] * (col_count - len(r)) for r in clean_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def _parse_pdf(file_path: Path) -> ParsedDocument:
    page_chunks = pymupdf4llm.to_markdown(str(file_path), page_chunks=True)
    doc = pymupdf.open(str(file_path))
    pages: list[ParsedPage] = []

    try:
        for idx, page_obj in enumerate(doc):
            page_num = idx + 1
            md_text = ""
            if idx < len(page_chunks) and isinstance(page_chunks[idx], dict):
                md_text = str(page_chunks[idx].get("text", "")).strip()
            if not md_text:
                md_text = page_obj.get_text("text").strip()

            extracted_images: list[RawExtractedImage] = []
            seen_xrefs: set[int] = set()
            for img_info in page_obj.get_images(full=True):
                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    img_dict = doc.extract_image(xref)
                    if img_dict and img_dict.get("image"):
                        extracted_images.append(
                            RawExtractedImage(
                                page_number=page_num,
                                image_bytes=img_dict["image"],
                                ext=str(img_dict.get("ext", "png")),
                            )
                        )
                except Exception:
                    continue

            pages.append(
                ParsedPage(page_number=page_num, markdown=md_text, images=extracted_images)
            )
    finally:
        doc.close()

    return ParsedDocument(file_name=file_path.name, file_type="pdf", pages=pages)


def _docx_paragraph_to_md(para: Paragraph) -> str:
    text = para.text.strip()
    if not text:
        return ""
    style_name = (para.style.name or "").lower() if para.style else ""
    if style_name.startswith("heading"):
        digits = "".join(ch for ch in style_name if ch.isdigit())
        level = min(max(int(digits) if digits else 1, 1), 6)
        return f"{'#' * level} {text}"
    if "list" in style_name or "bullet" in style_name:
        return f"- {text}"
    return text


def _parse_docx(file_path: Path) -> ParsedDocument:
    doc = DocxDocument(str(file_path))
    lines: list[str] = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            md_line = _docx_paragraph_to_md(para)
            if md_line:
                lines.append(md_line)
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            rows = [[cell.text for cell in row.cells] for row in tbl.rows]
            md_table = _table_to_markdown(rows)
            if md_table:
                lines.append(md_table)

    images: list[RawExtractedImage] = []
    for rel in doc.part.rels.values():
        if "image" in rel.reltype:
            try:
                blob = rel.target_part.blob
                ext = Path(str(rel.target_ref)).suffix.lstrip(".") or "png"
                images.append(RawExtractedImage(page_number=1, image_bytes=blob, ext=ext))
            except Exception:
                continue

    pages = [ParsedPage(page_number=1, markdown="\n\n".join(lines), images=images)]
    return ParsedDocument(file_name=file_path.name, file_type="docx", pages=pages)


def _collect_pptx_shape_images(shape, page_num: int, out: list[RawExtractedImage]) -> None:
    if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
        try:
            out.append(
                RawExtractedImage(
                    page_number=page_num,
                    image_bytes=shape.image.blob,
                    ext=shape.image.ext or "png",
                )
            )
        except Exception:
            pass
    elif shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for sub_shape in shape.shapes:
            _collect_pptx_shape_images(sub_shape, page_num, out)


def _parse_pptx(file_path: Path) -> ParsedDocument:
    prs = Presentation(str(file_path))
    pages: list[ParsedPage] = []

    for idx, slide in enumerate(prs.slides, start=1):
        blocks: list[str] = []
        images: list[RawExtractedImage] = []
        title_text = ""

        if slide.shapes.title and slide.shapes.title.text.strip():
            title_text = slide.shapes.title.text.strip()
            blocks.append(f"# {title_text}")

        for shape in slide.shapes:
            _collect_pptx_shape_images(shape, idx, images)
            if shape == slide.shapes.title:
                continue
            if shape.has_text_frame:
                for p in shape.text_frame.paragraphs:
                    txt = p.text.strip()
                    if not txt:
                        continue
                    indent = "  " * min(p.level or 0, 3)
                    blocks.append(f"{indent}- {txt}" if p.level else txt)
            elif shape.has_table:
                rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
                md_table = _table_to_markdown(rows)
                if md_table:
                    blocks.append(md_table)

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                blocks.append(f"> Speaker Notes: {notes}")

        pages.append(
            ParsedPage(page_number=idx, markdown="\n\n".join(blocks).strip(), images=images)
        )

    return ParsedDocument(file_name=file_path.name, file_type="pptx", pages=pages)


def _parse_markdown(file_path: Path) -> ParsedDocument:
    text = file_path.read_text(encoding="utf-8")
    page_splits = re.split(r"<!--\s*PAGE\s+(\d+)\s*-->", text)
    if len(page_splits) >= 3:
        pages: list[ParsedPage] = []
        i = 1
        while i < len(page_splits) - 1:
            page_num = int(page_splits[i])
            body = page_splits[i + 1].strip()
            pages.append(ParsedPage(page_number=page_num, markdown=body))
            i += 2
        if pages:
            return ParsedDocument(file_name=file_path.name, file_type="md", pages=pages)

    return ParsedDocument(
        file_name=file_path.name,
        file_type="md",
        pages=[ParsedPage(page_number=1, markdown=text.strip())],
    )


def parse_document(file_path: str | Path) -> ParsedDocument:
    """Parse PDF, DOCX, PPTX, or MD file into normalized page-level Markdown."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    ext = path.suffix.lower()
    if ext == ".pdf":
        return _parse_pdf(path)
    if ext == ".docx":
        return _parse_docx(path)
    if ext == ".pptx":
        return _parse_pptx(path)
    if ext in {".md", ".markdown"}:
        return _parse_markdown(path)
    raise ValueError(f"Unsupported file format: {ext}. Supported: .pdf, .docx, .pptx, .md")


def save_parsed_markdown(
    parsed_doc: ParsedDocument,
    output_dir: str | Path,
    course_code: str,
) -> Path:
    """Save combined Markdown with <!-- PAGE N --> markers for debugging and re-chunking."""
    target_dir = Path(output_dir) / course_code
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(parsed_doc.file_name).stem
    out_path = target_dir / f"{stem}.md"

    parts = [
        f"<!-- PAGE {page.page_number} -->\n\n{page.markdown}"
        for page in parsed_doc.pages
        if page.markdown.strip()
    ]
    out_path.write_text("\n\n---\n\n".join(parts), encoding="utf-8")
    return out_path
