import re
from dataclasses import dataclass, field
from typing import Callable, Literal

from app.ingestion.parser import ParsedDocument
from app.ingestion.vector_builder import get_embedder

ContentType = Literal["text", "heading", "list", "table", "code", "diagram_ocr"]

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_DIAGRAM_START_RE = re.compile(r"^<!--\s*DIAGRAM_OCR_START\b.*?-->$")
_DIAGRAM_END_RE = re.compile(r"^<!--\s*DIAGRAM_OCR_END\s*-->$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*$")


@dataclass(slots=True)
class ChunkDraft:
    chunk_index: int
    page_number: int
    section_path: str | None
    content_type: ContentType
    token_count: int
    raw_content: str
    embedding_text: str | None
    is_parent: bool = False
    parent_local_idx: int | None = None
    metadata_json: dict = field(default_factory=dict)


E5_MAX_TOKENS = 512  # includes <s> and </s>
_MAX_HEADER_TOKENS = 160  # longest header we let eat into the E5 window
_MAX_SECTION_PATH_CHARS = 512  # chunks.section_path column size


def count_e5_tokens(text: str) -> int:
    """Exact token count, special tokens included, as the E5 model will see `text`."""
    tokenizer = get_embedder().model.tokenizer
    return len(tokenizer(text, truncation=False, verbose=False)["input_ids"])


def _format_embedding_text(
    raw_content: str,
    course_name: str,
    section_path: str | None,
) -> str:
    if section_path:
        header = f"[Môn: {course_name} | Mục: {section_path}]"
    else:
        header = f"[Môn: {course_name}]"
    return f"passage: {header}\n{raw_content}"


def _header_path(
    course_name: str,
    section_path: str | None,
    token_counter: Callable[[str], int],
) -> str | None:
    """Section path for the header; very long paths lose their outermost headings."""
    path = section_path
    while path and token_counter(_format_embedding_text("", course_name, path)) > _MAX_HEADER_TOKENS:
        if " > " in path:
            path = path.split(" > ", 1)[1]
        else:
            path = path[: len(path) // 2]
    return path


def _hard_split(text: str, fits: Callable[[str], bool]) -> list[str]:
    """Last resort: halve at the newline or space nearest the middle until each part fits."""
    if len(text) < 2 or fits(text):
        return [text]
    mid = len(text) // 2
    cut = mid
    for sep in ("\n", " "):
        found = [i for i in (text.rfind(sep, 0, mid), text.find(sep, mid)) if i > 0]
        if found:
            cut = min(found, key=lambda i: abs(i - mid))
            break
    parts = [text[:cut].rstrip(), text[cut:].lstrip("\n")]
    return [piece for part in parts if part.strip() for piece in _hard_split(part, fits)]


def _split_block(
    content_type: ContentType,
    text: str,
    fits: Callable[[str], bool],
) -> list[str]:
    """Split a block that exceeds E5's window, keeping code fences and OCR labels on every part."""
    if fits(text):
        return [text]

    lines = text.splitlines()
    prefix, suffix = "", ""
    if content_type == "code" and lines and lines[0].strip().startswith("```"):
        prefix = lines.pop(0) + "\n"
        if lines and lines[-1].strip().startswith("```"):
            lines.pop()
        suffix = "\n```"
    elif content_type == "diagram_ocr" and len(lines) > 1 and lines[0].endswith("]:"):
        prefix = lines.pop(0) + "\n"
    elif content_type == "table" and len(lines) > 2:
        prefix = "\n".join(lines[:2]) + "\n"
        lines = lines[2:]

    def _wrap(body: str) -> str:
        return f"{prefix}{body}{suffix}"

    if not fits(_wrap("x")):  # the wrapper alone is too long to repeat
        return _hard_split(text, fits)

    parts: list[str] = []
    buf: list[str] = []
    for line in lines:
        if buf and not fits(_wrap("\n".join(buf + [line]))):
            parts.append("\n".join(buf))
            buf = []
        buf.append(line)
    if buf:
        parts.append("\n".join(buf))

    return [
        _wrap(piece)
        for part in parts
        if part.strip()
        for piece in _hard_split(part, lambda body: fits(_wrap(body)))
    ]


@dataclass(slots=True)
class _SectionNode:
    level: int
    title: str
    section_path: str
    lines: list[str] = field(default_factory=list)
    children: list["_SectionNode"] = field(default_factory=list)

    def full_markdown(self) -> str:
        parts: list[str] = []
        if self.lines:
            parts.append("\n".join(self.lines).strip())
        for child in self.children:
            child_md = child.full_markdown()
            if child_md:
                parts.append(child_md)
        return "\n\n".join(p for p in parts if p).strip()


def _join_path(heading_stack: list[tuple[int, str]]) -> str:
    path = " > ".join(title for _, title in heading_stack)
    while len(path) > _MAX_SECTION_PATH_CHARS and " > " in path:
        path = path.split(" > ", 1)[1]
    return path[-_MAX_SECTION_PATH_CHARS:]


def _build_section_tree(
    markdown: str,
    heading_stack: list[tuple[int, str]],
) -> list[_SectionNode]:
    """Build a tree of Markdown sections for one page by #, ##, ###...

    `heading_stack` holds the (level, title) headings still open from earlier
    pages and is updated in place, so text before the first heading of a page
    stays in its section.
    """
    root_nodes: list[_SectionNode] = []
    stack: list[_SectionNode] = []
    preamble_lines: list[str] = []
    in_code_fence = False
    in_diagram = False
    carried_level = heading_stack[-1][0] if heading_stack else 0
    carried_path = _join_path(heading_stack)

    def _flush_preamble() -> None:
        if preamble_lines and any(line.strip() for line in preamble_lines):
            root_nodes.append(
                _SectionNode(
                    level=carried_level,
                    title="",
                    section_path=carried_path,
                    lines=list(preamble_lines),
                )
            )
            preamble_lines.clear()

    for line in markdown.splitlines():
        stripped = line.strip()
        if _DIAGRAM_START_RE.match(stripped):
            in_diagram = True
        elif _DIAGRAM_END_RE.match(stripped):
            in_diagram = False
        elif stripped.startswith("```") and not in_diagram:
            in_code_fence = not in_code_fence

        # "#" lines inside code or OCR text are not headings
        heading_match = None if in_code_fence or in_diagram else _HEADING_RE.match(stripped)
        if heading_match:
            _flush_preamble()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            while stack and stack[-1].level >= level:
                stack.pop()
            node = _SectionNode(
                level=level, title=title, section_path=_join_path(heading_stack), lines=[line]
            )
            if stack:
                stack[-1].children.append(node)
            else:
                root_nodes.append(node)
            stack.append(node)
        else:
            if stack:
                stack[-1].lines.append(line)
            else:
                preamble_lines.append(line)

    _flush_preamble()
    return root_nodes


def _extract_atomic_blocks(text: str) -> list[tuple[ContentType, str]]:
    """Split section text into atomic blocks: code, table, diagram_ocr, list, text."""
    lines = text.splitlines()
    blocks: list[tuple[ContentType, str]] = []
    buf: list[str] = []
    i = 0

    def _flush_buf() -> None:
        chunk_text = "\n".join(buf).strip()
        buf.clear()
        if not chunk_text:
            return
        non_empty = [ln.strip() for ln in chunk_text.splitlines() if ln.strip()]
        if non_empty and all(ln.startswith(("- ", "* ", "+ ")) or re.match(r"^\d+\.\s", ln) for ln in non_empty):
            blocks.append(("list", chunk_text))
        elif len(non_empty) == 1 and _HEADING_RE.match(non_empty[0]):
            blocks.append(("heading", chunk_text))
        else:
            blocks.append(("text", chunk_text))

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # 1. Fenced code block
        if stripped.startswith("```"):
            _flush_buf()
            code_lines = [line]
            i += 1
            while i < len(lines):
                code_lines.append(lines[i])
                if lines[i].strip().startswith("```"):
                    i += 1
                    break
                i += 1
            blocks.append(("code", "\n".join(code_lines).strip()))
            continue

        # 2. Diagram OCR block
        if _DIAGRAM_START_RE.match(stripped):
            _flush_buf()
            diag_lines: list[str] = []
            i += 1
            while i < len(lines):
                if _DIAGRAM_END_RE.match(lines[i].strip()):
                    i += 1
                    break
                diag_lines.append(lines[i])
                i += 1
            diag_text = "\n".join(diag_lines).strip()
            if diag_text:
                blocks.append(("diagram_ocr", diag_text))
            continue

        # 3. Markdown table block
        if (
            "|" in stripped
            and i + 1 < len(lines)
            and _TABLE_SEP_RE.match(lines[i + 1].strip())
        ):
            _flush_buf()
            tbl_lines = [lines[i], lines[i + 1]]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                tbl_lines.append(lines[i])
                i += 1
            blocks.append(("table", "\n".join(tbl_lines).strip()))
            continue

        buf.append(line)
        i += 1

    _flush_buf()
    return blocks


def _split_large_table(
    table_md: str,
    max_tokens: int,
    token_counter: Callable[[str], int],
) -> list[str]:
    """Split oversized Markdown table while repeating header + separator on every chunk."""
    lines = [ln for ln in table_md.splitlines() if ln.strip()]
    if len(lines) <= 3 or token_counter(table_md) <= max_tokens:
        return [table_md]

    header_block = [lines[0], lines[1]]
    header_tokens = token_counter("\n".join(header_block))
    row_budget = max(max_tokens - header_tokens, 80)

    chunks: list[str] = []
    cur_rows: list[str] = []
    cur_tokens = 0

    for row in lines[2:]:
        row_t = token_counter(row)
        if cur_rows and cur_tokens + row_t > row_budget:
            chunks.append("\n".join(header_block + cur_rows))
            cur_rows = [row]
            cur_tokens = row_t
        else:
            cur_rows.append(row)
            cur_tokens += row_t

    if cur_rows:
        chunks.append("\n".join(header_block + cur_rows))
    return chunks


def _sliding_window_split(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    token_counter: Callable[[str], int],
) -> list[str]:
    """Split long text using natural boundaries (\n\n -> \n -> '. ' -> space) with overlap."""
    if token_counter(text) <= max_tokens:
        return [text]

    # Split into natural segments keeping separators
    segments = re.split(r"(\n\n|\n|(?<=[.!?])\s+)", text)
    units: list[str] = []
    buf = ""
    for seg in segments:
        if seg in {"\n\n", "\n"} or re.fullmatch(r"\s+", seg or ""):
            if buf:
                units.append(buf)
                buf = ""
        elif seg:
            if token_counter(seg) > max_tokens:
                if buf:
                    units.append(buf)
                    buf = ""
                # Hard-split overly long single sentence by words
                words = seg.split()
                word_buf: list[str] = []
                for w in words:
                    candidate = " ".join(word_buf + [w])
                    if word_buf and token_counter(candidate) > max_tokens:
                        units.append(" ".join(word_buf))
                        word_buf = [w]
                    else:
                        word_buf.append(w)
                if word_buf:
                    units.append(" ".join(word_buf))
            else:
                buf = seg
    if buf:
        units.append(buf)

    chunks: list[str] = []
    cur_units: list[str] = []

    for unit in units:
        candidate = "\n\n".join(cur_units + [unit]).strip()
        if cur_units and token_counter(candidate) > max_tokens:
            chunks.append("\n\n".join(cur_units).strip())
            # Build overlap tail from previous chunk units
            overlap_units: list[str] = []
            for prev_u in reversed(cur_units):
                test_overlap = "\n\n".join([prev_u] + overlap_units)
                if overlap_units and token_counter(test_overlap) > overlap_tokens:
                    break
                overlap_units.insert(0, prev_u)
                if token_counter(test_overlap) >= overlap_tokens:
                    break
            cur_units = overlap_units + [unit]
            while len(cur_units) > 1 and token_counter("\n\n".join(cur_units)) > max_tokens:
                cur_units.pop(0)
        else:
            cur_units.append(unit)

    if cur_units:
        chunks.append("\n\n".join(cur_units).strip())
    return [c for c in chunks if c]


def _chunk_section_node(
    node: _SectionNode,
    max_tokens: int,
    overlap_tokens: int,
    token_counter: Callable[[str], int],
    course_name: str,
) -> list[tuple[str | None, ContentType, str]]:
    """Hierarchical splitting: whole section -> child headings -> atomic blocks + sliding window."""
    chunk_size = max_tokens
    full_md = node.full_markdown()
    if not full_md:
        return []

    sec_path = node.section_path or None
    header_path = _header_path(course_name, sec_path, token_counter)
    # Room left for content once the "passage: " prefix, header and special tokens are counted
    hard_limit = E5_MAX_TOKENS - token_counter(_format_embedding_text("", course_name, header_path))
    max_tokens = min(max_tokens, hard_limit)

    # 1. If the entire heading section fits within chunk_size AND has no special atomic splits needed
    if token_counter(full_md) <= max_tokens and not node.children:
        blocks = _extract_atomic_blocks(full_md)
        if len(blocks) == 1:
            return [(sec_path, blocks[0][0], blocks[0][1])]
        # Keep short pure-text/heading/list section together if no code/table/diagram blocks
        if all(b_type in {"text", "heading", "list"} for b_type, _ in blocks):
            return [(sec_path, "text", full_md)]

    results: list[tuple[str | None, ContentType, str]] = []

    # 2. Process own lines before child headings
    own_text = "\n".join(node.lines).strip()
    if own_text:
        for b_type, b_text in _extract_atomic_blocks(own_text):
            if b_type == "table":
                for tbl_part in _split_large_table(b_text, max_tokens, token_counter):
                    results.append((sec_path, "table", tbl_part))
            elif b_type in {"code", "diagram_ocr"}:
                # Stay atomic unless E5 would truncate them
                fits = lambda t: token_counter(t) <= hard_limit
                for piece in _split_block(b_type, b_text, fits):
                    results.append((sec_path, b_type, piece))
            else:
                for piece in _sliding_window_split(b_text, max_tokens, overlap_tokens, token_counter):
                    results.append((sec_path, b_type, piece))

    # 3. Recurse into child headings (##, ###, ...)
    for child in node.children:
        child_md = child.full_markdown()
        if child_md:
            # The child recomputes its own budget: its header is longer than ours
            results.extend(
                _chunk_section_node(child, chunk_size, overlap_tokens, token_counter, course_name)
            )

    return results


def chunk_document(
    parsed_doc: ParsedDocument,
    course_name: str,
    chunk_size_tokens: int = 400,
    chunk_overlap_tokens: int = 70,
    enable_parent_child: bool = True,
    token_counter: Callable[[str], int] = count_e5_tokens,
) -> list[ChunkDraft]:
    """Chunk a ParsedDocument using heading-aware splitting, atomic blocks, overlap, and E5 prefix.

    Each draft's `token_count` is the size of its full E5 input (prefix, header,
    content, special tokens). No `embedding_text` exceeds `E5_MAX_TOKENS`.
    """
    drafts: list[ChunkDraft] = []
    next_idx = 0
    heading_stack: list[tuple[int, str]] = []

    def _embedding_text(content: str, section_path: str | None) -> str:
        header_path = _header_path(course_name, section_path, token_counter)
        return _format_embedding_text(content, course_name, header_path)

    for page in parsed_doc.pages:
        page_md = page.markdown.strip()
        if not page_md:
            continue

        if parsed_doc.file_type == "pptx":
            heading_stack.clear()  # slides are self-contained
        sections = _build_section_tree(page_md, heading_stack)
        for sec in sections:
            sec_pieces = _chunk_section_node(
                sec,
                max_tokens=chunk_size_tokens,
                overlap_tokens=chunk_overlap_tokens,
                token_counter=token_counter,
                course_name=course_name,
            )
            # Separators and sentencepiece boundaries can add a few tokens: check the real input
            sec_pieces = [
                (path, c_type, part)
                for path, c_type, text in sec_pieces
                for part in _split_block(
                    c_type,
                    text,
                    lambda t, p=path: token_counter(_embedding_text(t, p)) <= E5_MAX_TOKENS,
                )
            ]
            if not sec_pieces:
                continue

            parent_idx: int | None = None
            sec_full = sec.full_markdown()
            # Create a parent chunk when a section splits into multiple child chunks
            if enable_parent_child and len(sec_pieces) > 1:
                parent_idx = next_idx
                parent_input = _embedding_text(sec_full, sec.section_path or None)
                parent_tokens = token_counter(parent_input)
                # Embed parent only if it fits E5's window; otherwise search children
                parent_embed = parent_input if parent_tokens <= E5_MAX_TOKENS else None
                drafts.append(
                    ChunkDraft(
                        chunk_index=next_idx,
                        page_number=page.page_number,
                        section_path=sec.section_path or None,
                        content_type="heading" if sec.level > 0 else "text",
                        token_count=parent_tokens,
                        raw_content=sec_full,
                        embedding_text=parent_embed,
                        is_parent=True,
                        parent_local_idx=None,
                        metadata_json={"file_name": parsed_doc.file_name, "is_parent": True},
                    )
                )
                next_idx += 1

            for sec_path, c_type, c_text in sec_pieces:
                embedding_text = _embedding_text(c_text, sec_path)
                drafts.append(
                    ChunkDraft(
                        chunk_index=next_idx,
                        page_number=page.page_number,
                        section_path=sec_path,
                        content_type=c_type,
                        token_count=token_counter(embedding_text),
                        raw_content=c_text,
                        embedding_text=embedding_text,
                        is_parent=False,
                        parent_local_idx=parent_idx,
                        metadata_json={"file_name": parsed_doc.file_name, "is_parent": False},
                    )
                )
                next_idx += 1

    return drafts
