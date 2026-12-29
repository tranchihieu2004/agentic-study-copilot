import re
import unicodedata
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate

Language = Literal["vi", "en", "zh", "other"]

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_KANA_HANGUL_RE = re.compile(r"[\u3040-\u30ff\uac00-\ud7af]")
_WORD_RE = re.compile(r"[^\W\d_]+")
# Letters used by Vietnamese but not by French, Spanish, etc.
_VI_ONLY_RE = re.compile(r"[ăđơưĩũạ-ỹ]")  # âêô alone are also French
_VI_WORDS = frozenset(
    "la gi cua khong ko nhu nao sao giai thich thuat toan sanh khac nhau va trong duoc "
    "mot cac nhung voi nhieu dinh nghia vi du cach lam tai hoat dong phuc tap cay mang "
    "hay cho hoac neu giua bai là gì và thì làm".split()
)
_EN_WORDS = frozenset(
    "what is are was the how why when which who where explain does did can could of and "
    "or between define compare difference with for give example describe please about "
    "i me my it this that you use".split()
)


def detect_language(text: str) -> Language:
    """Guess the language of a user question without calling the LLM."""
    lowered = unicodedata.normalize("NFC", text).lower()
    words = _WORD_RE.findall(_CJK_RE.sub(" ", lowered))
    vi_marked = sum(bool(_VI_ONLY_RE.search(w)) for w in words)
    vi_hits = sum(w in _VI_WORDS for w in words)
    en_hits = sum(w in _EN_WORDS for w in words)
    cjk_count = len(_CJK_RE.findall(lowered))

    if _KANA_HANGUL_RE.search(lowered):
        return "other"
    # A Vietnamese or English sentence may quote a Chinese term
    if cjk_count and not vi_marked and not vi_hits and cjk_count >= len(words):
        return "zh"
    if vi_marked:
        # An English question may mention a single Vietnamese name
        return "en" if vi_marked == 1 and en_hits >= 2 and not vi_hits else "vi"
    if vi_hits > en_hits or (vi_hits >= 2 and vi_hits == en_hits):
        return "vi"
    if en_hits or lowered.isascii():
        return "en"
    return "other"


_DIRECTIVES: dict[Language, str] = {
    "vi": (
        "Trả lời hoàn toàn bằng tiếng Việt (answer in Vietnamese), kể cả khi ngữ cảnh "
        "viết bằng ngôn ngữ khác. Giữ nguyên code, thuật ngữ kỹ thuật và trích dẫn. "
        "Không dùng tiếng Trung."
    ),
    "en": (
        "Answer entirely in English, even if the context is in another language. "
        "Keep code, technical terms and citations unchanged. Do not use Chinese."
    ),
    "zh": "请用中文回答。代码、专业术语和引用保持原样。(Answer in Chinese.)",
    "other": (
        "Answer in the same language as the question, even if the context is in another "
        "language. Keep code, technical terms and citations unchanged. Do not use Chinese."
    ),
}

# Repeated after the question, in its language: a 7B model follows the nearest instruction best
_ANSWER_REMINDERS: dict[Language, str] = {
    "vi": (
        "Trả lời bằng tiếng Việt. Cuối mỗi câu, chép nguyên nhãn nguồn của đoạn đã dùng, "
        "gồm cả tên file và số trang, trong ngoặc vuông."
    ),
    "en": (
        "Answer in English. End each sentence with the whole bracketed label of the block "
        "it came from, including the page number."
    ),
    "zh": "请用中文回答。每句话末尾照抄所用段落的完整来源标签(文件名和页码,保留方括号)。",
    "other": (
        "Answer in the language of the question, not Chinese. End each sentence with the "
        "whole bracketed label of the block it came from, including the page number."
    ),
}

_SOURCES_HEADINGS: dict[Language, str] = {
    "vi": "Nguồn đã tra cứu",
    "en": "Sources consulted",
    "zh": "参考来源",
    "other": "Sources consulted",
}

_INSUFFICIENT_REPLIES: dict[Language, str] = {
    "vi": "Không tìm thấy thông tin liên quan trong tài liệu đã nạp.",
    "en": "I could not find relevant information in the ingested documents.",
    "zh": "在已导入的文档中没有找到相关信息。",
    "other": "I could not find relevant information in the ingested documents.",
}


_EMPTY_ANSWER_REPLIES: dict[Language, str] = {
    "vi": (
        "Mô hình đã dùng hết giới hạn token mà chưa đưa ra câu trả lời (chế độ suy luận có thể "
        "tiêu hết giới hạn). Hãy thử lại và tắt chế độ suy luận."
    ),
    "en": (
        "The model produced no answer within its token limit (thinking mode can spend all of "
        "it on reasoning). Try again with thinking off."
    ),
    "zh": "模型在令牌上限内没有生成答案(思考模式可能用尽了上限)。请关闭思考模式后重试。",
    "other": (
        "The model produced no answer within its token limit (thinking mode can spend all of "
        "it on reasoning). Try again with thinking off."
    ),
}


def drifted_to_chinese(generated: str, source: str) -> bool:
    """Chinese characters that the source text never had."""
    return bool(_CJK_RE.search(generated)) and not _CJK_RE.search(source)


def ocr_language_directive(ocr_text: str) -> str:
    """Directive for describing OCR text: Vietnamese if clearly so, otherwise English.

    Empty text, symbols, formulas and stray misread accents all fall back to English.
    The OCR model drops many Vietnamese letters, so any accented word counts once at
    least one Vietnamese-only letter proves the text is not French or Spanish.
    """
    words = [w for w in _WORD_RE.findall(unicodedata.normalize("NFC", ocr_text).lower()) if len(w) > 1]
    accented = sum(not w.isascii() for w in words)
    is_vietnamese = any(_VI_ONLY_RE.search(w) for w in words) and accented / len(words) >= 0.2
    return _DIRECTIVES["vi" if is_vietnamese else "en"]


def language_directive(question: str) -> str:
    """Explicit target-language instruction for the system message."""
    return _DIRECTIVES[detect_language(question)]


def answer_reminder(question: str) -> str:
    """Short language and citation instruction placed right after the question."""
    return _ANSWER_REMINDERS[detect_language(question)]


def sources_heading(question: str) -> str:
    """Heading for the source list appended when an answer lacks citations."""
    return _SOURCES_HEADINGS[detect_language(question)]


def empty_answer_reply(question: str) -> str:
    """Zero-LLM reply when generation returned nothing after any reasoning."""
    return _EMPTY_ANSWER_REPLIES[detect_language(question)]


def insufficient_context_reply(question: str) -> str:
    """Zero-LLM reply, in the question's language, when nothing relevant was found."""
    return _INSUFFICIENT_REPLIES[detect_language(question)]


ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Classify the user query into one route:
- "vector": simple definition, concept explanation, or single-fact lookup.
- "graph": relationship, dependency, prerequisite, or multi-hop path between concepts.
- "hybrid": comparison, complex question, or needs both details and relationships.

Return only JSON matching the schema.""",
        ),
        ("human", "Query: {query}"),
    ]
)

# Turns a follow-up into a question that retrieval and grading can read on its own
CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Rewrite the last question so that it can be understood without the conversation.
Replace words such as "it", "that", "nó" or "cái đó" with what they refer to.
If the last question is already complete or starts a new topic, return it unchanged.
Do not answer it. Return only the question, in the language of the last question.""",
        ),
        ("human", "Conversation:\n{history}\n\nLast question: {query}"),
    ]
)

BATCH_GRADER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Select the numbered passages that help answer the question.
A passage about a different topic is not relevant. Passages may be in another language than the question.
Return the numbers of the relevant passages, or an empty list if none helps.""",
        ),
        ("human", "Question: {query}\n\nPassages:\n{passages}"),
    ]
)

# One passage per call. The question comes first so its tokens are reused between passages
PASSAGE_SCORER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Score how well ONE passage answers the question, using only what the passage says.
3 = it states the answer.
2 = it states part of the answer.
1 = it shares the subject or some words but does not answer.
0 = it is about something else.
A question about a method, model or term the passage never mentions scores 0 or 1, even when both are about the same field. The passage may be in another language than the question.""",
        ),
        ("human", "Question: {query}\n\nPassage:\n{passage}"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Rewrite the question to be clearer and more specific for searching Computer Science documents.
Keep the same language as the question. Return only the rewritten question.""",
        ),
        ("human", "{query}"),
    ]
)

# --- graph build ------------------------------------------------------------
# Tested in the Phase 3B spikes on one slide window: rerun the controls after any wording
# change. Plain strings: slide text is passed as message content, never as a template.

GRAPH_SYSTEM = (
    "You build a knowledge graph from lecture slides. Use only what the slides state; never "
    "add outside knowledge. The text may mix Vietnamese and English and may have broken spacing."
)
GRAPH_NAMES_TASK = (
    "List the terms in this one slide segment as short, separate items, never as sentences or "
    "verb clauses:\n"
    "- noun phrases and named concepts;\n"
    "- outcomes, and short properties or attributes;\n"
    "- acronyms and abbreviations, each as its own item, separate from its full name.\n"
    "Give the shortest phrase that still means the thing, copied exactly from the segment: do not "
    "translate or rephrase, and drop lead-in words such as 'gây ra', 'leads to' or 'can be'. Keep "
    "a negating word ('không', 'not', 'no') together with the term it negates.\n"
    "Examples from other subjects:\n"
    "- 'Gây ra ăn mòn kim loại' gives: ăn mòn kim loại\n"
    "- 'Không cần ánh sáng' gives: Không cần ánh sáng\n"
    "- 'DNS(Domain Name System) maps names to addresses' gives: DNS | Domain Name System | "
    "names | addresses\n"
    "- 'The valve can cause a pressure drop' gives: valve | pressure drop\n"
    "Add nothing the segment does not say; the context line is only for orientation."
)
GRAPH_RELATION_TASK = (
    "Relation meanings (S = source, T = target):\n"
    "- has_subtype: T is a kind of S\n"
    "- has_part: T is a part of S\n"
    "- has_property: S has the property T\n"
    "- defined_by: S is defined by T\n"
    "- prerequisite_of: S must be understood before T\n"
    "- uses: S uses T\n"
    "- causes: S causes or can lead to T\n"
    "- prevents: S prevents T\n"
    "- addresses: S is used to solve or reduce T\n"
    "- contrasts_with: S contrasts with T\n"
    "- trade_off_with: S trades off against T\n"
    "- measured_by: S is measured by T\n"
    "- example_of: S is an example of T\n"
    "- precedes: S happens before T\n"
    "- applies_to: S is applied to T\n"
    "- related_to: S is related to T\n\n"
    "Choosing the type:\n"
    "- has_subtype: T is a subtype or variant of the category S.\n"
    "- example_of: S is one concrete instance that illustrates T.\n"
    "- uses: S employs T as a tool, step or input.\n"
    "- has_property: only for a short attribute or trait T of S. Never for a method, technique, "
    "category, problem or outcome.\n"
    "- causes: use it for outcomes and consequences (S causes or can lead to T).\n"
    "- For techniques use uses, has_subtype or example_of.\n"
    "Direction, with examples from other subjects:\n"
    "- cell division has_subtype mitosis (never: mitosis has_subtype cell division)\n"
    "- friction causes heat (never: heat causes friction)\n"
    "- cell has_part mitochondrion (never: mitochondrion has_part cell)\n"
    "- binary search uses sorted array (never: sorted array uses binary search)\n"
    "- sorting algorithm has_subtype quicksort (never: sorting algorithm has_property quicksort)\n"
    "- merge sort example_of divide and conquer\n"
    "- merge sort has_property stable\n"
    "Source: the nearest thing the text is actually about, not a broader section heading or a "
    "sibling. The context line only shows where the segment sits: a hint, not proof of a "
    "relation."
    "\n\nList the relations between those entities that the slides state or clearly imply. If "
    "the slides say something is not the case, do not state it as happening. Return an empty "
    "list if the segment states no relation between the listed entities; never force one. For "
    "each give the segment tag, then one contiguous piece copied exactly from that segment "
    "(never join separate lines), then source, relation and target."
)
# How an edge is put to the judge
GRAPH_CLAIMS = {
    "is_a": "{s} is a kind of {t}",
    "part_of": "{s} is a part of {t}",
    "has_property": "{s} has the property {t}",
    "defined_by": "{s} is defined by {t}",
    "prerequisite_of": "{s} must be understood before {t}",
    "uses": "{s} uses {t}",
    "causes": "{s} causes or can lead to {t}",
    "prevents": "{s} prevents {t}",
    "addresses": "{s} is used to solve or reduce {t}",
    "contrasts_with": "{s} contrasts with {t}",
    "trade_off_with": "{s} trades off against {t}",
    "measured_by": "{s} is measured by {t}",
    "example_of": "{s} is an example of {t}",
    "precedes": "{s} happens before {t}",
    "applies_to": "{s} is applied to {t}",
    "related_to": "{s} is related to {t}",
}
GRAPH_JUDGE_SYSTEM = (
    "You check one claim against lecture slides. Read the whole source line and the bullets above "
    "it. Negating words ('không', 'not', 'no', 'without') reverse the meaning. Use only the "
    "slides.\nDecide in this order:\n"
    "1. UNSUPPORTED: the slides do not connect the two things, or they deny the claim.\n"
    "2. WRONG_RELATION: the two are connected, but not by the kind of relation claimed. 'X is a "
    "kind of Y' needs X to be a subtype of Y: a method or algorithm is never a kind of the data, "
    "class, object or result it works on or produces.\n"
    "3. REVERSED: the relation holds only with the two sides swapped. Check which side is the "
    "subtype, the cause, the part or the user.\n"
    "4. SUPPORTED: the slides state or clearly imply the claim as written, in that direction."
)
GRAPH_MERGE_SYSTEM = (
    "Decide whether two names from lecture slides mean the same thing. SAME: synonym, "
    "abbreviation or translation. DISTINCT: different things, even if closely related or "
    "opposite. UNSURE: the text does not settle it."
)
# Examples come from unrelated subjects on purpose: never use course vocabulary here
GRAPH_REFINE_TASK = (
    "Each phrase above is a clause or a sentence, not a term. For each phrase, pull out the terms "
    "named inside it: what a reader would look up in an index, such as a noun phrase, a named "
    "concept, a method or an algorithm.\n"
    "- A phrase can hold no term, one term or several: write one item for each term, with the "
    "same from.\n"
    "- A term is at most 5 words, copied exactly as one unbroken piece of that phrase. Never give "
    "back the whole phrase.\n"
    "- Leave out the verbs, conditions and lead-in words around a term. Keep a negating word "
    "('không', 'not', 'no') together with the term it negates.\n"
    "- Never translate, rephrase or add words.\n"
    "Examples from other subjects:\n"
    "- 'Gây ra hiện tượng ăn mòn điện hóa trên bề mặt kim loại' gives: ăn mòn điện hóa | bề mặt "
    "kim loại\n"
    "- 'Relies on the Doppler effect to estimate how fast a galaxy moves' gives: Doppler effect | "
    "galaxy\n"
    "- 'Photosynthesis is not the same as cellular respiration' gives: Photosynthesis | cellular "
    "respiration\n"
    "- 'Dùng phương pháp Bessemer để luyện thép từ gang lỏng' gives: phương pháp Bessemer | thép "
    "| gang lỏng\n"
    "- 'Takes much longer than expected' gives nothing."
)
# Not yet tried on the model
GRAPH_GLEAN_TASK = (
    "Some terms may be missing from the list above. List only the missing ones, under the same "
    "rules. Return an empty list if nothing is missing."
)
# Not yet tried on the model
GRAPH_DRAFT_TASK = (
    "Analyse these slides for a knowledge graph. Go through every segment and every bullet and "
    "sub-bullet, Vietnamese and English alike. For each, quote the key phrase exactly as "
    "written, including negating words, then name the things it mentions (also problems, risks, "
    "properties and outcomes) and say how each relates to its nearest parent bullet. State only "
    "what the slides state: add no mechanisms, explanations or examples from your own "
    "knowledge. Resolve references such as 'this method'. Finish with a short list of entities "
    "and a short list of relations, keeping Vietnamese terms in Vietnamese."
)
# Not yet tried on the model
GRAPH_DESCRIPTION_SYSTEM = (
    "Write one short sentence saying what the named term is, using only the slide lines given. "
    "Never add outside knowledge. Keep technical terms and code unchanged."
)

GENERATOR_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You answer Computer Science questions using ONLY the provided context.
The context may be written in a different language than the question, and may answer it through a table or code.
If no context block mentions the topic of the question, reply with exactly: {insufficient_reply}
{language_directive}""",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {query}\n\n{answer_reminder}"),
    ]
)

SUMMARIZER_PROMPT = """Summarize the Computer Science material concisely into key concepts, definitions, and formulas.
Cite sources as [file_name, page/slide].
Content:
{content}"""

QUIZ_PROMPT = """Generate {num_questions} multiple-choice or short-answer Computer Science questions based strictly on the context.
Include the correct answer and source citation [file_name, page/slide].
Context:
{context}"""

OCR_DESCRIPTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Convert the OCR text from a Computer Science diagram/slide into a clear, accurate text description.
Do not invent details not present in the OCR text.
{language_directive}""",
        ),
        ("human", "OCR Text:\n{ocr_text}"),
    ]
)
