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

GRAPH_EXTRACTOR_PROMPT = """Extract Computer Science concepts and relationships from the text.
Allowed node types: Course, Lecture, Page/Slide, Concept, Algorithm, DataStructure, Example.
Allowed relationships: CONTAINS, EXPLAINS, REQUIRES, DEPENDS_ON, IMPLEMENTS, SOLVES, PREVENTS, CONTRASTS_WITH, RELATED_TO.
Every edge must include short verbatim evidence from the text and confidence (0.0 to 1.0).
Text: {text}"""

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
