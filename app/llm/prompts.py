ROUTER_PROMPT = """Classify the user query into one route:
- "vector": simple definition, concept explanation, or single-fact lookup.
- "graph": relationship, dependency, prerequisite, or multi-hop path between concepts.
- "hybrid": comparison, complex question, or needs both details and relationships.

Return only JSON matching the schema.
Query: {query}"""

GRADER_PROMPT = """Check if the retrieved context is relevant to answer the query.
Return is_relevant=true if it contains useful facts, otherwise false. Keep reason under 15 words.
Query: {query}
Context: {context}"""

REWRITE_PROMPT = """Rewrite the query to be clearer and more specific for Computer Science document retrieval.
Return only the rewritten query text, no explanation.
Original query: {query}"""

GRAPH_EXTRACTOR_PROMPT = """Extract Computer Science concepts and relationships from the text.
Allowed node types: Course, Lecture, Page/Slide, Concept, Algorithm, DataStructure, Example.
Allowed relationships: CONTAINS, EXPLAINS, REQUIRES, DEPENDS_ON, IMPLEMENTS, SOLVES, PREVENTS, CONTRASTS_WITH, RELATED_TO.
Every edge must include short verbatim evidence from the text and confidence (0.0 to 1.0).
Text: {text}"""

GENERATOR_PROMPT = """Answer the Computer Science question using ONLY the provided context.
Always cite sources as [file_name, page/slide]. If context is insufficient, say so clearly.
Context:
{context}

Question: {query}"""

SUMMARIZER_PROMPT = """Summarize the Computer Science material concisely into key concepts, definitions, and formulas.
Cite sources as [file_name, page/slide].
Content:
{content}"""

QUIZ_PROMPT = """Generate {num_questions} multiple-choice or short-answer Computer Science questions based strictly on the context.
Include the correct answer and source citation [file_name, page/slide].
Context:
{context}"""

OCR_DESCRIPTION_PROMPT = """Convert the OCR text from a Computer Science diagram/slide into a clear, accurate text description.
Do not invent details not present in the OCR text.
OCR Text:
{ocr_text}"""
