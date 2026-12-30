# CS Study Copilot — Local-First Agentic Hybrid GraphRAG Assistant

> **Mục tiêu:** Dự án **học thuật** để tìm hiểu và thực hành **LangChain + LangGraph**, qua một trợ lý học tập cho tài liệu **Khoa học Máy tính (PDF, Word `.docx`, Slides `.pptx`, Markdown)**. Mặc định chạy local bằng **Qwen3-8B (GGUF, llama.cpp)** và dùng **PostgreSQL (`pgvector` + Graph tables + Checkpointer)** làm trung tâm dữ liệu.

**Trạng thái (30/12/2026):** Phase 1, Phase 2, LLM Refactor và Phase 4A đã xong. Phase 3 đã có đồ thị **Entity ↔ Chunk** và hybrid retrieval v1 (bật bằng `RAG_RETRIEVER=hybrid`, mặc định vẫn là vector); quan hệ có kiểu (typed relations) tạm hoãn. Grader mặc định là `gate` để từ chối câu ngoài tài liệu. Router và hội thoại nhiều lượt đã có bản đầu. Đã có bộ đánh giá 72 câu trên 4 môn; theo số đo, giữ vector `top_k=4` (mục 6.9). **Còn lại:** `gate` vẫn lọt và chặn nhầm một số câu, Evidence Validation, quiz, test hội thoại và báo cáo cuối. Tiến độ: [TODO.md](TODO.md), thứ tự các bước tới: [roadmap_next_steps.md](roadmap_next_steps.md).

---

## 1. Nguyên tắc cốt lõi & Ràng buộc phần cứng

### Nguyên tắc bắt buộc (Local-first)
- **LLM mặc định:** `Qwen3-8B` `Q4_K_M` chạy local qua **llama.cpp** (`llama-cpp-python`). Đổi về `Qwen2.5-7B-Instruct` bằng `LLM_MODEL_PATH`.
- **API là tùy chọn:** `LLM_BACKEND=llamacpp|api` (mặc định `llamacpp`). Key chỉ lấy từ biến môi trường / `.env`, không hardcode, không commit. Không tính năng nào bắt buộc dùng API.
- **Riêng tư:** Ở chế độ mặc định, ứng dụng không gửi tài liệu ra ngoài. Ở chế độ `api`, câu hỏi và nội dung tài liệu **được gửi ra ngoài** (cần `pip install langchain-openai`, chưa thử với endpoint thật).
  - Đồ thị Entity ↔ Chunk hiện có trong DB được trích xuất một lần trên Google Colab; hỏi đáp và truy xuất chạy local.
- **Model phụ trợ (chạy local):** Embedding `intfloat/multilingual-e5-small`; OCR gồm `PaddleOCR` (detection) + `VietOCR` `vgg_seq2seq` (recognition).

### Phần cứng mục tiêu & Chiến lược tối ưu CPU
- **CPU:** Intel Core i3-1125G4 | **RAM:** 20GB | **GPU:** Không có GPU rời.
- Quantization `Q4_K_M`, `n_ctx=4096`, `n_threads=4`.
- Model chỉ nạp một lần cho mỗi process.
- Giữ prompt ngắn, JSON schema phẳng; vòng lặp agent tối đa `2` lần.

---

## 2. Tech Stack

| Thành phần | Công nghệ |
| :--- | :--- |
| **Language** | Python 3.11+ (đang chạy 3.12) |
| **LLM** | `Qwen3-8B-Q4_K_M.gguf` (~5.03 GB) |
| **LLM Runtime** | `llama-cpp-python` qua `ChatLlamaCpp` (`langchain-community==0.4.2`, đã archived) |
| **Orchestration** | LangChain + LangGraph |
| **Embedding** | `intfloat/multilingual-e5-small` (local) |
| **Main Database** | **PostgreSQL** (Source of Truth) |
| **Vector Search** | **`pgvector`** (không dùng ChromaDB) |
| **Graph Persistence** | PostgreSQL (`graph_nodes`, `graph_node_aliases`, `graph_node_mentions`, `graph_edges`) |
| **Graph Processing** | NetworkX (dự kiến cho typed relations, chưa dùng) |
| **LangGraph Checkpoint** | `PostgresSaver` (không dùng SQLite) |
| **Parsing** | `PyMuPDF4LLM`, `python-docx`, `python-pptx` |
| **OCR & Image Processing** | `PaddleOCR` + `VietOCR` + OpenCV + Pillow |
| **Structured Output** | Pydantic v2 + GBNF grammar của llama.cpp |
| **ORM & Migration** | SQLAlchemy + Alembic |
| **API / UI (giai đoạn sau)** | FastAPI + Streamlit hoặc React |

---

## 3. Kiến trúc hệ thống

### A. LLM Runtime (`app/llm/`)
- `model.py`: một instance duy nhất. `get_llm()` cho lời gọi thường; `invoke_text(..., thinking=True)` khi cần suy luận; `strip_thinking()` tách phần `<think>`.
- **Thinking của Qwen3:** `llama-cpp-python` không truyền `enable_thinking`, nên dự án có chat handler riêng. Khi tắt thinking (mặc định), prompt được điền sẵn khối `<think></think>` rỗng; structured output (GBNF) luôn ở chế độ này.
- **Sampling:** chung `LLM_TEMPERATURE=0.7`, thinking `0.6`, structured `0.1`. Riêng RAG: chấm đoạn `RAG_GRADE_TEMPERATURE=0.0`, trả lời không thinking `RAG_ANSWER_TEMPERATURE=0.0`.
- **Giới hạn output:** câu trả lời `512` token, structured `256` token mỗi lần thử, thinking `1024` token.
- `structured_output.py`: `invoke_structured(llm, schema, prompt, ...)` dùng `grammar=` sinh từ Pydantic schema; schema không chuyển được thì fallback sang tool/JSON.

### B. Database (PostgreSQL là Source of Truth)
1. **Dữ liệu nghiệp vụ:** `courses`, `documents`, `document_pages`, `chunks`, `conversations`, `messages`, `ingestion_metadata`. *(Giai đoạn sau, tùy chọn: `users`, `learning_memory`, `quizzes`, `quiz_results`.)*
2. **Vector Search (`pgvector`):** embedding nằm trong bảng `chunks`; lọc theo `course_id`, `document_id`, `page`.
3. **Knowledge Graph:** `graph_nodes` (theo môn, có `embedding`), `graph_node_aliases`, `graph_node_mentions` (node ↔ trang/chunk), `graph_edges` (chưa có dòng nào), `graph_build_windows` (checkpoint khi dựng), `graph_er_decisions` + `graph_er_decision_documents` (quyết định gộp entity).
4. **LangGraph Checkpoint:** bảng riêng do `PostgresSaver.setup()` tạo; Alembic được cấu hình để bỏ qua. `Conversation.thread_id` là `thread_id` của LangGraph.

### C. Hybrid Local Ingestion
```text
[PDF / DOCX / PPTX / MD]
        │
        v
[Manifest / SHA-256 Hash Check] ──> File & pipeline không đổi thì Skip
        │
        v
[Document Parser]
        ├── Text / Table / List / Code ──> Markdown
        │
        └── Images / Diagrams / Charts
                  │
                  v
           [Lọc logo, icon nhỏ, ảnh trùng]
                  │
                  v
           [PaddleOCR det + VietOCR] (cache theo hash ảnh)
                  │
                  v
           [Qwen mô tả ảnh: TÙY CHỌN, --describe-images]
                  │
                  v
              Markdown
                  │
                  v
         [Chunking + Embedding]
                  │
                  v
            [PostgreSQL / pgvector] (Transaction + Rollback)
```
- **Không** đưa ảnh trực tiếp vào LLM (model text-only).
- OCR không đảm bảo hiểu mũi tên hay sơ đồ phức tạp, nên luôn **lưu ảnh gốc + metadata**.
- Manifest so `file_hash`, `parser_version` (1.2), `chunking_version` (1.1) và `embedding_model` để quyết định `skip`, nạp lại hay dựng lại vector.

### D. Knowledge Graph

**Đang dùng (v1): Entity ↔ Chunk.** Node là thuật ngữ/khái niệm, nối với các trang nhắc tới nó, kèm alias song ngữ VI ↔ EN. Không có quan hệ có kiểu.

- **Nguồn dữ liệu hiện tại:** trích xuất trên Colab (GPU T4, `Qwen3-14B Q4_K_M`), nạp vào DB bằng `scripts/import_entity_graph.py` (mặc định dry-run, `--apply` mới ghi).
- **Builder local** (`build-graph`, `app/ingestion/graph_builder.py`): trích xuất entity và relation, judge kiểm chứng, checkpoint theo window. Mới thử với model thật trên đoạn mẫu, **chưa dựng trọn môn nào**.
- **Typed relations tạm hoãn:** lần thử lại relation extraction bằng model local đúng **0/4 cạnh**.
- **Lưu ý:** chạy `build-graph` hoặc nạp lại tài liệu có trang thay đổi sẽ xóa đồ thị đã nạp của tài liệu đó.
- **Khi làm typed relations:** mọi edge **bắt buộc có `evidence`, `confidence`, `source_document_id`, `source_page`**. Danh sách node type và relation type nằm ở `app/core/graph_schema.py`.

### E. Truy xuất Hybrid v1
`app/retrieval/graph_retriever.py` nối từ trong câu hỏi (và node láng giềng theo E5) với entity, rồi xếp hạng các trang nhắc tới chúng. `hybrid_retriever.py` gộp với vector search bằng weighted RRF, **giữ nguyên 3 hạng đầu của vector**. Không gọi LLM. Trong LangGraph bật bằng `RAG_RETRIEVER=hybrid` (mặc định `vector`); so sánh bằng `scripts/ab_retrieval.py`.

### F. LangGraph Workflow

**Hiện tại** — `app/nodes/graph.py`:
```text
START → prepare → [contextualize] → [route] → retrieve → grade ──(có đoạn liên quan)──> generate → END
                                                 ^          │
                                                 │          ├──(không, còn lượt)──> rewrite ──┐
                                                 │          └──(không, hết lượt)──> fallback → END
                                                 └────────────────────────────────────────────┘
```
- `contextualize` chỉ chạy khi thread đã có lượt trước: 1 lần gọi LLM, viết câu hỏi nối tiếp thành câu độc lập (đọc 2 lượt gần nhất). `messages` được lưu trong checkpoint PostgreSQL.
- `route` chỉ có khi `RAG_RETRIEVER=router`: 1 lần gọi LLM, chọn `vector`, `graph` (chỉ liên kết entity) hoặc `hybrid`. Mặc định `RAG_RETRIEVER=vector`.
- `grade` có ba chế độ, chọn bằng `RAG_GRADER`:

| | `batch` (tùy chọn) | `pointwise` (tùy chọn) | `gate` (mặc định) |
|---|---|---|---|
| Số lần gọi LLM | 1 cho tất cả đoạn | 1 cho mỗi đoạn | chấm lần lượt, dừng ở đoạn đạt đầu tiên |
| Kết quả | giữ / bỏ | điểm 0–3, giữ từ `RAG_MIN_PASSAGE_SCORE=2`, xếp điểm cao lên đầu | có đoạn đạt: giữ **tất cả**, đoạn đạt xếp đầu; không có: từ chối |
| Độ dài đoạn được xem | tối đa 200 token | tối đa 512 token | tối đa 512 token |
| Khi grader lỗi | cho qua mọi đoạn | cho qua đoạn bị lỗi | cho qua câu hỏi |

- `rewrite` mặc định tắt (`max_rewrites=0`). `fallback` là câu trả lời cố định bằng Python (0 lần gọi LLM).
- `tools ask` cũng chạy qua graph này, nên **không có đường hỏi đáp nào bỏ qua Grader**.

**Mục tiêu (Phase 4B)**, còn thiếu Context Fusion theo quan hệ có kiểu và Evidence Validation:
```text
[User Query] → [Router: vector | graph | hybrid] → [Retrieval] → [Context Fusion]
             → [Grader / Rewrite] → [Evidence Validation] → [Generator] → [Answer + Citations]
```

---

## 4. Cấu trúc thư mục

```text
app/
├── core/         config.py, graph_schema.py
├── database/     connection.py, session.py, checkpointer.py, models/, repositories/, migrations/
├── llm/          model.py, prompts.py, schemas.py, structured_output.py
├── ingestion/    parser, chunker, vector_builder, pipeline, ocr/vision, evidence,
│                 graph_builder, graph_rules
├── retrieval/    vector_retriever, graph_retriever, hybrid_retriever,
│                 context_builder, citations, rag_qa, documents
└── nodes/        state, memory, router, retriever, grader, rewrite, generator, graph
scripts/          tools.py, test_*.py, ab_retrieval.py, import_entity_graph.py,
                  eval_refusal.py, check_eval_questions.py, benchmark_llm.py, measure_e5_scores.py
docs/             phase3b_graph_builder_design.md
data/             raw/, parsed_md/, extracted_images/, ocr_cache/, eval/ (không nằm trong git)
model/            file GGUF và vietocr/ (không nằm trong git)
```
Chưa có: Evidence Validation (Phase 4B); summarizer, quiz và báo cáo đánh giá cuối (Phase 5).

---

## 5. Cài đặt & sử dụng

Dự án chạy trên Linux (Ubuntu). Các lệnh dưới đây chạy bằng `bash` ở thư mục gốc repo.

### Chuẩn bị
Cần PostgreSQL 16 + `pgvector` (container Docker `cs-study-postgres`) và file `model/Qwen3-8B-Q4_K_M.gguf`.

```bash
uv venv --python 3.12 --seed .venv       # chỉ lần đầu; dự án dùng Python 3.12
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps vietocr==0.3.13    # --no-deps để không hạ cấp Pillow
python -m scripts.download_ocr_models    # cần mạng một lần
docker start cs-study-postgres
cp .env.example .env                     # chỉ khi chưa có .env; chỉnh theo máy
alembic upgrade head
python -m scripts.test_langgraph_rag --setup   # tạo bảng checkpoint, một lần
```
Embedding model cũng cần được tải về cache Hugging Face một lần khi có mạng.

### Nạp tài liệu và hỏi đáp
```bash
python -m scripts.tools ingest -f data/raw/file.pdf -c CS101
python -m scripts.tools ask -q "What is Binary Search?" -c CS101   # --doc-id N, --top-k (tối đa 8)
python -m scripts.tools inspect -c CS101
RAG_GRADER=batch python -m scripts.tools ask -q "..." -c CS101      # hoặc pointwise; mặc định gate
python -m scripts.tools chat -c CS101 [--thread-id ID]              # hỏi nối tiếp nhiều lượt
python -m scripts.eval_refusal --grader gate --top-k 4              # đo từ chối, vài phút mỗi câu
RAG_RETRIEVER=hybrid python -m scripts.eval_refusal --top-k 8      # cùng bộ câu, truy hồi hybrid
python -I scripts/check_eval_questions.py --pdf-dir DIR --questions FILE  # FILE chỉ chứa câu của một môn
```

### Đồ thị
```bash
python -m scripts.import_entity_graph load multi_course_graph_v3 --overrides data/eval/colab_overrides.json   # dry-run
python -m scripts.import_entity_graph load multi_course_graph_v3 --apply --overrides data/eval/colab_overrides.json
python -m scripts.tools build-graph -c OS101 --plan               # chỉ đếm, không gọi LLM
python -m scripts.ab_retrieval -c hoc_sau [--sweep] [--answers]   # vector vs hybrid
```
`multi_course_graph_v3/` và `data/eval/` là dữ liệu local, không nằm trong git.

### Kiểm thử
```bash
python -m scripts.test_chunker                      # CPU thuần
python -m scripts.test_graph_rules          # CPU thuần
python -m scripts.test_hybrid_retriever     # CPU thuần
python -m scripts.test_context_budget               # CPU thuần
python -m scripts.test_structured_output    # GBNF, chỉ cần vocabulary
python -m scripts.test_graph_builder        # DB + LLM giả
python -m scripts.test_import_entity_graph  # DB
python -m scripts.test_langgraph_offline            # LLM giả, không cần DB
python -m scripts.test_vector_rag           # model thật; chạy test_ingestion trước
```

---

## 6. Kết quả đánh giá thực tế

Đo trên i3-1125G4 với `Qwen3-8B-Q4_K_M`, tài liệu môn học thật, ngày 28–30/12/2026. Mỗi trường hợp sinh câu trả lời chỉ chạy **một lần**; chất lượng câu trả lời do người phát triển (kèm trợ lý AI) tự đọc, **không chấm mù**.

### 6.1. Dữ liệu trong DB

| Môn | Tài liệu | Chunk | Entity | Alias | Mention |
|---|---|---|---|---|---|
| `hoc_sau` (Học sâu) | 6 | 349 | 359 | 51 | 647 |
| `lap_trinh_huong_doi_tuong` | 10 | 330 | 384 | 74 | 1077 |
| `ly_thuyet_do_thi` | 4 | 319 | 339 | 30 | 783 |
| `tri_tue_nhan_tao` | 11 | 202 | 167 | 19 | 636 |

`graph_edges`: 0 dòng.

### 6.2. Truy xuất: vector so với hybrid (15 câu `hoc_sau` có trang chuẩn, không gọi LLM)

| Cách truy xuất | Recall@4 | MRR@4 | Recall@8 | MRR@8 |
|---|---|---|---|---|
| vector | 0.783 | 0.867 | 0.833 | 0.867 |
| chỉ entity | 0.661 | 0.572 | 0.756 | 0.581 |
| **vector + entity** | **0.800** | **0.867** | **0.939** | **0.867** |
| vector + BM25 (đối chứng) | 0.733 | 0.789 | 0.833 | 0.812 |

Trọng số fusion được chỉnh **trên chính 15 câu này**, nên con số có thể lạc quan hơn thực tế. Đo trọn đến câu trả lời trên cả 4 môn ở mục 6.9.

**Ở mức câu trả lời** (`temperature=0.7`): với 4 câu khó ở `top_k=8`, hybrid đưa được 7/11 trang chuẩn vào ngữ cảnh so với 5/11 của vector. Với 3 câu ngoài tài liệu, hai cách từ chối như nhau: 2/3 ở `top_k=4`, 1/3 ở `top_k=8`. Vì vậy hybrid **chưa được bật mặc định**.

### 6.3. Từ chối câu ngoài tài liệu: `batch` so với `pointwise`

Bộ thử 32 câu (28 câu `hoc_sau`, 4 câu môn khác): 18 câu trả lời được, 14 câu ngoài tài liệu. `temperature=0.0`.

| Truy xuất | Grader | Chặn đúng câu ngoài | Chặn nhầm câu trả lời được | Giữ được trang chuẩn |
|---|---|---|---|---|
| vector `top_k=4` | batch | 4/14 | 1/18 | 17/18 |
| vector `top_k=4` | pointwise | 13/14 | 2/18 | 13/18 |
| vector `top_k=8` | batch | 2/14 | 0/18 | 18/19 |
| vector `top_k=8` | pointwise | 13/14 | 1/18 | 13/19 |
| hybrid `top_k=8` | batch | 0/14 | 0/18 | 21/24 |
| hybrid `top_k=8` | pointwise | 13/14 | 1/18 | 15/24 |

Bảng trên chỉ tính bước chấm. Nâng ngưỡng giữ đoạn lên 3 điểm không chặn thêm câu nào, chỉ chặn nhầm nhiều hơn.

**Chạy trọn đến câu trả lời** (vector `top_k=4`): câu ngoài tài liệu bị từ chối đúng **6/14 (batch)** so với **13/14 (pointwise)**.

- Khi lọt qua grader, model thường trả lời bằng kiến thức có sẵn rồi **gắn trích dẫn slide không hề nói điều đó** (ví dụ hỏi về GAN, trích dẫn slide RNN & LSTM). `temperature=0.0` không ngăn được.
- `pointwise` mất nhiều trang chuẩn hơn. Trong 3 câu được sinh lại để so sánh, một câu `pointwise` từ chối nhầm, một câu trả lời lệch sang code Keras thay vì các bước huấn luyện, một câu cả hai đều yếu.
- **Thời gian chấm:** `batch` trung bình ~61 s mỗi câu hỏi; `pointwise` ~15 s mỗi đoạn (~1 phút ở `top_k=4`, ~2 phút ở `top_k=8`).

**Quyết định lúc đó:** giữ `batch` làm mặc định, `pointwise` là tùy chọn. Đã thay bằng `gate` (bên dưới).

#### Chế độ `gate` (29/12/2026)

Chạy trọn bằng model thật trên cùng 32 câu, vector `top_k=4`, bằng `scripts/eval_refusal.py`:

| | `batch` | `pointwise` | `gate` |
|---|---|---|---|
| Từ chối đúng câu ngoài tài liệu (chạy trọn) | 6/14 | 13/14 | **13/14** |
| Câu trả lời được bị chặn ở bước chấm | 1/18 | 2/18 | 2/18 |
| Trang chuẩn có trong prompt (*) | 17/27 | 13/27 | 15/27 |
| Lần gọi chấm mỗi câu (trả lời được / ngoài) | 1 / 1 | 3,6 / 3,9 | 1,7 / 3,7 |

(*) Dựng lại context từ quyết định chấm đã lưu, không sinh lại câu trả lời; dòng `gate` khớp lần chạy thật. Hai dòng 6/14 và 13/14 của `batch`, `pointwise` lấy từ lần đo trước.

- Ở `top_k=8`, ba câu `self-attention`, `GAN`, `BERT` đều bị từ chối.
- Câu lọt: batch normalization, được chấm 3 điểm cho đoạn chuẩn hóa dữ liệu trong slide RNN, rồi model bịa kèm trích dẫn.
- Hai câu bị chặn nhầm: `hoc_sau-03` và câu Dijkstra. `gate` chỉ thua `batch` 2 trang chuẩn ở đúng `hoc_sau-03`.
- Thiết kế `gate` được chọn dựa trên điểm đã lưu của chính 32 câu này, chủ yếu một môn, nên con số có thể lạc quan.

**Quyết định:** `gate` là mặc định. Với ứng dụng học tập, bịa câu trả lời kèm trích dẫn sai tệ hơn chặn nhầm thêm một câu (2/18 so với 1/18 của `batch`). Đổi lại bằng `RAG_GRADER=batch`.

### 6.4. Ngưỡng điểm E5: không dùng được

| Nhóm (điểm top-1) | Thấp nhất | Trung vị | Cao nhất |
|---|---|---|---|
| Câu trả lời được (18) | 0.81 | 0.885 | 0.908 |
| Câu ngoài tài liệu (14) | 0.796 | 0.846 | 0.868 |

Hai phân bố chồng lên nhau. Ngưỡng 0.85 chặn 9/14 câu ngoài nhưng chặn nhầm 1/18 (một câu hỏi tiếng Anh); ngưỡng không chặn nhầm câu nào (0.81) chỉ chặn được 1/14.

### 6.5. Kiểm thử tự động
Đạt: `test_langgraph_offline`, `test_structured_output`, `test_context_budget`, `test_graph_rules`, `test_hybrid_retriever`, `test_graph_builder`, `test_import_entity_graph`, và `test_vector_rag` (model thật). `test_vector_rag` dùng vài đoạn mẫu và câu lạc đề dễ, nên **không phản ánh** được lỗi ở mục 6.3.

### 6.6. Số đo Phase 4A (môn mẫu, 25/12/2026)

| Câu hỏi | Kết quả | Tổng thời gian |
| :--- | :--- | :--- |
| `OS101` "What is undersampling?" | đúng, có trích dẫn | 73.0s |
| như trên, `--think` | đúng, không lộ thẻ `<think>` | 126.6s |
| `OS101` "Giải thích thuật toán Banker." | Grader từ chối | 26.2s |
| `CS101` "How does the TCP three-way handshake work?" | Grader từ chối | 19.2s |
| `CS101` câu TCP bằng tiếng Việt | Grader từ chối | 23.4s |

### 6.7. Giới hạn đã biết
- Grader mặc định `gate` vẫn lọt câu ngoài tài liệu (3/36: batch normalization, chu trình Euler, sắc số) và chặn nhầm câu trả lời được (8/36: 4 do truy hồi trượt, 4 do chấm thấp). Với `RAG_GRADER=batch`, câu ngoài tài liệu cùng lĩnh vực hay bị bịa kèm trích dẫn sai.
- Chưa có bước `groundedness check` sau khi sinh câu trả lời.
- Ở `top_k=4`, đoạn cha bị loại sau khi truy xuất nên grader có thể nhận ít đoạn hơn (câu Dijkstra chỉ còn 2).
- Grader lỗi thì cho qua đoạn (fail-open).
- Vòng viết lại câu hỏi (`max_rewrites=1`) đã thử trên 5 câu, một lần: cứu 0/2 câu chặn nhầm và làm câu ngoài tài liệu chậm hơn, nên vẫn tắt.
- Câu trả lời có lúc lẫn tiếng Trung (1 trong 288 lần chạy ở mục 6.9, cấu hình hybrid `top_k=8`).
- Câu trả lời tiếng Việt đôi khi lặp lại dòng `Nguồn đã tra cứu`.

---

### 6.8. Router và hội thoại nhiều lượt (29/12/2026)

Truy xuất theo lựa chọn của router, 15 câu `hoc_sau`, có bỏ đoạn cha như trong graph (nên khác bảng 6.2):

| Cách truy xuất | vector | graph | hybrid | router |
|---|---|---|---|---|
| Recall@4 | 0.783 | 0.661 | 0.800 | 0.783 |
| Recall@8 | 0.800 | 0.756 | **0.939** | 0.889 |

Router chọn `vector` 8 câu, `hybrid` 4, `graph` 3, tốn thêm ~7 s mỗi câu và **kém hơn luôn dùng hybrid**. Vì vậy router tắt mặc định.

Hội thoại: đã thử một chuỗi 4 lượt với model thật (câu nối tiếp, câu đổi chủ đề, câu ngoài tài liệu), cả 4 đúng. Khi viết lại câu hỏi phải xóa cache prompt của llama.cpp (`reset_prompt_cache`), nếu không cùng một prompt có lúc giữ nguyên chữ "nó". Mới thử ít trường hợp.

### 6.9. Chốt `top_k` và kiểu truy hồi trên 72 câu (30/12/2026)

Bộ 72 câu trên 4 môn: 36 câu trả lời được, 36 câu ngoài tài liệu (gồm câu "bẫy gần": thuật ngữ có xuất hiện nhưng không được giải thích). Câu hỏi soạn kèm trợ lý AI, người phát triển duyệt. Grader `gate`, `temperature=0.0`, xóa cache prompt trước mỗi câu, mỗi cấu hình chạy trọn **một lần**, không lỗi grader.

| Cấu hình | Từ chối đúng | Trả lời câu trong tài liệu | Trang chuẩn truy hồi được (\*) | Trang chuẩn vào prompt | Giây/câu (trung vị) |
|---|---|---|---|---|---|
| **vector `top_k=4`** | **33/36** | 28/36 | 32/57 | 26/57 | 91 |
| vector `top_k=8` | 31/36 | 31/36 | 38/57 | 32/57 | 163 |
| hybrid `top_k=8` | 29/36 | 31/36 | 44/57 | 35/57 | 176 |
| hybrid `top_k=4` | 31/36 | 29/36 | 36/57 | 29/57 | 85 |

(\*) Chỉ bước truy hồi, không gọi LLM. Trang chuẩn tính trên 35 câu (một câu chưa gắn trang).

Theo môn (từ chối đúng · trả lời):

| Cấu hình | `hoc_sau` | OOP | Đồ thị | AI |
|---|---|---|---|---|
| vector `top_k=4` | 12/13 · 14/15 | 7/7 · 6/8 | 6/8 · 4/7 | 8/8 · 4/6 |
| vector `top_k=8` | 12/13 · 14/15 | 6/7 · 7/8 | 5/8 · 6/7 | 8/8 · 4/6 |
| hybrid `top_k=8` | 12/13 · 14/15 | 5/7 · 7/8 | 4/8 · 6/7 | 8/8 · 4/6 |
| hybrid `top_k=4` | 12/13 · 13/15 | 6/7 · 7/8 | 5/8 · 5/7 | 8/8 · 4/6 |

**Quyết định: giữ vector `top_k=4`.** Quy tắc ghi trước khi chạy: loại cấu hình từ chối đúng ít hơn mốc (vector `top_k=4`) quá 1 câu, vì bịa kèm trích dẫn tệ hơn chặn nhầm. Ba cấu hình còn lại đều bị loại.

- Chênh lệch nhỏ: `top_k=8` trả lời thêm 3 câu và lọt thêm 2 câu; cỡ mẫu này không phân biệt được bằng thống kê.
- "Trả lời" chưa phải "trả lời đúng": mới đọc tay một phần, chưa chấm theo ý chính.
- Trang chuẩn là số đếm thấp: vài câu trả lời đúng từ trang khác.
- `gate` được thiết kế trên `hoc_sau`. Trên ba môn còn lại, vector `top_k=4` chỉ trả lời 14/21 câu.
- Số ở đây không so trực tiếp được với mục 6.3 (bộ câu khác, có xóa cache prompt).

---

## 7. Lộ trình: phần nào xong lúc nào

| Phần của dự án | Xong vào | Trạng thái |
| :--- | :--- | :--- |
| Nền tảng: database, chạy model Qwen, đọc tài liệu | 21/12/2026 | ✅ Xong |
| Hỏi đáp bằng tìm kiếm vector (LangChain) | 23/12/2026 | ✅ Xong |
| Luồng LangGraph cơ bản: tìm → chấm → trả lời | 26/12/2026 | ✅ Xong |
| Đồ thị khái niệm + truy xuất hybrid | 28/12/2026 | ✅ Xong bản đầu |
| Grader chấm từng đoạn | 29/12/2026 | ✅ Xong (`gate` là mặc định) |
| Từ chối đúng câu hỏi ngoài tài liệu | 29/12/2026 | ✅ Xong bản đầu (`gate`, mặc định) |
| LangGraph đầy đủ: router chọn vector / graph / hybrid | 29/12/2026 | ✅ Router xong bản đầu (tắt mặc định) |
| Bộ đánh giá 72 câu trên 4 môn | 29/12/2026 | ✅ Xong |
| Chốt `top_k` và kiểu truy hồi theo số đo | 30/12/2026 | ✅ Xong (vector, `top_k=4`) |
| Tạo quiz (LangGraph `interrupt()`) | 15/01/2027 | ⏳ Dự kiến |
| Test hội thoại nhiều lượt với model thật | 18/01/2027 | ⏳ Dự kiến (hội thoại đã có bản đầu) |
| README và báo cáo cuối | 22/01/2027 | ⏳ Dự kiến |

Tạm hoãn, chưa xếp lịch: quan hệ có kiểu trong đồ thị (typed relations) và duyệt đồ thị bằng NetworkX.

Chi tiết công việc từng phần: [TODO.md](TODO.md).
