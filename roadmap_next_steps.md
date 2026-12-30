# Lộ trình các việc tiếp theo

Lập ngày 29/12/2026, thay thứ tự của bản kế hoạch trước đó.
Các ngày dưới đây là đề xuất.

| Thứ tự | Phần | Đến ngày | Trạng thái |
|---|---|---|---|
| 1 | Bộ đánh giá 4 môn | 31/12/2026 | Xong ngày 29/12: 72 câu |
| 2 | Chốt `top_k` và kiểu truy hồi theo số đo | 03/01/2027 | Xong ngày 30/12: `vector`, k=4 |
| 3 | Quiz (subgraph, `interrupt()`) | 15/01/2027 | Chưa làm |
| 4 | Test hội thoại nhiều lượt | 18/01/2027 | Chưa làm |
| 5 | README và báo cáo cuối | 22/01/2027 | Chưa làm |

## 1. Bộ đánh giá

72 câu đã xác nhận (36 trả lời, 36 từ chối), đã kiểm tra bằng
`scripts/check_eval_questions.py` cho từng môn.

- 2 trích dẫn từ quiz scan mang cờ `"ocr": true`: script không kiểm được, đã đối chiếu với DB.
- `ai-astar` chưa có trang gold, nên số đo trang gold tính trên 35 câu.
- Bản trước khi gộp: `data/backups/ab_questions.before_merge_20261229.jsonl`.
- `data/` đang bị gitignore. Cân nhắc đưa bộ câu hỏi vào thư mục `eval/` được theo dõi,
  sau khi xem lại các đoạn trích từ tài liệu môn học.

## 2. Chốt `top_k` và kiểu truy hồi

Giữ grader `gate`, chạy 4 cấu hình trên cả 72 câu, theo thứ tự: vector k=4 (mốc), vector k=8,
hybrid k=8, hybrid k=4. Prompt cache được xoá trước mỗi câu.

Quy tắc chọn (ghi trước khi có kết quả):

1. Loại cấu hình từ chối đúng ít hơn mốc quá 1 câu. Bịa đáp án kèm trích dẫn tệ hơn
   từ chối nhầm.
2. Trong số còn lại, chọn cấu hình trả lời được nhiều câu trong tài liệu nhất, rồi đến
   số trang gold vào được prompt.
3. Nếu chênh không quá 1 câu: chọn `vector` trước `hybrid`, k nhỏ trước k lớn.

Đọc tay các câu ngoài tài liệu bị trả lời. Báo riêng từng môn: `gate` được thiết kế trên
`hoc_sau`, ba môn còn lại là dữ liệu mới.

### Kết quả (chạy đêm 29/12, mỗi cấu hình một lần, 0 lỗi grader)

| Cấu hình | Từ chối đúng /36 | Trả lời câu trong tài liệu /36 | Trang gold vào prompt /57 | Giây/câu (trung vị) |
|---|---|---|---|---|
| **vector k=4** | **33** | 28 | 26 | 91 |
| vector k=8 | 31 | 31 | 32 | 163 |
| hybrid k=8 | 29 | 31 | 35 | 176 |
| hybrid k=4 | 31 | 29 | 29 | 85 |

Theo môn (từ chối đúng · trả lời):

| Cấu hình | hoc_sau | OOP | Đồ thị | AI |
|---|---|---|---|---|
| vector k=4 | 12/13 · 14/15 | 7/7 · 6/8 | 6/8 · 4/7 | 8/8 · 4/6 |
| vector k=8 | 12/13 · 14/15 | 6/7 · 7/8 | 5/8 · 6/7 | 8/8 · 4/6 |
| hybrid k=8 | 12/13 · 14/15 | 5/7 · 7/8 | 4/8 · 6/7 | 8/8 · 4/6 |
| hybrid k=4 | 12/13 · 13/15 | 6/7 · 7/8 | 5/8 · 5/7 | 8/8 · 4/6 |

**Chốt `vector`, k=4** theo quy tắc trên: ba cấu hình còn lại từ chối đúng ít hơn mốc 2–4 câu.

Cần nhớ khi đọc số:

- Chênh lệch nhỏ. k=8 trả lời thêm 3 câu và lọt thêm 2 câu so với k=4; với cỡ mẫu này không
  phân biệt được bằng thống kê. Quyết định dựa vào thứ tự ưu tiên, không phải k=4 "giỏi hơn".
- "Trả lời" chưa phải "trả lời đúng": mới đọc tay một phần, chưa chấm theo `key_points`.
- Trang gold là số đếm thấp: vài câu trả lời đúng từ trang khác trang gold.
- `hybrid` lấy được nhiều trang gold hơn nhưng lọt nhiều câu hơn.

Giới hạn còn lại ở k=4:

- 8/36 câu trong tài liệu bị chặn nhầm: 4 do truy hồi trượt trang gold, 4 do `gate` chấm thấp
  dù đã lấy được.
- Trên ba môn mới chỉ trả lời 14/21, so với 14/15 của `hoc_sau`.
- 3 câu ngoài tài liệu vẫn được trả lời bịa kèm trích dẫn (batch normalization, chu trình
  Euler, sắc số). Chưa có bước kiểm tra căn cứ.
- `hybrid` k=8 có một câu trả lời lẫn tiếng Trung (`ly_thuyet_do_thi-10`).

## 3. Quiz

Một subgraph LangGraph riêng, lệnh `python -m scripts.tools quiz -c <môn>`.

- Người học **tự gõ chủ đề**. Không chọn khái niệm ngẫu nhiên từ đồ thị, vì danh sách
  thực thể còn nhiễu ("shape", "same", "1 chiều").
- Lấy đoạn tài liệu theo chủ đề; dùng `graph_node_mentions` để mở rộng trang
  (trong DB không có bảng `entity_chunks`).
- Sinh trắc nghiệm bằng structured output; **code chấm đáp án** và **code gắn trích dẫn**
  (tên file, trang), không để LLM tự viết.
- Chờ người học trả lời bằng `interrupt()` và tiếp tục bằng `Command(resume=...)`,
  trạng thái lưu qua PostgreSQL Checkpointer.
- Lưu ý: vài đoạn code trong tài liệu đồ thị có lỗi (Floyd, trang 13 buổi 3), nên câu hỏi
  về code cần người xem lại.

## 4. Test hội thoại nhiều lượt (model thật)

- Câu nối tiếp dùng đại từ ("ưu điểm của thuật toán đó?").
- Đổi chủ đề đột ngột.
- Lượt trước bị từ chối, lượt sau hỏi đúng tài liệu.
- Hỏi tiếp ngay sau một lượt bị từ chối ("vậy nó khác gì?").

## 5. README và báo cáo

- Bảng số đo của bước 2, giới hạn đã biết.
- Sơ đồ luồng sinh từ `build_graph(...).get_graph().draw_mermaid()`.
- Một hai ví dụ chạy thật.
- Sửa lại: `Recall@8 = 0,939` và `MRR@8 = 0,867` chỉ đo trên 15 câu `hoc_sau`.

## Đã bỏ hoặc hoãn

| Việc | Quyết định | Lý do |
|---|---|---|
| Vòng lặp CRAG (viết lại câu hỏi khi `gate` từ chối) | Bỏ | Thử 5 câu, một lần chạy: cứu 0/2 câu chặn nhầm; 3/3 câu ngoài tài liệu vẫn bị từ chối nhưng chậm hơn (30→133, 62→104, 71→136 giây). Mới thử prompt viết lại hiện tại, chưa thử bản đổi VI↔EN. |
| Intent router | Hoãn | Quiz là lệnh riêng nên chưa cần thêm một lần gọi LLM. |
| Đặt `retry_count` | Đã có | Là `rewrite_count` và `max_rewrites` (mặc định 0). |

## Dọn dẹp (khi rảnh)

- Sửa chú thích "Windows DLL clashes" trong `ocr_processor.py` (chỉ sửa lời, giữ thứ tự import).
- Đổi `torch` sang bản CPU nếu cần chỗ trống (hiện còn 99 GB).
