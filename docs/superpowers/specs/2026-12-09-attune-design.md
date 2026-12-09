# Attune — Thiết kế (spec)

> Tên "Attune" là tên tạm, đổi được ở Task 1 của kế hoạch.
> Ngày: 2026-12-09. Nguồn ý tưởng: buổi hỏi đáp (grilling) cùng ngày.

## 1. Vấn đề

Người nói tiếng Anh không bản xứ có giọng riêng nên app nhận giọng (speech-to-text) hay nhận sai, nhất là với từ chuyên ngành. Attune cho từng người tự luyện model nhận giọng cho quen giọng mình, ngay trên máy của họ.

## 2. Quyết định đã chốt

| Chủ đề                    | Quyết định                                                                                                                                                                                           |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Nền tảng                  | App máy tính (Windows/Mac/Linux), lấy code Handy (MIT, commit `bd77b22`) rồi làm thành app riêng. Giữ LICENSE và ghi công Handy.                                                                     |
| Mô hình phát hành         | Miễn phí, mã nguồn mở. Bản đầu là bản thử để chính tác giả dùng.                                                                                                                                     |
| Ngôn ngữ người nói        | Chỉ tiếng Anh.                                                                                                                                                                                       |
| Riêng tư                  | Giọng nói và file ghi âm không bao giờ rời khỏi máy. Chỉ chữ (chủ đề, mô tả) được gửi đi, và chỉ khi người dùng chọn AI online.                                                                      |
| Luyện phổ thông (General) | Bắt buộc trước khi luyện chuyên ngành. Phiên đầu khoảng 5–10 phút (60 câu). Muốn chính xác hơn thì đọc thêm từng phiên 30 câu. Câu soạn sẵn, phủ các âm khó với người không bản xứ.                  |
| Luyện chuyên ngành        | Tùy chọn. Người dùng nhập **chủ đề + mô tả bối cảnh** (thường làm gì, nói gì với máy tính). AI viết danh sách từ và câu để đọc. App có sẵn 4 gói mẫu.                                                |
| AI viết bài               | Người dùng chọn. Mặc định là AI chạy trên máy (Ollama tại `http://localhost:11434/v1`). Có thể chọn nhà cung cấp online đã có trong Handy (OpenAI, Anthropic, OpenRouter, …) bằng khóa API của mình. |
| Đọc sai, vấp, ồn          | Đọc từng câu một. App tự kiểm tra; câu không đạt thì xin đọc lại (xem §5).                                                                                                                           |
| Kết quả                   | Hiện điểm nhận đúng **trước / sau**. Nếu sau không tốt hơn thì giữ model cũ.                                                                                                                         |
| Học tiếp                  | Người dùng sửa chữ trong Lịch sử thì app gom lại. Gom đủ 20 câu thì hỏi "Luyện thêm với 20 câu này nhé?". Không bao giờ tự luyện mà không hỏi.                                                       |
| Hồ sơ                     | Một giọng cho mỗi máy, nhiều gói chuyên ngành bật/tắt được.                                                                                                                                          |
| Máy yếu                   | Kiểm tra máy, báo trước thời gian, luyện chạy ngầm, xong thì báo. Máy quá yếu thì chỉ dùng cách dạy từ vựng (custom words), không luyện model.                                                       |
| Chia sẻ                   | Gói chuyên ngành (chỉ chữ, không có giọng) xuất ra hoặc nhập vào bằng file. Thư viện chung trên GitHub có ngay từ bản đầu. 4 gói mẫu đi kèm app.                                                     |

## 3. Kiến trúc

```
Attune (Tauri: Rust + React, fork Handy)
 ├─ Phần có sẵn của Handy: phím tắt, thu âm, nhận giọng (transcribe-cpp, GGUF), dán chữ, lịch sử, gọi AI (llm_client)
 ├─ voice/ (Rust, mới): kho mẫu giọng, bộ câu, kiểm tra chất lượng, WER, gói chuyên ngành, bộ viết bài AI, thư viện, chạy trainer
 ├─ components/voice/ (React, mới): mục "Voice training" ở sidebar
 └─ trainer/ (Python, mới, chạy bằng `uv`): probe máy, LoRA fine-tune Whisper, đổi sang GGUF, chấm điểm
```

Luồng luyện: các câu đã thu (WAV 16 kHz mono) → `trainer train` → LoRA trên `openai/whisper-small.en` (máy yếu: `openai/whisper-base.en`) → gộp LoRA vào model → safetensors F16 → `convert-whisper.py` (lấy từ transcribe.cpp `fcdf11c`, MIT) → `attune-voice-vN.gguf` → chấm điểm bằng gói Python `transcribe-cpp==0.6.0` (cùng engine với app) → nếu tốt hơn thì chép vào thư mục `models/` của app. Handy tự nhận file `.gguf` trong thư mục đó (`discover_custom_transcribe_models`), sau đó app chọn model mới.

## 4. Dữ liệu (đều nằm trong `app_data_dir/voice/`)

- `profile.json`: danh sách `VoiceSample { id, text, wav_file, source: general | pack:<id> | correction, split: train | test, recorded_at, trained: bool }`.
- `recordings/<sample_id>.wav`: 16 kHz mono f32.
- `packs/<pack_id>.json`: gói chuyên ngành đã cài.
- `models.json`: lịch sử luyện `{ version, model_id, base_model, accuracy_before, accuracy_base, accuracy_after, accepted, created_at }`.
- `jobs/<job_id>/`: file job và log của trainer, xóa khi xong.

Bộ test: 12 câu General cố định (`"test": true`) và cứ 5 câu của gói thì 1 câu là test. Mẫu sửa lỗi luôn là train. Điều kiện để luyện: có ít nhất 40 mẫu train và 10 mẫu test.

## 5. Kiểm tra chất lượng từng câu

Thứ tự kiểm tra (dừng ở luật đầu tiên khớp):

1. Câm: RMS < 0.005 hoặc `last_input_silent()` → **Từ chối** `Silent`.
2. Quá to: tỉ lệ mẫu có |s| ≥ 0.99 vượt 0.001 → **Từ chối** `TooLoud`.
3. Số giây / số từ < 0.15 → **Từ chối** `TooShort`; > 2.0 → **Từ chối** `TooLong`.
4. WER giữa câu mẫu và chữ model hiện tại nhận ra > 0.6 → **Hỏi lại** `Mismatch`: người dùng chọn "Giữ" hoặc "Đọc lại". Không từ chối thẳng, vì giọng lạ làm WER cao chính là dữ liệu cần thu.
5. Còn lại → **Nhận**.

Chuẩn hóa chữ trước khi tính WER (Rust và Python dùng chung bộ test `resources/training/normalize_cases.json`): chữ thường → gạch nối thành khoảng trắng → bỏ mọi ký tự không phải chữ, số, dấu `'` hoặc khoảng trắng → gộp khoảng trắng → cắt hai đầu.

## 6. Luyện và chấm điểm

- Phân hạng máy (`trainer probe`): có CUDA với VRAM ≥ 4 GB → `small.en`; Mac Apple Silicon (MPS) với RAM ≥ 16 GB → `small.en`; chỉ có CPU với RAM ≥ 16 GB → `small.en`; RAM ≥ 8 GB → `base.en`; còn lại → `vocab_only`.
- Thời gian ước tính = 120 s + số giây audio train × 5 epoch × k, với k: cuda/small 0.15, cuda/base 0.06, mps/small 0.6, mps/base 0.25, cpu/small 2.5, cpu/base 0.8. Cộng thêm 600 s nếu chưa có model gốc trong máy. Nếu ước tính > 3 giờ thì gợi ý hạ xuống `base.en`.
- Tham số LoRA: r=32, alpha=64, dropout=0.05, target `q_proj,k_proj,v_proj,out_proj,fc1,fc2`, lr 5e-4, warmup 10 bước, 5 epoch, batch hiệu dụng 8, seed 42.
- Điểm = (1 − WER gộp trên bộ test) × 100, làm tròn 1 chữ số. Chấm 3 model: model đang dùng ("trước"), model gốc chưa luyện, model vừa luyện ("sau"). **Nhận** model mới khi sau ≥ trước + 1.0; nếu không thì xóa file mới và giữ model cũ.
- Giữ tối đa 2 file `attune-voice-v*.gguf` (bản đang dùng và bản trước đó).
- Luyện chạy dưới dạng tiến trình con của app. Tiến độ gửi về qua JSON từng dòng; app tắt thì tiến trình con cũng tắt. Xong thì báo bằng thông báo của hệ điều hành.
- Rủi ro đã biết: nếu model đang dùng là Parakeet (model tiếng Anh tốt nhất của Handy), Whisper sau khi luyện vẫn có thể thua nó. Khi đó app giữ Parakeet và hiện đủ 3 điểm để người dùng thấy rõ.

## 7. Gói chuyên ngành

Định dạng (schema 1): `{ schema: 1, id, title, description, language: "en", terms: [string], sentences: [{ id, text }], source: preset | generated | library | imported, author? }`.
Điều kiện hợp lệ: id khớp `^[a-z0-9-]{3,48}$`; có 10–100 từ; có 20–60 câu; mỗi câu 6–30 từ; mỗi từ trong `terms` xuất hiện (không phân biệt hoa thường) trong ít nhất một câu.
Bật một gói thì các `terms` của nó được thêm vào custom words khi nhận giọng (không sửa danh sách custom words người dùng tự nhập).
Gói mẫu: `software-dev`, `medical`, `business-meetings`, `academic-research`.
Bộ viết bài AI: tạo 30 câu (6–25 từ, văn nói tự nhiên, đúng bối cảnh người dùng mô tả) và 20–60 từ. Nếu không hợp lệ thì thử lại 1 lần, vẫn lỗi thì báo lỗi.
Thư viện: thư mục `pack-library/` trong repo của Attune, gồm `index.json` = `{ schema: 1, packs: [{ id, title, description, path, sha256 }] }`. App tải `index.json` từ `PACK_LIBRARY_INDEX_URL`, kiểm tra sha256 trước khi cài. Muốn đóng góp gói thì gửi pull request (hướng dẫn trong `pack-library/README.md`).

## 8. Ngoài phạm vi bản đầu

Ngôn ngữ khác tiếng Anh; nhiều hồ sơ giọng; luyện trên server; tự động luyện ngầm không hỏi; nút quay về model cũ trong giao diện; đóng gói sẵn Python (bản đầu yêu cầu người dùng tự cài `uv`, app sẽ hướng dẫn).
