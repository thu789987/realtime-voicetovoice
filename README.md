# Voice Bot local (LM Studio + tra Google)

Pipeline: Mic → Silero VAD (phát hiện lúc bắt đầu/ngừng nói) → STT (giọng→chữ) → LM Studio (LLM, tự gọi tool tra Google khi cần) → TTS (chữ→giọng) → Loa.

Đây là bot **turn-based** (nói xong mới tới lượt bot trả lời), không phải full-duplex như OpenAI Realtime (chưa ngắt lời được khi bot đang nói) — đây là cách khả thi nhất để chạy hoàn toàn local trên máy bàn bằng các model mã nguồn mở.

## 1. Cài Python

Cài **Python 3.11** từ https://www.python.org/downloads/ (bản cài đặt bình thường, cần quyền admin để tick "Add python.exe to PATH" cho tiện). Không dùng bản Microsoft Store vì hay bị lỗi alias khiến lệnh `python` không trỏ đúng chỗ.

Kiểm tra sau khi cài (mở terminal mới):
```powershell
python --version
```

## 2. Cài thư viện

```powershell
cd "C:\o D\Claude Code\Home page 2\voice-bot"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Nếu PowerShell chặn script (`Activate.ps1` bị lỗi execution policy), chạy 1 lần:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**Lưu ý về `silero-vad`:** package này chạy VAD qua `onnxruntime` (nhẹ, không cần GPU), về lý thuyết không cần cài `torch`. Nhưng vì chưa test thực tế trên máy nào, nếu lúc `pip install` bạn thấy nó kéo theo `torch` (dòng log sẽ có chữ `Collecting torch...`, tải thêm vài trăm MB), cứ báo lại — có cách viết lại phần gọi model bằng `onnxruntime` thuần để né hẳn torch.

## 3. Cài & cấu hình LM Studio (bộ não LLM)

1. Tải LM Studio: https://lmstudio.ai
2. Trong tab **Search**, tải 1 model.
3. Load model đó trong tab **Chat**, sang tab **Developer**, bật **Local Server** (mặc định `http://localhost:1234`).
4. Ghi lại đúng tên model hiển thị (vd `qwen2.5-7b-instruct`) — điền vào `.env` ở bước 5.

### Chọn model nào?

Bot cần model **hỗ trợ tool/function calling** (tự quyết định khi nào gọi công cụ search) — không phải model LLM nào cũng làm được việc này tốt. Trong LM Studio, các model có hỗ trợ thường có icon cái cờ lê (tool use) khi tìm trong tab Search.

| Model | Kích thước | Nhận xét |
|---|---|---|
| **Qwen2.5-14B-Instruct** (GGUF, quant Q4_K_M) | ~9GB | **Khuyên dùng** — với RTX 3060 12GB fit thoải mái, trả lời thông minh hơn hẳn bản 7B, tool-calling tốt, tiếng Việt tự nhiên |
| Qwen2.5-7B-Instruct (Q4_K_M) | ~4.5GB | Nhẹ, nhanh hơn, còn dư nhiều VRAM để chạy STT (faster-whisper) trên GPU cùng lúc — chọn bản này nếu muốn độ trễ thấp nhất |
| Llama-3.1-8B-Instruct (Q4_K_M) | ~5GB | Tool-calling native tốt, tiếng Anh rất mạnh, tiếng Việt ổn nhưng thua Qwen |
| Hermes-3-Llama-3.1-8B (Q4_K_M) | ~5GB | Bản fine-tune chuyên cho function-calling/agent, đáng thử nếu Qwen gọi tool không ổn định |
| Mistral-Nemo-Instruct-2407 (12B, Q4_K_M) | ~7GB | Đa ngôn ngữ tốt, tool-calling ổn, phương án thay thế cân bằng |

Với GPU 12GB, trong LM Studio chỉnh **GPU Offload** (số layer đẩy lên GPU) lên **tối đa/full** — cả model 7B lẫn 14B quant Q4 đều fit gọn vào VRAM, chạy nhanh hơn nhiều so với CPU. Lưu ý nếu chạy đồng thời LLM 14B (~9GB) + faster-whisper trên GPU (`WHISPER_DEVICE=cuda`) thì tổng VRAM có thể sát ngưỡng 12GB — nếu gặp lỗi hết VRAM, chuyển whisper về CPU hoặc dùng bản LLM 7B.

## 4. Chọn giọng đọc — TTS (chữ → giọng nói)

Project đang dùng sẵn **Piper TTS** (nhẹ, chạy tốt trên CPU, gần như tức thời) nhưng bạn có thể đổi sang lựa chọn khác tuỳ nhu cầu:

| Công cụ | Chất lượng | Tốc độ | Ghi chú |
|---|---|---|---|
| **Piper TTS** (đang dùng) | Khá, hơi "robot" nhẹ | Rất nhanh, chạy tốt trên CPU | Có sẵn giọng tiếng Việt `vi_VN-vais1000-medium` và nhiều giọng tiếng Anh (`en_US-lessac`, `en_US-ryan`, `en_US-amy`...), tải model tại kho Hugging Face `rhasspy/piper-voices` |
| **MeloTTS** | Tự nhiên hơn Piper | Nhanh, chạy được CPU | Cộng đồng đã bổ sung giọng tiếng Việt, đáng thử nếu muốn nghe tự nhiên hơn mà vẫn nhẹ |
| **Coqui TTS / XTTS-v2** | Rất tự nhiên, hỗ trợ **clone giọng** từ vài giây audio mẫu | Với RTX 3060 chạy khá nhanh, gần realtime | Không có giọng tiếng Việt chính thức, cần model cộng đồng fine-tune; phù hợp nếu muốn bot có giọng đặc trưng riêng |
| **Bark** (Suno AI) | Tự nhiên, có cảm xúc/ngữ điệu | Rất chậm | Không hợp cho realtime turn-based, phù hợp hơn cho tạo audio offline |
| Model VITS tiếng Việt cộng đồng (vd nhóm VinAI, Zalo AI trên Hugging Face) | Tuỳ model | Tuỳ model | Cần tự tìm và test, chất lượng không đồng đều |

**Khuyến nghị:** giữ Piper để chạy mượt trước, sau khi mọi thứ hoạt động ổn thì thử đổi sang MeloTTS hoặc XTTS-v2 nếu muốn giọng tự nhiên hơn.

### Tải giọng Piper tiếng Việt

Tải 2 file (model + config) từ kho giọng Piper chính thức trên Hugging Face:
https://huggingface.co/rhasspy/piper-voices/tree/main/vi/vi_VN/vais1000/medium

- `vi_VN-vais1000-medium.onnx`
- `vi_VN-vais1000-medium.onnx.json`

Đặt cả 2 file vào thư mục `voice-bot/models/`.

### Giọng tiếng Anh (nếu muốn bot nói được tiếng Anh)

Cùng kho Hugging Face trên, thư mục `en/en_US/<tên giọng>/<chất lượng>/`, ví dụ `en_US-lessac-medium` hoặc `en_US-ryan-high` (chất lượng cao hơn thì file nặng hơn, chậm hơn chút). Tải cặp `.onnx` + `.onnx.json` tương tự, đổi `PIPER_MODEL_PATH`/`PIPER_CONFIG_PATH` trong `.env` để dùng, hoặc tự mở rộng code để chọn giọng theo ngôn ngữ phát hiện được.

## 5. STT (giọng nói → chữ) — có lựa chọn khác ngoài faster-whisper không?

Project đang dùng **faster-whisper** (bản tối ưu tốc độ của Whisper - OpenAI, mã nguồn mở, đa ngôn ngữ, nhận diện tiếng Việt khá tốt). Lựa chọn khác:

- **whisper.cpp** — bản C++ thuần, rất nhẹ, chạy tốt trên máy yếu, nhưng thiết lập binding Python phức tạp hơn faster-whisper.
- **PhoWhisper** (VinAI) — Whisper được fine-tune riêng cho tiếng Việt, độ chính xác tiếng Việt thường tốt hơn Whisper gốc. Có trên Hugging Face, tương thích với `transformers`, đáng thử nếu thấy faster-whisper nhận sai nhiều từ tiếng Việt.

## 6. Bot tra Google hoạt động như thế nào?

Đây là cơ chế **tool-calling / function-calling** — cách LLM "gọi công cụ" khi cần:

1. Khi gửi câu hỏi lên LM Studio, code (`llm_client.py`) gửi kèm 1 khai báo: "có công cụ tên `search_google`, nhận vào 1 chuỗi từ khoá, dùng khi câu hỏi cần thông tin mới/thời sự".
2. Model tự đọc câu hỏi người dùng và **tự quyết định**: nếu là kiến thức chung nó trả lời thẳng; nếu cần dữ liệu mới (giá cả, tin tức, sự kiện gần đây...) nó trả về một `tool_call` yêu cầu gọi `search_google` với từ khoá cụ thể — chứ không tự bịa câu trả lời.
3. Code phát hiện `tool_call`, chạy hàm `search_web()` thật trong `tools/search.py`, lấy vài kết quả (tiêu đề + tóm tắt + link).
4. Kết quả này được đưa lại vào lịch sử hội thoại (role `tool`) và gửi lại toàn bộ lên model lần nữa.
5. Model đọc kết quả tìm kiếm, tổng hợp thành câu trả lời tự nhiên bằng tiếng Việt.
6. Câu trả lời cuối được đưa qua Piper để đọc ra loa.

**Lưu ý về "Google":** để dùng Google Search *thật* cần Google Custom Search JSON API — phải tạo project trên Google Cloud, bật API, tạo Search Engine ID tại https://programmablesearchengine.google.com, có free tier 100 query/ngày rồi tính phí. Vì việc này cần đăng ký tài khoản/API key khá lằng nhằng cho bản demo, code hiện dùng **DuckDuckGo** (`ddgs` package) — miễn phí, không cần đăng ký, chất lượng kết quả tương đương cho phần lớn câu hỏi thông thường. Nếu bạn thực sự cần đúng kết quả Google (SEO, dữ liệu đặc thù...), đổi `tools/search.py` sang gọi Google Custom Search API là được, phần còn lại (tool-calling flow) không đổi.

## 7. Tạo file .env

File `.env` là bản cấu hình thật (file `.env.example` chỉ là bản mẫu, code không đọc file này).

### Cách tạo (chọn 1 trong 2)

- **Cách 1 — terminal** (đứng trong thư mục `voice-bot`):
  ```powershell
  copy .env.example .env
  ```
- **Cách 2 — File Explorer:** mở `.env.example` bằng Notepad → **File > Save As** → đặt tên `.env` (nhớ bật hiện phần mở rộng file trong Explorer để chắc chắn không bị lưu thành `.env.txt`).

### Sau khi tạo, mở `.env` và sửa các dòng sau

| Biến | Sửa thành | Khi nào cần sửa |
|---|---|---|
| `LM_STUDIO_MODEL` | Đúng tên model đang load trong LM Studio (xem tab Developer hoặc Chat) | **Luôn phải sửa**, nếu không đúng tên bot sẽ báo lỗi "model not found" |
| `LANGUAGE` | `vi` hoặc `en` | Muốn đổi ngôn ngữ nghe/nói của bot (mặc định `vi`) — xem thêm mục 6 |
| `PIPER_MODEL_PATH` / `PIPER_CONFIG_PATH` | Đường dẫn tới 2 file giọng Piper đã tải ở mục 4 | Chỉ cần sửa nếu bạn tải giọng khác `vi_VN-vais1000-medium`, hoặc đổi `LANGUAGE=en` (bắt buộc phải đổi sang giọng tiếng Anh) |
| `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | `cuda` / `float16` | Muốn STT chạy nhanh hơn bằng GPU RTX 3060 (mặc định để `cpu`/`int8` cho chắc ăn chạy được ngay, không cần cài thêm gì) |
| `WHISPER_MODEL_SIZE` | `medium` hoặc `large-v3` | Muốn STT nhận diện tiếng Việt chính xác hơn (đánh đổi: chậm hơn `small`) |

Sửa xong nhớ **lưu file**, và mỗi lần đổi `.env` phải **khởi động lại bot** (`Ctrl+C` rồi chạy lại `python main.py`) thì mới áp dụng.

## 8. Chạy bot

Đảm bảo LM Studio đang bật Local Server và đã load model, sau đó:

```powershell
python main.py
```

Nói vào mic, bot sẽ tự phát hiện lúc bạn ngừng nói, chuyển thành chữ, hỏi LLM (LLM tự quyết định gọi `search_google` nếu câu hỏi cần thông tin mới), rồi đọc câu trả lời ra loa.

## 9. (Tuỳ chọn) Chat qua Telegram — bot vừa trả lời chữ vừa đọc ra loa

`telegram_bot.py` là **script riêng, độc lập với `main.py`** — dùng cái nào chạy cái đó, không ảnh hưởng nhau. Khi bạn gõ tin nhắn trên Telegram, bot sẽ: hỏi LLM (kèm tool tra Google như bình thường) → **gửi trả lời lại trong Telegram** → đồng thời **đọc trả lời đó ra loa máy tính đang chạy script**.

### Bước 1 — Tạo bot Telegram, lấy token

1. Mở Telegram, tìm và chat với **@BotFather**.
2. Gõ `/newbot`, đặt tên và username cho bot (username phải kết thúc bằng `bot`, vd `mybot_assistant_bot`).
3. BotFather trả về 1 chuỗi **token** dạng `123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ` — copy lại.

### Bước 2 — Lấy Telegram user ID của bạn

1. Chat với **@userinfobot** trên Telegram.
2. Nó trả lời ngay ID dạng số, vd `987654321` — đây là ID cá nhân của bạn, dùng để giới hạn chỉ mình bạn chat được với bot.

### Bước 3 — Điền vào `.env`

```
TELEGRAM_BOT_TOKEN=123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ
TELEGRAM_ALLOWED_USER_ID=987654321
```

**Bắt buộc điền `TELEGRAM_ALLOWED_USER_ID`** — nếu bỏ trống, script sẽ báo lỗi và không chạy (chặn từ đầu để tránh việc lỡ để trống rồi ai cũng nhắn được, vì bot có quyền gọi loa máy bạn và dùng tool search).

### Bước 4 — Chạy

```powershell
python telegram_bot.py
```

Mở Telegram, tìm đúng bot bạn vừa tạo (theo username đã đặt), gõ tin nhắn bất kỳ — bot sẽ trả lời trong Telegram và đọc ra loa máy bạn cùng lúc. Tin nhắn từ tài khoản Telegram khác (không đúng `TELEGRAM_ALLOWED_USER_ID`) sẽ bị bot lặng lẽ bỏ qua.

Muốn dùng cả mic (`main.py`) lẫn Telegram (`telegram_bot.py`) cùng lúc thì mở 2 cửa sổ terminal, chạy mỗi script 1 cửa sổ — chúng độc lập nhau, không dùng chung lịch sử hội thoại.

## Cấu trúc project

```
voice-bot/
  audio_io.py      # ghi âm có Silero VAD, phát audio ra loa
  stt.py            # faster-whisper: giọng -> chữ
  tts.py            # Piper: chữ -> giọng
  llm_client.py     # gọi LM Studio (OpenAI-compatible), vòng lặp tool-calling
  persona.py         # tính cách + "cuộc đời" hư cấu của bot - sửa trực tiếp file này để đổi nhân vật
  prompts.py         # ghép persona.py + chỉ dẫn kỹ thuật thành system prompt hoàn chỉnh
  tools/search.py   # tool tra cứu web (DuckDuckGo, không cần API key)
  main.py           # vòng lặp chính, giao tiếp qua mic + loa
  telegram_bot.py    # (tuỳ chọn) giao tiếp qua Telegram, đồng thời đọc ra loa
  models/           # đặt file giọng Piper (.onnx + .onnx.json) vào đây
```

## 10. Đặt tính cách / "cuộc đời" cho bot (persona)

Mặc định bot chỉ là "trợ lý giọng nói" chung chung — nếu hỏi kiểu "bạn từng đi xe buýt chưa?" nó dễ trả lời khô khan "tôi là AI nên không có trải nghiệm". Muốn bot **kể chuyện nhất quán** như có nhân vật thật, sửa file [persona.py](persona.py):

- Đổi tên, tuổi, quê quán, tính cách, và **vài kỷ niệm/sự kiện cụ thể** (càng chi tiết, bot kể càng nhất quán, đỡ bịa lung tung mỗi lần hỏi).
- Có 2 bản `PERSONA_VI` và `PERSONA_EN` tương ứng với biến `LANGUAGE` ở mục 7 — sửa cả 2 nếu dùng song ngữ.
- Không cần đụng vào `prompts.py` — file đó tự ghép persona với phần chỉ dẫn kỹ thuật (nhắc khi nào dùng tool search), sửa xong `persona.py` là áp dụng ngay lần chạy tiếp theo.

Vì lịch sử hội thoại được giữ trong 1 phiên chạy (`llm_client.py` lưu `self.messages`), bot sẽ tự nhất quán với những gì đã "kể" trước đó **trong cùng 1 lần chạy** `main.py`/`telegram_bot.py` — tắt rồi mở lại thì lịch sử mất, bot có thể kể hơi khác lần trước (đây là giới hạn bình thường, không phải bug).

## Ghi chú / hướng mở rộng

- Muốn phản hồi nhanh hơn: dùng model LLM nhỏ hơn (7B, quant Q4), Whisper `small`/`base`.
- Muốn bot ngắt lời được (barge-in) khi đang nói: cần chuyển sang xử lý bất đồng bộ, phức tạp hơn — MVP hiện tại là turn-based.
- Muốn tra cứu chính xác hơn DuckDuckGo: đổi `tools/search.py` sang Google Custom Search JSON API (cần API key + Search Engine ID, free 100 query/ngày).
- Muốn giọng tự nhiên hơn: thử MeloTTS hoặc Coqui XTTS-v2 thay Piper (xem mục 4).
- Muốn nhận diện tiếng Việt chính xác hơn: thử PhoWhisper thay faster-whisper (xem mục 5).
- Muốn mic và Telegram dùng chung 1 lịch sử hội thoại thay vì tách biệt: cần gộp 2 script lại, chạy chung 1 tiến trình bằng thread/asyncio — phức tạp hơn đáng kể so với 2 script độc lập hiện tại.
