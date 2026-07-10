# Test nhanh trên Google Colab (không cần cài gì ở máy bạn)

2 phần độc lập, chạy phần nào cũng được, không phụ thuộc nhau:
- **Phần A — Test giọng đọc (Piper TTS):** không cần STT, chỉ gõ text → nghe thử giọng đọc ra sao.
- **Phần B — Test logic LLM + tool search:** dùng Ollama thay LM Studio tạm thời để test tool-calling.

Mở https://colab.research.google.com, tạo notebook mới, dán từng cell theo thứ tự trong phần bạn muốn test, chạy lần lượt (Shift+Enter).

---

## Phần A — Test giọng đọc (Piper TTS)

Test đúng logic trong [tts.py](tts.py) — gõ 1 câu, nghe thử giọng `vi_VN-vais1000-medium` đọc ra sao, không cần ghi âm/STT gì cả.

### Cell A1 — Cài piper-tts

```python
!pip install -q piper-tts
```

### Cell A2 — Tải giọng tiếng Việt

```python
!wget -q https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx
!wget -q https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx.json
!ls -lh vi_VN-vais1000-medium.onnx*
```

Chạy xong phải thấy 2 file với dung lượng > 0 (file `.onnx` cỡ vài chục MB). Nếu file 0 byte hoặc lệnh `wget` báo lỗi 404, link trên Hugging Face có thể đã đổi đường dẫn — báo lại để tôi tìm link mới.

### Cell A3 — Đọc thử và nghe

```python
import numpy as np
from piper import PiperVoice
from IPython.display import Audio

voice = PiperVoice.load("vi_VN-vais1000-medium.onnx", config_path="vi_VN-vais1000-medium.onnx.json")


def synthesize(voice, text):
    # API của piper-tts đổi tên hàm giữa vài phiên bản, thử cả 2 kiểu cho chắc
    try:
        chunks = [np.frombuffer(b, dtype=np.int16) for b in voice.synthesize_stream_raw(text)]
    except AttributeError:
        chunks = [np.frombuffer(c.audio_int16_bytes, dtype=np.int16) for c in voice.synthesize(text)]
    return np.concatenate(chunks) if chunks else np.array([], dtype=np.int16)


text = "Xin chào, đây là bài kiểm tra giọng đọc tiếng Việt."
audio = synthesize(voice, text)

Audio(audio, rate=voice.config.sample_rate)
```

Chạy xong Colab sẽ hiện 1 thanh audio player ngay dưới cell — bấm play để nghe. Đổi biến `text` để thử câu khác.

Nếu Cell A3 báo lỗi (vd đổi API khác `synthesize_stream_raw`/`synthesize` cả 2 đều không đúng), gửi lại thông báo lỗi để tôi sửa hàm `synthesize()` ở trên và cả file `tts.py` thật trong project cho khớp phiên bản piper-tts hiện tại.

---

## Phần B — Test logic LLM + tool search trên Google Colab (không cần voice)

LM Studio không chạy được trong Colab, nên bản test này dùng **Ollama** thay thế tạm — cũng là 1 server local OpenAI-compatible giống LM Studio, chạy được headless (không cần GUI) trong Colab. Code test bên dưới dùng lại đúng logic tool-calling trong [llm_client.py](llm_client.py) và [tools/search.py](tools/search.py), nên nếu chạy đúng trên Colab thì gần như chắc chắn `llm_client.py` thật cũng chạy đúng khi trỏ về LM Studio ở nhà.

### Cell 1a — Cài zstd

Script cài Ollama cần `zstd` để giải nén, Colab không có sẵn nên cài trước. Thêm `apt-get update` và cờ `DEBIAN_FRONTEND=noninteractive` để né lỗi `debconf: apt-extracttemplates failed` hay gặp trên Colab (lỗi này làm apt-get dừng nửa chừng, cài chưa xong đã báo lỗi):

```python
!apt-get update -qq
!DEBIAN_FRONTEND=noninteractive apt-get install -y zstd
!zstd --version
```

Chạy xong phải thấy dòng in ra version của zstd (vd `*** Zstandard CLI (64-bit) v1.4.8 ***`) thì mới chắc chắn cài thành công — nếu không thấy, chạy lại cell này trước khi sang bước tiếp theo.

### Cell 1b — Cài Ollama

Tách riêng thành cell khác (chạy sau khi Cell 1a xác nhận zstd đã có):

```python
!curl -fsSL https://ollama.com/install.sh | sh
```

### Cell 2 — Chạy Ollama server nền + tải model

Dùng bản `qwen2.5:7b` (giống model khuyên dùng trong LM Studio ở README chính). Colab free có GPU T4 nên tải/chạy không quá chậm, nhưng vẫn mất vài phút cho lần tải đầu (~4.5GB).

```python
import subprocess, time

subprocess.Popen(["ollama", "serve"])
time.sleep(5)

!ollama pull qwen2.5:7b
```

Muốn nhanh hơn (đánh đổi chất lượng tool-calling kém ổn định hơn), đổi thành `qwen2.5:3b`.

### Cell 3 — Cài thư viện Python

```python
!pip install -q openai ddgs
```

### Cell 4 — Code test (y hệt logic trong llm_client.py + tools/search.py)

```python
import json
from openai import OpenAI

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS


def search_web(query: str, max_results: int = 5) -> str:
    with DDGS() as ddgs:
        results = list(ddgs.text(query, region="vn-vi", max_results=max_results))
    if not results:
        return "Không tìm thấy kết quả nào."
    return "\n".join(f"- {r['title']}: {r['body']} ({r['href']})" for r in results)


TOOLS_SCHEMA = [{
    "type": "function",
    "function": {
        "name": "search_google",
        "description": (
            "Tìm kiếm thông tin trên Internet. Dùng khi câu hỏi cần dữ liệu mới, "
            "thời sự, giá cả, sự kiện gần đây, hoặc thông tin ngoài kiến thức đã huấn luyện."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Từ khóa tìm kiếm"}},
            "required": ["query"],
        },
    },
}]

SYSTEM_PROMPT = (
    "Bạn là trợ lý giọng nói tiếng Việt, trả lời ngắn gọn, tự nhiên như đang nói chuyện "
    "(1-3 câu). Nếu câu hỏi cần thông tin mới, thời sự, giá cả hoặc dữ liệu hiện tại, "
    "hãy dùng công cụ search_google trước khi trả lời."
)

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
messages = [{"role": "system", "content": SYSTEM_PROMPT}]


def ask(user_text: str, max_tool_rounds: int = 3) -> str:
    messages.append({"role": "user", "content": user_text})
    for _ in range(max_tool_rounds):
        response = client.chat.completions.create(
            model="qwen2.5:7b",
            messages=messages,
            tools=TOOLS_SCHEMA,
            tool_choice="auto",
            temperature=0.7,
        )
        message = response.choices[0].message

        if message.tool_calls:
            messages.append(message.model_dump(exclude_none=True))
            for tool_call in message.tool_calls:
                if tool_call.function.name == "search_google":
                    args = json.loads(tool_call.function.arguments or "{}")
                    print(f"[tool_call] search_google(query={args.get('query')!r})")
                    result = search_web(args.get("query", ""))
                else:
                    result = f"Không hỗ trợ công cụ: {tool_call.function.name}"
                messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": result})
            continue

        reply = message.content or ""
        messages.append({"role": "assistant", "content": reply})
        return reply

    return "Xin lỗi, tôi chưa tìm được câu trả lời phù hợp."


# Câu không cần search - kỳ vọng LLM trả lời thẳng, không thấy dòng [tool_call]
print("Q1:", ask("Việt Nam có bao nhiêu tỉnh thành?"))
print()
# Câu cần thông tin mới - kỳ vọng thấy dòng [tool_call] search_google(...) trước khi có câu trả lời
print("Q2:", ask("Giá vàng SJC hôm nay bao nhiêu?"))
```

### Cách đọc kết quả (Phần B)

- **Q1** (không cần thông tin mới): nếu model trả lời thẳng, KHÔNG in ra dòng `[tool_call] search_google(...)` → đúng như kỳ vọng, model biết khi nào không cần tool.
- **Q2** (cần thông tin mới/thời sự): nếu thấy dòng `[tool_call] search_google(query='giá vàng SJC hôm nay')` (hoặc tương tự) rồi mới ra câu trả lời có số liệu cụ thể → tool-calling hoạt động đúng.
- Nếu Q2 không gọi tool mà vẫn bịa ra 1 con số → model chọn không tốt cho việc này, có thể cần đổi sang model khác (Hermes-3, hoặc chỉnh lại system prompt nhấn mạnh hơn) khi setup thật ở nhà với LM Studio.

Test này **không đụng gì tới máy bạn** — chạy hoàn toàn trên Colab, không ảnh hưởng tới project ở nhà. Xong việc thì đóng notebook lại là được, không cần dọn dẹp gì.

---

## Phần C — Test đầy đủ: bot trả lời bằng giọng nói (LLM + search + đọc ra loa)

Đây mới đúng là mô phỏng cái bot thật làm (trừ phần mic — bạn gõ text thay vì nói). **Bắt buộc phải chạy Phần A (Cell A1-A3) và Phần B (Cell 1a-4) xong trước, trong cùng 1 notebook Colab** — Phần C dùng lại `voice` (từ Phần A) và hàm `ask()` (từ Phần B) đã tạo sẵn ở 2 phần đó.

### Cell C1

```python
def ask_and_speak(text):
    reply = ask(text)
    print("Bot:", reply)
    audio = synthesize(voice, reply)
    return Audio(audio, rate=voice.config.sample_rate)


ask_and_speak("Giá vàng SJC hôm nay bao nhiêu?")
```

Chạy xong sẽ thấy dòng `Bot: ...` (có thể có dòng `[tool_call] search_google(...)` phía trên nếu model quyết định tra cứu), và bên dưới là thanh phát audio — bấm play để nghe bot đọc đúng câu trả lời đó. Đổi câu hỏi trong `ask_and_speak(...)` để thử nhiều câu khác nhau, kể cả gọi lại nhiều lần trong cùng 1 cell hoặc cell mới (biến `messages` ở Phần B vẫn giữ lịch sử hội thoại, giống bot thật).
