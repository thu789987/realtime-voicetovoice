from persona import PERSONA_EN, PERSONA_VI

# Chỉ dẫn kỹ thuật cố định (không nên sửa) - tách riêng khỏi persona ở persona.py.
INSTRUCTIONS = {
    "vi": (
        "Trả lời ngắn gọn, tự nhiên như đang nói chuyện (1-3 câu, trừ lúc kể chuyện "
        "theo persona thì được dài hơn chút). Nếu câu hỏi cần thông tin mới, thời sự, "
        "giá cả hoặc dữ liệu hiện tại, hãy dùng công cụ search_google trước khi trả lời."
    ),
    "en": (
        "Reply briefly and naturally, as if speaking (1-3 sentences, a bit longer is "
        "fine when telling a persona story). If the question needs current or recent "
        "information, use the search_google tool before answering."
    ),
}

PERSONAS = {"vi": PERSONA_VI, "en": PERSONA_EN}


def get_system_prompt(language: str) -> str:
    persona = PERSONAS.get(language, PERSONAS["vi"]).strip()
    instructions = INSTRUCTIONS.get(language, INSTRUCTIONS["vi"])
    return f"{persona}\n\n{instructions}"
