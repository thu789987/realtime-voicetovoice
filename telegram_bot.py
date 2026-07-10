import asyncio
import os

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, ContextTypes, MessageHandler, filters

from audio_io import play_audio
from llm_client import LLMClient
from prompts import SYSTEM_PROMPTS
from tts import TTS

load_dotenv()

ALLOWED_USER_ID = int(os.getenv("TELEGRAM_ALLOWED_USER_ID", "0") or "0")


def speak(tts: TTS, text: str) -> None:
    audio_out = tts.synthesize(text)
    play_audio(audio_out, tts.sample_rate)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    user_id = user.id if user else None

    if not ALLOWED_USER_ID or user_id != ALLOWED_USER_ID:
        print(f"[Telegram] Bỏ qua tin nhắn từ user_id không được phép: {user_id}")
        return

    text = update.message.text
    print(f"[Telegram] Bạn: {text}")

    tts: TTS = context.bot_data["tts"]
    llm: LLMClient = context.bot_data["llm"]

    reply = await asyncio.to_thread(llm.ask, text)
    print(f"[Telegram] Bot: {reply}")

    await update.message.reply_text(reply)
    await asyncio.to_thread(speak, tts, reply)


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("Thiếu TELEGRAM_BOT_TOKEN trong .env")
    if not ALLOWED_USER_ID:
        raise SystemExit(
            "Thiếu TELEGRAM_ALLOWED_USER_ID trong .env — bắt buộc phải set để tránh người lạ chat được với bot."
        )

    language = os.getenv("LANGUAGE", "vi")
    system_prompt = SYSTEM_PROMPTS.get(language, SYSTEM_PROMPTS["vi"])

    print(f"Đang tải model (ngôn ngữ: {language})...")
    tts = TTS(
        model_path=os.getenv("PIPER_MODEL_PATH", "models/vi_VN-vais1000-medium.onnx"),
        config_path=os.getenv("PIPER_CONFIG_PATH"),
    )
    llm = LLMClient(
        base_url=os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1"),
        api_key="lm-studio",
        model=os.getenv("LM_STUDIO_MODEL", "local-model"),
        system_prompt=system_prompt,
    )

    app = Application.builder().token(token).build()
    app.bot_data["tts"] = tts
    app.bot_data["llm"] = llm
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("Telegram bot sẵn sàng. Nhấn Ctrl+C để thoát.")
    app.run_polling()


if __name__ == "__main__":
    main()
