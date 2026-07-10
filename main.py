import os

from dotenv import load_dotenv

from audio_io import play_audio, record_utterance
from llm_client import LLMClient
from prompts import SYSTEM_PROMPTS
from stt import STT
from tts import TTS

load_dotenv()


def main() -> None:
    language = os.getenv("LANGUAGE", "vi")
    system_prompt = SYSTEM_PROMPTS.get(language, SYSTEM_PROMPTS["vi"])

    print(f"Đang tải model (ngôn ngữ: {language})...")
    stt = STT(
        model_size=os.getenv("WHISPER_MODEL_SIZE", "small"),
        device=os.getenv("WHISPER_DEVICE", "cpu"),
        compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
    )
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

    print("Bot sẵn sàng. Nhấn Ctrl+C để thoát.\n")
    while True:
        try:
            audio = record_utterance()
            if audio.size == 0:
                continue

            user_text = stt.transcribe(audio, language=language)
            if not user_text.strip():
                continue
            print(f"Bạn: {user_text}")

            reply = llm.ask(user_text)
            print(f"Bot: {reply}\n")

            audio_out = tts.synthesize(reply)
            play_audio(audio_out, tts.sample_rate)
        except KeyboardInterrupt:
            print("\nTạm biệt!")
            break


if __name__ == "__main__":
    main()
