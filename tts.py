import numpy as np
from piper import PiperVoice


class TTS:
    def __init__(self, model_path: str, config_path: str | None = None):
        self.voice = PiperVoice.load(model_path, config_path=config_path)
        self.sample_rate = self.voice.config.sample_rate

    def synthesize(self, text: str) -> np.ndarray:
        if not text.strip():
            return np.array([], dtype=np.int16)
        # API của piper-tts đổi tên hàm giữa vài phiên bản, thử cả 2 kiểu cho chắc.
        try:
            chunks = [
                np.frombuffer(audio_bytes, dtype=np.int16)
                for audio_bytes in self.voice.synthesize_stream_raw(text)
            ]
        except AttributeError:
            chunks = [
                np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16)
                for chunk in self.voice.synthesize(text)
            ]
        if not chunks:
            return np.array([], dtype=np.int16)
        return np.concatenate(chunks)
