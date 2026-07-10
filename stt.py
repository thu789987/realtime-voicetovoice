import numpy as np
from faster_whisper import WhisperModel


class STT:
    def __init__(self, model_size: str = "small", device: str = "cpu", compute_type: str = "int8"):
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, audio_float32: np.ndarray, language: str = "vi") -> str:
        if audio_float32.size == 0:
            return ""
        segments, _ = self.model.transcribe(
            audio_float32,
            language=language,
            beam_size=5,
            vad_filter=False,
        )
        return "".join(segment.text for segment in segments).strip()
