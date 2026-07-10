import queue

import numpy as np
import sounddevice as sd
from silero_vad import VADIterator, load_silero_vad

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 512  # 32ms ở 16kHz - kích thước chunk Silero VAD yêu cầu

_model = load_silero_vad(onnx=True)


def play_audio(audio_int16: np.ndarray, sample_rate: int) -> None:
    if audio_int16.size == 0:
        return
    sd.play(audio_int16, samplerate=sample_rate)
    sd.wait()


def record_utterance(threshold: float = 0.5, silence_ms: int = 800, max_seconds: int = 15) -> np.ndarray:
    """Ghi âm cho tới khi Silero VAD phát hiện người dùng ngừng nói, trả về audio float32 mono 16kHz."""
    vad_iterator = VADIterator(
        _model,
        sampling_rate=SAMPLE_RATE,
        threshold=threshold,
        min_silence_duration_ms=silence_ms,
    )
    frame_queue: "queue.Queue[bytes]" = queue.Queue()

    def callback(indata, frames, time_info, status):
        frame_queue.put(bytes(indata))

    frames_buffer = []
    triggered = False
    total_chunks = 0
    max_chunks = int(max_seconds * 1000 / 32)

    print("... đang nghe, mời bạn nói ...")
    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=CHUNK_SAMPLES,
        dtype="int16",
        channels=1,
        callback=callback,
    ):
        while True:
            frame_bytes = frame_queue.get()
            audio_int16 = np.frombuffer(frame_bytes, dtype=np.int16)
            audio_float32 = audio_int16.astype(np.float32) / 32768.0
            total_chunks += 1

            event = vad_iterator(audio_float32, return_seconds=False)

            if event and "start" in event:
                triggered = True
            if triggered:
                frames_buffer.append(audio_int16)
            if event and "end" in event:
                break
            if total_chunks > max_chunks:
                break

    vad_iterator.reset_states()

    if not frames_buffer:
        return np.array([], dtype=np.float32)

    audio_int16 = np.concatenate(frames_buffer)
    return audio_int16.astype(np.float32) / 32768.0
