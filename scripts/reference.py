"""The transformers implementation, as the baseline the benchmarks compare against: its documented API
(processor.apply_transcription_request + generate), greedy, on the same device and dtype as ctstream."""
import torch
from transformers import CohereAsrV2ForConditionalGeneration

from ctstream.model import MODEL_ID


class Reference:
    def __init__(self, model):
        """model: a loaded ctstream.Model; the reference runs on its device (MLX models: CPU)."""
        self.processor = model._processor
        self.device = "cuda" if model.device == "cuda" else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.net = CohereAsrV2ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=self.dtype).to(self.device)
        self.net.eval()

    def generate(self, audio, language):
        """Token ids for one recording (16 kHz mono float32 samples), with the model's generation defaults."""
        inp = self.processor.apply_transcription_request(audio=audio, language=language, return_tensors="pt")
        inp = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inp.items() if k != "audio_chunk_index"}
        inp["input_features"] = inp["input_features"].to(self.dtype)
        with torch.no_grad():
            return self.net.generate(**inp)

    def transcribe(self, audio, language) -> str:
        ids = self.generate(audio, language)
        return self.processor.decode(ids[0], skip_special_tokens=True).strip()
