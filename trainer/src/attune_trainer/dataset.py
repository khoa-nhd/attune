import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Sample:
    wav: str
    text: str


@dataclass
class Job:
    job_id: str
    base_model: str
    train: list[Sample]
    test: list[Sample]
    current_model_path: str
    output_dir: str
    epochs: int


def load_job(path: Path) -> Job:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    train = [Sample(s["wav"], s["text"]) for s in d.get("train", [])]
    test = [Sample(s["wav"], s["text"]) for s in d.get("test", [])]
    if not test:
        raise ValueError("no_test_data")
    if not train:
        raise ValueError("no_train_data")
    return Job(
        job_id=d["job_id"],
        base_model=d["base_model"],
        train=train,
        test=test,
        current_model_path=d["current_model_path"],
        output_dir=d["output_dir"],
        epochs=int(d.get("epochs", 5)),
    )


class WhisperSpeechDataset:
    """Items: {"input_features": array, "labels": list[int]} from 16 kHz mono wav."""

    def __init__(self, samples, processor):
        self.samples = [
            s if isinstance(s, dict) else {"wav": s.wav, "text": s.text} for s in samples
        ]
        self.processor = processor

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        import soundfile as sf

        s = self.samples[i]
        audio, sr = sf.read(s["wav"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        feats = self.processor.feature_extractor(audio, sampling_rate=sr).input_features[0]
        labels = self.processor.tokenizer(s["text"]).input_ids
        return {"input_features": feats, "labels": labels}
