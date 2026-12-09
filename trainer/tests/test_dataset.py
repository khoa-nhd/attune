import json

import numpy as np
import pytest
import soundfile as sf

from attune_trainer.dataset import WhisperSpeechDataset, load_job


def _job(tmp_path, train, test):
    p = tmp_path / "job.json"
    p.write_text(json.dumps({
        "job_id": "j1", "base_model": "openai/whisper-base.en",
        "train": train, "test": test,
        "current_model_path": "m.gguf", "output_dir": str(tmp_path), "epochs": 5,
    }))
    return p


def test_load_job_rejects_empty_test(tmp_path):
    p = _job(tmp_path, [{"wav": "a.wav", "text": "hi"}], [])
    with pytest.raises(ValueError, match="no_test_data"):
        load_job(p)


def test_load_job_rejects_empty_train(tmp_path):
    p = _job(tmp_path, [], [{"wav": "a.wav", "text": "hi"}])
    with pytest.raises(ValueError, match="no_train_data"):
        load_job(p)


def test_load_job_ok(tmp_path):
    p = _job(tmp_path, [{"wav": "a.wav", "text": "hi"}], [{"wav": "b.wav", "text": "yo"}])
    job = load_job(p)
    assert job.job_id == "j1" and job.epochs == 5
    assert job.train[0].text == "hi" and job.test[0].wav == "b.wav"


def test_dataset_item_with_fake_processor(tmp_path):
    wav = tmp_path / "a.wav"
    sf.write(wav, np.zeros(16000, dtype="float32"), 16000)

    class FE:
        def __call__(self, audio, sampling_rate):
            assert sampling_rate == 16000 and audio.ndim == 1
            return type("O", (), {"input_features": [np.zeros((80, 3000))]})()

    class Tok:
        def __call__(self, text):
            return type("O", (), {"input_ids": [1, 2, 3]})()

    class Proc:
        feature_extractor = FE()
        tokenizer = Tok()

    ds = WhisperSpeechDataset([{"wav": str(wav), "text": "hi"}], Proc())
    assert len(ds) == 1
    item = ds[0]
    assert item["labels"] == [1, 2, 3]
    assert item["input_features"].shape == (80, 3000)
