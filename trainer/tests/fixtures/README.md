# Test fixtures

## fleurs-en.wav

Copied byte-for-byte from transcribe.cpp
(https://github.com/handy-computer/transcribe.cpp, commit
`fcdf11ce393741db1bf7a84c9d3b6d74c6684866`, `samples/fleurs-en.wav`).

Source: [google/fleurs](https://huggingface.co/datasets/google/fleurs), test
split, config `en_us`, FLEURS id 1904. 10.56 s, 16 kHz mono 16-bit PCM.
Licensed **CC-BY-4.0** (attribution: Google, FLEURS dataset, Conneau et al.
2022).

Transcript (from transcribe.cpp `tests/golden/batch/*.json`): "However, due to
the slow communication channels, styles in the West could lag behind by 25 to
30 years."

`tests/test_pipeline.py` slices it at run time into 8 short clips. The cut
points come from whisper-tiny.en word timestamps and are approximate; the
tests check that the pipeline runs, not transcription quality.
