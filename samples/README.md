# Sample audio

We don't ship audio in the repo. Grab a short clip to test against:

- **Mozilla Common Voice** — https://commonvoice.mozilla.org/en/datasets (has speaker
  age/gender labels, useful for sanity-checking and the bonus eval harness).
- Or record yourself: a few seconds of speech, saved as `samples/sample.wav`.

Quick ways to get a `sample.wav`:

```bash
# from any audio/video file you have (needs ffmpeg):
ffmpeg -i input.mp3 -ac 1 -ar 16000 samples/sample.wav

# or record 5 seconds from your mic (macOS, needs ffmpeg + avfoundation):
ffmpeg -f avfoundation -i ":0" -t 5 -ac 1 -ar 16000 samples/sample.wav
```

The test in `tests/test_analyze.py` expects `samples/sample.wav`.

## Clips used by this repo's tests

`scripts/make_samples.sh` (macOS: `say` + ffmpeg) regenerates the speech clips the `models`-marked tests use:
`sample.wav` / `en_us_female.wav` (en-US female), `en_gb_male.wav`, `en_in_male.wav`, `hi_in_female.wav`,
`fr_fr_male.wav`, plus `sample.webm` (Opus) and `sample_8k_mulaw.wav` (8 kHz telephony). They are synthetic
text-to-speech voices: good for exercising the pipeline and sanity-checking gender/language, not for accuracy
claims; accuracy comes from the Common Voice eval (`docs/EVALUATION.md`). They are git-ignored.
