#!/usr/bin/env bash
# Regenerate the test speech clips in samples/ (macOS only: uses `say` + ffmpeg).
# They are synthetic text-to-speech voices, used for pipeline and sanity checks, never for accuracy
# claims (the eval harness uses Mozilla Common Voice). Not committed: the brief says "we don't ship audio".
set -euo pipefail
cd "$(dirname "$0")/../samples"
command -v say >/dev/null || { echo "needs macOS 'say'" >&2; exit 1; }
command -v ffmpeg >/dev/null || { echo "needs ffmpeg" >&2; exit 1; }
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
EN="Hello, I am calling about my recent order. It has not arrived yet and I would like to know when it will be delivered to my address."
HI="नमस्ते, मैं अपने हाल के ऑर्डर के बारे में कॉल कर रहा हूँ। यह अभी तक नहीं आया है और मैं जानना चाहता हूँ कि यह कब पहुँचेगा।"
FR="Bonjour, j'appelle au sujet de ma commande récente. Elle n'est pas encore arrivée et je voudrais savoir quand elle sera livrée."
gen() { say -v "$1" -o "$tmp/$2.aiff" "$3" && ffmpeg -loglevel error -y -i "$tmp/$2.aiff" -ac 1 -ar 16000 "$2.wav"; }
gen Samantha sample "$EN"          # en-US female (the starter test's sample.wav)
gen Samantha en_us_female "$EN"
gen Daniel en_gb_male "$EN"
gen Rishi en_in_male "$EN"
gen Lekha hi_in_female "$HI"
gen Thomas fr_fr_male "$FR"
ffmpeg -loglevel error -y -i sample.wav -c:a libopus -b:a 24k sample.webm                 # browser-style Opus
ffmpeg -loglevel error -y -i sample.wav -ar 8000 -c:a pcm_mulaw sample_8k_mulaw.wav        # telephony
ls -1 *.wav *.webm
