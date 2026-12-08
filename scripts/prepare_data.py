"""Download the evaluation sets from the Hugging Face Hub and write 16 kHz mono WAV files plus a manifest per set.

python scripts/prepare_data.py [set ...]        # default: all sets below

Sources (the Hub's Parquet conversions): FLEURS (google/fleurs, CC BY 4.0) Polish and English, and LibriSpeech
(openslr/librispeech_asr, CC BY 4.0) clean and other. The *_dev sets are the validation splits, used for tuning;
the others are the test splits, used once for the final numbers. Writes data/<set>/*.wav and data/<set>.jsonl with
one {id, path, ref, lang, dur, group} per utterance (group: FLEURS sentence id, LibriSpeech speaker-chapter).
"""
import io
import json
import os
import sys

import librosa
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
PARQUET = "refs/convert/parquet"
SETS = {  # name: (repo, config, split, language, transcript column)
    "fleurs_pl": ("google/fleurs", "pl_pl", "test", "pl", "raw_transcription"),
    "fleurs_en": ("google/fleurs", "en_us", "test", "en", "raw_transcription"),
    "ls_clean": ("openslr/librispeech_asr", "clean", "test", "en", "text"),
    "ls_other": ("openslr/librispeech_asr", "other", "test", "en", "text"),
    "fleurs_pl_dev": ("google/fleurs", "pl_pl", "validation", "pl", "raw_transcription"),
    "fleurs_en_dev": ("google/fleurs", "en_us", "validation", "en", "raw_transcription"),
    "ls_dev_clean": ("openslr/librispeech_asr", "clean", "validation", "en", "text"),
    "ls_dev_other": ("openslr/librispeech_asr", "other", "validation", "en", "text"),
}


def decode(audio_bytes):
    x, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x


def shards(repo, config, split):
    files = HfApi().list_repo_files(repo, repo_type="dataset", revision=PARQUET)
    return sorted((f for f in files if f.startswith(f"{config}/{split}/") and f.endswith(".parquet")),
                  key=lambda f: int(os.path.basename(f).split(".")[0]))


def prepare(name, repo, config, split, lang, column):
    out = os.path.join(DATA, name)
    os.makedirs(out, exist_ok=True)
    rows, i = [], 0
    for shard in shards(repo, config, split):
        path = hf_hub_download(repo, shard, repo_type="dataset", revision=PARQUET)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for r in batch.to_pylist():
                if repo == "google/fleurs":  # a FLEURS sentence id repeats across speakers: key by row
                    uid, group = f"{r['id']}_{i}", str(r["id"])
                else:
                    uid, group = r["id"], f"{r['speaker_id']}-{r['chapter_id']}"
                x = decode(r["audio"]["bytes"])
                wav = os.path.join(out, uid + ".wav")
                sf.write(wav, x, 16000, subtype="FLOAT")
                rows.append(dict(id=uid, path=os.path.relpath(wav, DATA), ref=r[column], lang=lang,
                                 dur=round(len(x) / 16000, 3), group=group))
                i += 1
    with open(os.path.join(DATA, name + ".jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} utterances, {sum(r['dur'] for r in rows) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or SETS:
        if name not in SETS:
            raise SystemExit(f"unknown set {name!r}; choose from {', '.join(SETS)}")
        prepare(name, *SETS[name])
