import whisperx
import os
import torch
import warnings
import gc
import difflib
import numpy as np

# --- SYSTEM FIXES ---
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
warnings.filterwarnings("ignore")

try:
    from omegaconf.listconfig import ListConfig
    from omegaconf.dictconfig import DictConfig

    torch.serialization.add_safe_globals([ListConfig, DictConfig])
except:
    pass

original_load = torch.load


def patched_load(*args, **kwargs):
    if 'weights_only' in kwargs: kwargs['weights_only'] = False
    return original_load(*args, **kwargs)


torch.load = patched_load

# --- KONFIGURACJA ---
AUDIO_FILE = "song.mp3"
TEXT_FILE = "lyric.txt"
OUTPUT_FILE = "napisy_word_by_word.lrc"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WHISPER_MODEL = "large-v3"
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"


def format_lrc(sec, max_dur):
    sec = max(0, min(sec, max_dur - 0.001))
    m, s = divmod(sec, 60)
    ms = int((s - int(s)) * 100)
    return f"{int(m):02d}:{int(s):02d}.{ms:02d}"


def clean_str(s):
    # Usunięcie interpunkcji i normalizacja do małych liter
    return "".join(filter(str.isalnum, s.lower()))


def find_anchor_phrase(user_words, start_idx, ai_words, ai_search_start):
    if start_idx + 2 >= len(user_words): return None

    # Tworzymy kotwicę z 3 słów dla większej pewności
    phrase_u = "".join([clean_str(w) for w in user_words[start_idx:start_idx + 3]])

    # Szukamy w szerokim oknie AI
    for i in range(ai_search_start, len(ai_words) - 2):
        phrase_ai = "".join([clean_str(ai_words[j]['word']) for j in range(i, i + 3)])
        if difflib.SequenceMatcher(None, phrase_u, phrase_ai).ratio() > 0.85:
            return i
    return None


def generate_self_healing():
    print(f"🚀 SILNIK PRO-SYNC: Start. Model {WHISPER_MODEL} na {DEVICE}")

    audio = whisperx.load_audio(AUDIO_FILE)
    exact_duration = len(audio) / 16000

    # 1. Transkrypcja i Alignment
    model = whisperx.load_model(WHISPER_MODEL, DEVICE, compute_type=COMPUTE_TYPE,
                                asr_options={"beam_size": 10, "patience": 2.0})
    result = model.transcribe(audio, batch_size=8)

    print("🎯 Precyzyjne wyrównywanie czasu (Alignment)...")
    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=DEVICE)
    result = whisperx.align(result["segments"], model_a, metadata, audio, DEVICE, return_char_alignments=False)

    ai_words = []
    for seg in result["segments"]:
        for w in seg.get("words", []):
            if "start" in w: ai_words.append(w)

    del model, model_a
    gc.collect()
    torch.cuda.empty_cache()

    with open(TEXT_FILE, 'r', encoding='utf-8') as f:
        words_map = [line.split() for line in f.readlines() if line.strip()]

    final_output = []
    ai_ptr = 0
    last_confirmed_ts = 0.0

    # --- DYNAMICZNE TEMPO ---
    recent_intervals = [0.3]  # Domyślny start (300ms na słowo)

    print("🔗 Zszywanie z dynamiczną interpolacją...")

    for line_words in words_map:
        line_parts = []
        line_start_ts = None

        word_idx_in_line = 0
        while word_idx_in_line < len(line_words):
            u_w = line_words[word_idx_in_line]
            clean_u = clean_str(u_w)
            match_found = False

            # A. Lokalne szukanie (okno 12 słów)
            for k in range(ai_ptr, min(ai_ptr + 12, len(ai_words))):
                if clean_u == clean_str(ai_words[k]['word']):
                    curr_ts = ai_words[k]['start']
                    # Obliczamy tempo jeśli to nie jest teleportacja
                    if curr_ts > last_confirmed_ts:
                        recent_intervals.append(curr_ts - last_confirmed_ts)
                        if len(recent_intervals) > 10: recent_intervals.pop(0)

                    ai_ptr = k + 1
                    match_found = True
                    break

            # B. Ratunek (Kotwica)
            if not match_found:
                anchor_idx = find_anchor_phrase(line_words, word_idx_in_line, ai_words, ai_ptr)
                if anchor_idx is not None:
                    curr_ts = ai_words[anchor_idx]['start']
                    # Sprawdzenie długiej przerwy (np. solo instrumentalne)
                    if curr_ts - last_confirmed_ts > 10.0:
                        print(f"🎸 Wykryto długą przerwę/solo: {curr_ts - last_confirmed_ts:.1f}s")

                    ai_ptr = anchor_idx + 1
                    match_found = True
                    print(f"⚓ Kotwica: '{u_w}' na {curr_ts:.2f}s")

            # C. Dynamiczna Interpolacja (jeśli nie znaleziono dopasowania)
            if not match_found:
                avg_speed = sum(recent_intervals) / len(recent_intervals)
                curr_ts = last_confirmed_ts + avg_speed

            # D. Korekty techniczne
            curr_ts = max(last_confirmed_ts + 0.01, curr_ts - 0.03)  # Lekki offset dla ucha
            if curr_ts >= exact_duration: curr_ts = exact_duration - 0.01

            last_confirmed_ts = curr_ts
            if line_start_ts is None: line_start_ts = curr_ts

            line_parts.append(f"<{format_lrc(curr_ts, exact_duration)}>{u_w}")
            word_idx_in_line += 1

        # Finalizacja linii
        lrc_line = f"[{format_lrc(line_start_ts, exact_duration)}] " + " ".join(line_parts)
        final_output.append(lrc_line)

    with open(OUTPUT_FILE, "w", encoding='utf-8') as f:
        f.write("\n".join(final_output))

    print(f"✅ GOTOWE! Plik: {OUTPUT_FILE}")


if __name__ == "__main__":
    generate_self_healing()