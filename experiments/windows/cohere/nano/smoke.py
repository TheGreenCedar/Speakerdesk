"""CPU smoke test for the pinned Nano export. Takes local files only."""

import argparse
import hashlib
import json
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def features(path):
    with wave.open(str(path)) as wav:
        if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (
            16000,
            2,
            1,
        ) or not 320 <= wav.getnframes() <= 560000:
            raise ValueError("Expected mono PCM16 WAV at 16 kHz between 20 ms and 35 s")
        x = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype("f") / 32768.0
    count = len(x) // 160
    x += np.random.default_rng(len(x)).standard_normal(len(x), dtype="f") * 1e-5
    x[1:] -= 0.97 * x[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 256), 512)[::160][
        :count
    ]
    power = np.abs(np.fft.rfft(frames * np.pad(np.hanning(400), 56))) ** 2
    step = np.log(6.4) / 27
    mel = np.linspace(0, 15 + np.log(8) / step, 130)
    edges = np.where(mel < 15, mel * 200 / 3, 1000 * np.exp((mel - 15) * step))
    slopes = (np.fft.rfftfreq(512, 1 / 16000)[:, None] - edges[:-1]) / np.diff(edges)
    bank = (
        np.minimum(slopes[:, :-1], 1 - slopes[:, 1:]).clip(min=0)
        * 2
        / (edges[2:] - edges[:-2])
    )
    energies = np.log(power @ bank + 2**-24)
    return ((energies - energies.mean(0)) / (energies.std(0, ddof=1) + 1e-5))[
        None
    ].astype("f")


def session(model, name):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(
        str(model / "onnx" / (name + "_q4.onnx")),
        opts,
        providers=["CPUExecutionProvider"],
    )


def decode(decoder, tok, hidden, lang):
    prompt = [
        "▁",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|verbatim|>",
        f"<|{lang}|>",
    ]
    ids = [tok.token_to_id(x) for x in prompt]
    args = {
        i.name: np.empty((1, i.shape[1], 0, 128), np.float32)
        for i in decoder.get_inputs()[2:]
    }
    args["encoder_hidden_states"] = hidden
    tokens = []
    for _ in range(256):
        args["input_ids"] = np.array([ids], dtype=np.int64)
        logits, *cache = decoder.run(None, args)
        best = int(logits[0, -1].argmax())
        if best == 3:
            return tok.decode(tokens).strip()
        tokens.append(best)
        ids = [best]
        for key, value in zip(decoder.get_inputs()[2:], cache, strict=True):
            args[key.name] = value
    raise ValueError("End token missing")


def trace(back, state):
    path = []
    for row in reversed(back):
        path.append(state)
        state = row[state]
    return path[::-1]


def timing(tokenizer, words, ctc, boundaries):
    # Same CTC transitions and boundary constraints as network/timing.rs.
    blank = 14964
    if not words:
        return []
    labels = [
        [i for i in tokenizer.encode(w, add_special_tokens=False).ids if i != blank]
        for w in words
    ]
    if any(not group for group in labels):
        return None
    sequence = [blank]
    for group in labels:
        for i in group:
            sequence.extend([i, blank])
    n = len(sequence)
    states = np.arange(n)
    skip = (states >= 2) & (states % 2 == 1) & (sequence != np.roll(sequence, 2))
    scores = np.full(n, -np.inf)
    scores[0] = 0
    back = []
    for frame in ctc:
        options = np.array(
            [
                scores,
                np.r_[-np.inf, scores[:-1]],
                np.where(skip, np.roll(scores, 2), -np.inf),
            ]
        )
        back.append(states - options.argmax(0))
        scores = options.max(0) + frame[sequence]
    final = n - 2 if scores[-2] > scores[-1] else n - 1
    if not np.isfinite(scores[final]):
        return None
    path = np.array(trace(back, final))
    anchors = []
    start = 1
    for group in labels:
        end = start + len(group) * 2
        ix = np.where((path >= start) & (path < end - 1))[0]
        anchors.extend([ix[0] * 8, (ix[-1] + 1) * 8])
        start = end
    positions = np.arange(len(boundaries) + 1)
    scores = np.zeros(len(positions))
    back = []
    for j, anchor in enumerate(anchors):
        gap = (j % 2) * 6
        best = np.maximum.accumulate(scores)
        from_at = np.maximum.accumulate(np.where(best == scores, positions, 0))
        back.append(np.roll(from_at, gap))
        distance = np.abs(positions - anchor)
        logits = np.r_[boundaries[:, j % 2], boundaries[-1, j % 2]]
        scores = np.roll(best, gap) - np.logaddexp(0, -logits) - 0.05 * distance
        scores[(positions < gap) | (distance > 48)] = -np.inf
    if not np.isfinite(scores.max()):
        return None
    edges = trace(back, len(scores) - 1 - scores[::-1].argmax())
    return (np.array(edges).reshape(-1, 2) * 160).tolist()


def run(model, wav, language):
    manifest = json.loads(Path(__file__).with_name("source.json").read_text())
    for name, pin in manifest["files"].items():
        path = model / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != pin["size"] or digest != pin["sha256"]:
            raise ValueError(f"Asset mismatch for {name}")

    enc = session(model, "encoder_model")
    dec = session(model, "decoder_model_merged")
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    align = Tokenizer.from_file(str(model / "alignment_tokenizer/tokenizer.json"))
    begin = time.perf_counter()
    f = features(wav)
    h, c, b = enc.run(None, {"input_features": f})
    frame_count = f.shape[1]
    encoded = (frame_count + 7) // 8
    if (h.shape, c.shape, b.shape) != (
        (1, encoded, 1024),
        (1, encoded, 14965),
        (1, frame_count, 2),
    ):
        raise ValueError("Unexpected encoder or timing dimensions")
    if not all(np.isfinite(a).all() for a in (h, c, b)):
        raise ValueError("Non-finite encoder output")
    text = decode(dec, tok, h, language)
    words = text.split()
    times = timing(align, words, c[0], b[0])
    if times is None or len(times) != len(words):
        raise ValueError("No complete timing path")
    previous = 0
    for start, end in times:
        if not previous <= start < end <= frame_count * 160:
            raise ValueError("Invalid time range")
        previous = end
    print(
        json.dumps(
            {
                "text": text,
                "word_samples": times,
                "ms": round((time.perf_counter() - begin) * 1000, 2),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("wav", type=Path)
    p.add_argument("--language", default="en")
    args = p.parse_args()
    run(args.model, args.wav, args.language)
