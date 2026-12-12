"""Compare two Speakerdesk echo ABI 6 libraries on synthetic inputs. No devices."""
import argparse
import array
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import wave

MODEL = "localvqe-v1.2-1.3M-f32.gguf"
MODEL_SHA = "4856ecf5f522b23fb2bc5caeac81f323c0ef1c4c156a9c7d40a6adbe092ba9ce"
SPEECH_SHA = "71aa4a49976822d0b2d75cd2b7543d39f664eec97fcf6feeb0187466a7e6fd41"
RATE = 16000
SEED = 80317


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def speech(path):
    if not path:
        return [0.27 * math.sin(i * 2 * math.pi * 193 / RATE)
                + 0.13 * math.sin(i * 2 * math.pi * 337 / RATE) for i in range(RATE)]
    check(digest(path.read_bytes()) == SPEECH_SHA, "Expected the pinned synthetic two-voice.wav")
    with wave.open(str(path), "rb") as f:
        check((f.getframerate(), f.getnchannels(), f.getsampwidth()) == (RATE, 1, 2), "WAV format")
        return [x / 32768 for x in array.array("h", f.readframes(f.getnframes()))]


def frames(kind, n, source):
    rng = random.Random(SEED)
    if kind == "random":
        near, left, right = ([rng.uniform(-0.45, 0.45) for _ in range(n)] for _ in range(3))
    else:
        near, left, right = ([gain * source[(i + shift) % len(source)] for i in range(n)]
                             for gain, shift in [(0.70, 0), (0.80, 7361), (0.65, 7402)])
    mic = [x + (0.25 * left[i - 960] if i >= 960 else 0) for i, x in enumerate(near)]
    render = [sample for pair in zip(left, right) for sample in pair]
    mono = [(l + r) * 0.5 for l, r in zip(left, right)]
    # ABI 6 drain: 64 linear samples plus one 256-sample learned block.
    inputs = [((c.c_float * 320)(*render[2*i:2*i+320]), (c.c_float * 160)(*mic[i:i+160]))
              for i in range(0, n + 320, 160)]
    refs = [(c.c_float * 256)(*mono[i:i+256]) for i in range(0, n + 256, 256)]
    h = hashlib.sha256()
    for block in inputs:
        for item in block:
            h.update(item)
    for ref in refs:
        h.update(ref)
    return inputs, refs, h.hexdigest()


def worker(args):
    lib = args.baseline.resolve(strict=True)
    model = args.model.resolve(strict=True)
    check(digest(model.read_bytes()) == MODEL_SHA, "Wrong LocalVQE model")
    result = {"library_sha256": digest(lib.read_bytes()), "cases": {}}
    dsp = c.CDLL(str(lib))

    def bind(name, restype, *types):
        fn = getattr(dsp, "speakerdesk_echo_" + name)
        fn.argtypes, fn.restype = types, restype
        return fn

    check(bind("abi", c.c_int)() == 6, "Expected ABI 6")
    create = bind("create", c.c_void_p, c.c_char_p)
    destroy = bind("destroy", None, c.c_void_p)
    signature = [c.c_void_p] + [c.POINTER(c.c_float)] * 3 + [c.c_size_t]
    process = bind("process", c.c_int, *signature, c.c_int)
    enhance = bind("enhance", c.c_int, *signature)
    source = speech(args.speech)
    n = args.seconds * RATE
    for kind in ("speech" if args.speech else "tones", "random"):
        inputs, refs, input_sha = frames(kind, n, source)
        state = create(str(model).encode("utf-8"))
        check(state, "LocalVQE creation failed")
        linear, enhanced = (c.c_float * 160)(), (c.c_float * 256)()
        raw, clean = bytearray(), bytearray()
        residual = []
        block = 0
        try:
            cpu, start = time.process_time(), time.perf_counter()
            for j, (render, mic) in enumerate(inputs):
                if args.paced:
                    wait = start + j * 0.01 - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                check(process(state, render, mic, linear, 160, 60) == 0, "AEC failed")
                raw.extend(bytes(linear))
                residual.extend(max(-1., min(1., x)) for x in linear[0 if j else 64:])
                if len(residual) >= 256:
                    chunk = (c.c_float * 256)(*residual[:256])
                    del residual[:256]
                    check(enhance(state, refs[block], chunk, enhanced, 256) == 0, "Enhance failed")
                    clean.extend(bytes(enhanced))
                    block += 1
            wall = time.perf_counter() - start
            cpu = time.process_time() - cpu
        finally:
            destroy(state)
        check(not residual and block == len(refs), "Unbalanced drain")
        check(len(raw) == (n + 320) * 4 and len(clean) == (n + 256) * 4, "Frame count")
        for data in (raw, clean):
            energy = sum(x*x for x in memoryview(data).cast("f"))
            check(math.isfinite(energy) and energy > 0, "Non-finite or silent output")
        (args.worker / (kind + ".bin")).write_bytes(raw + clean)
        result["cases"][kind] = dict(input_sha256=input_sha, linear_sha256=digest(raw),
            enhanced_sha256=digest(clean), pcm_sha256=digest(clean[256*4:]),
            audio_s=args.seconds, wall_s=wall, cpu_s=cpu, cpu_pct_one_core=100*cpu/wall)
    (args.worker / "report.json").write_text(json.dumps(result), encoding="utf-8")


def compare(args):
    check(args.optimized, "Supply a release library and an optimized library")
    libs = {"release": args.baseline.resolve(strict=True), "optimized": args.optimized.resolve(strict=True)}
    if not args.model:
        args.model = next((d / MODEL for d in (libs["release"].parent, libs["optimized"].parent,
                          Path("desktop/capture/echo")) if (d / MODEL).is_file()), None)
    check(args.model and args.model.is_file(), "Supply --model PATH to the pinned GGUF")
    if not args.speech:
        path = Path("crates/models/tests/data/two-voice.wav")
        args.speech = path if path.is_file() else None
    results = {label: [] for label in libs}
    mismatches = []
    with tempfile.TemporaryDirectory(prefix="sd-echo-") as temp:
        reference = {}
        for r in range(args.rounds):
            for label in (list(libs) if r % 2 == 0 else list(reversed(libs))):
                folder = Path(temp) / f"{label}-{r}"
                folder.mkdir()
                cmd = [sys.executable, str(Path(__file__).resolve()), str(libs[label]),
                       "--model", str(args.model.resolve()), "--seconds", str(args.seconds), "--worker", str(folder)]
                if args.paced:
                    cmd.append("--paced")
                if args.speech:
                    cmd.extend(["--speech", str(args.speech.resolve())])
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, timeout=120 + args.seconds * 10)
                run = json.loads((folder / "report.json").read_text(encoding="utf-8"))
                check(run["library_sha256"] == digest(libs[label].read_bytes()), "Library changed")
                for kind, case in run["cases"].items():
                    data = (folder / (kind + ".bin")).read_bytes()
                    ref_sha, ref = reference.setdefault(kind, (case["input_sha256"], data))
                    check(case["input_sha256"] == ref_sha, "Input mismatch")
                    if data != ref:
                        mismatches.append(dict(round=r+1, library=label, case=kind,
                            first_byte=next(i for i, (a,b) in enumerate(zip(data, ref)) if a != b)))
                results[label].append(run)
    totals = {}
    for label, runs in results.items():
        cases = [case for run in runs for case in run["cases"].values()]
        wall, cpu, seconds = [sum(x[key] for x in cases) for key in ("wall_s", "cpu_s", "audio_s")]
        check(cpu > 0, "Insufficient CPU timing resolution")
        totals[label] = dict(audio_s=seconds, wall_s=wall, cpu_s=cpu, cpu_pct_one_core=100*cpu/wall,
                             cpu_ms_per_audio_second=1000*cpu/seconds)
    a, b = totals["release"], totals["optimized"]
    print(json.dumps(dict(byte_identical=not mismatches, mismatches=mismatches,
        cpu_reduction_pct=100*(1-b["cpu_s"]/a["cpu_s"]),
        wall_reduction_pct=100*(1-b["wall_s"]/a["wall_s"]),
        totals=totals, paced=args.paced, seed=SEED, model_sha256=MODEL_SHA,
        synthetic_wav_sha256=SPEECH_SHA if args.speech else None,
        logical_cpus=os.cpu_count(), rounds=results), indent=2))
    return 1 if mismatches else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("optimized", type=Path, nargs="?")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--speech", type=Path)
    parser.add_argument("--seconds", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--paced", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.seconds < 2 or args.seconds % 2 or args.rounds < 1:
        parser.error("Use positive rounds and a positive even number of seconds")
    if args.worker:
        worker(args)
    else:
        sys.exit(compare(args))
