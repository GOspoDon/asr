"""Tap the exact post-endpoint, resampled float32 stream. Replay after capture."""
from pathlib import Path
import math
import numpy as np
import soundfile as sf
from ruasr.audio.endpoint import Segmenter
from ruasr.audio.io import load_audio
from ruasr.audio.sources import MicrophoneSource
from ruasr.runtime.model import recognize_waveform
from .common import dump, model


def levels(x, sr):
    return dict(sample_rate=sr, samples=len(x), seconds=len(x)/sr,
                rms=float(np.sqrt(np.mean(x.astype(float)**2))), peak=float(np.max(np.abs(x))),
                clipped=int(np.sum(np.abs(x) >= 1)), clipping_rate=float(np.mean(np.abs(x) >= 1)))


def result(r):
    return dict(text=r.text, score=r.score if math.isfinite(r.score) else None, words=r.words)


def capture(m, source, folder, seconds, endpoint=.8, max_utt=30):
    sr = m.feat_cfg.sample_rate
    seg = Segmenter(sr, end_silence_s=endpoint, max_utt_s=max_utt)
    rec = m.recognizer()
    raw, blocks, segments = [], [], []
    count = 0

    def events(items):
        for kind, samples in items:
            if kind in ("start", "audio"):
                if kind == "start":
                    rec.reset()
                blocks.append(samples.copy())
                rec.accept_waveform(samples)
            elif kind == "end" and blocks:
                segments.append((np.concatenate(blocks), result(rec.finalize())))
                blocks.clear()

    try:
        for chunk in source:
            x = chunk[:round(seconds*sr)-count]
            raw.append(x.copy())
            count += len(x)
            events(seg.push(x))
            if count >= round(sr*seconds):
                break
    except KeyboardInterrupt:
        pass
    finally:
        if hasattr(source, "close"):
            source.close()
    events(seg.flush())
    if not raw:
        raise ValueError("no input")
    raw = np.concatenate(raw)
    sf.write(folder/"input.wav", raw, sr, subtype="FLOAT")
    report = dict(input=levels(raw, sr), device=getattr(source, "device_name", "file"),
                  capture_rate=getattr(source, "capture_sr", sr), overflows=getattr(source, "overflows", 0),
                  dropped_blocks=getattr(source, "dropped_blocks", 0), end_silence=endpoint,
                  max_utt=max_utt, segments=[])
    for i, (x, live) in enumerate(segments):
        path = folder/f"frontend_{i:03}.wav"
        sf.write(path, x, sr, subtype="FLOAT")
        pcm = load_audio(path, sr)
        if not np.array_equal(x, pcm):
            raise ArithmeticError("PCM changed on disk")
        replay = [result(recognize_waveform(rec, pcm, ms)) for ms in (17, 100, 311)]
        report["segments"].append(dict(wav=str(path), live=live, replay=replay,
                                       identical=all(r == live for r in replay), **levels(x, sr)))
    return report


def run(args):
    m = model(args.model)
    sr = m.feat_cfg.sample_rate
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=False)
    if args.wav:
        x = load_audio(args.wav, sr)
        block = max(1, round(sr*args.block_ms/1000))
        source = (x[i:i+block] for i in range(0, len(x), block))
    else:
        source = MicrophoneSource(args.device, sr, args.block_ms)
    report = capture(m, source, folder, args.seconds, args.end_silence)
    report.update(model=args.model, block_ms=args.block_ms)
    if args.wav:
        raw = load_audio(folder/"input.wav", sr)
        report["without_endpoint"] = result(recognize_waveform(m.recognizer(), raw))
    dump(report, folder/"report.json")
    dump(report)
