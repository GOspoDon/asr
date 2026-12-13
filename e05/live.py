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


def timed(source, sr, seconds, warm_ms, ready):
    """Keep the entire warm-up. Start the speech clock at a real block boundary."""
    count = 0
    deadline = None if ready else round(seconds*sr)
    stream = iter(source)
    try:
        for chunk in stream:
            if not len(chunk):
                continue
            x = chunk if deadline is None else chunk[:deadline-count]
            count += len(x)
            if deadline is None and count >= round(sr*warm_ms/1000):
                deadline = count + round(seconds*sr)
                ready(count)
            yield x
            if deadline is not None and count >= deadline:
                break
    finally:
        if hasattr(stream, "close"):
            stream.close()


class Endpoint:
    """Count pre-roll before, rather than including, the three trigger frames."""
    def __init__(self, sr, pre_ms, endpoint, max_utt):
        self.vad = Segmenter(sr, preroll_s=pre_ms/1000 + .060, start_frames=3,
                             end_silence_s=endpoint, max_utt_s=max_utt)
        self.tail = np.empty(0, dtype=np.float32)
        self.samples = 0
        self.starts = []

    def push(self, x):
        buf = np.concatenate((self.tail, x))
        end = len(buf)//self.vad.fl*self.vad.fl
        self.tail = buf[end:].copy()
        events = []
        for i in range(0, end, self.vad.fl):
            self.samples += self.vad.fl
            for kind, samples in self.vad.push(buf[i:i+self.vad.fl]):
                if kind == "start":
                    self.starts.append(self.samples-len(samples))
                events.append((kind, samples))
        return events

    def flush(self):
        events = []
        if self.vad.in_speech and len(self.tail):
            events.append(("audio", self.tail))
        self.tail = self.tail[:0]
        return events + self.vad.flush()


def capture(m, source, folder, seconds, endpoint=.8, max_utt=30, pre_ms=400):
    sr = m.feat_cfg.sample_rate
    seg = Endpoint(sr, pre_ms, endpoint, max_utt)
    rec = m.recognizer()
    raw, blocks, segments = [], [], []
    ready_at = None

    def ready(count):
        nonlocal ready_at
        ready_at = count
        print("READY — говорите", flush=True)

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
        for x in timed(source, sr, seconds, pre_ms, ready if hasattr(source, "capture_sr") else None):
            raw.append(x.copy())
            events(seg.push(x))
    except KeyboardInterrupt:
        pass
    events(seg.flush())
    if not raw:
        raise ValueError("no input")
    raw = np.concatenate(raw)
    sf.write(folder/"input.wav", raw, sr, subtype="FLOAT")
    report = dict(input=levels(raw, sr), device=getattr(source, "device_name", "file"),
                  capture_rate=getattr(source, "capture_sr", sr), overflows=getattr(source, "overflows", 0),
                  dropped_blocks=getattr(source, "dropped_blocks", 0), end_silence=endpoint,
                  max_utt=max_utt, pre_roll_ms=pre_ms, ready_sample=ready_at, segments=[])
    cursor = 0
    for i, (x, live) in enumerate(segments):
        start = seg.starts[i]
        if start < cursor or not np.array_equal(x, raw[start:start+len(x)]):
            raise ArithmeticError("non-contiguous or duplicated segment")
        cursor = start+len(x)
        path = folder/f"frontend_{i:03}.wav"
        sf.write(path, x, sr, subtype="FLOAT")
        pcm = load_audio(path, sr)
        if not np.array_equal(x, pcm):
            raise ArithmeticError("PCM changed on disk")
        replay = [result(recognize_waveform(rec, pcm, ms)) for ms in (17, 100, 311)]
        report["segments"].append(dict(wav=str(path), live=live, replay=replay,
                                       start_sample=start, end_sample=cursor,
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
    report = capture(m, source, folder, args.seconds, args.end_silence, pre_ms=args.pre_roll_ms)
    report.update(model=args.model, block_ms=args.block_ms)
    if args.wav:
        raw = load_audio(folder/"input.wav", sr)
        report["without_endpoint"] = result(recognize_waveform(m.recognizer(), raw))
    dump(report, folder/"report.json")
    dump(report)
