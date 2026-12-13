"""Fixed E07 split and penalties. No search over settings."""
from dataclasses import replace
from e05.common import MODELS, dump
from e06.search import metrics
from e07.compare import sets
from ruasr.audio.io import load_audio
from ruasr.runtime.model import ASRModel, recognize_waveform


def run():
    data = sets()["mic"]
    results = {}
    for name, path in [("base", None), ("combined", "experiments/E07/combined.txt")]:
        model = ASRModel.load(MODELS["Golos100"], lexicon_path=path)
        for penalty in (0,-30):
            rec = model.recognizer(replace(model.decoder_cfg.preset("e06"),word_penalty=penalty))
            rows = []
            for u in data:
                h = recognize_waveform(rec,load_audio(u.wav))
                rows.append(dict(ref=u.text,hyp=h.text,seconds=h.proc_sec,audio=h.audio_sec,
                                 failed=int(not h.words),oov=sum(w not in model.lexicon for w in u.text.split())))
            results[f"{name}_{penalty}"] = dict(tune=metrics(rows[::2]),hold=metrics(rows[1::2]))
            dump(results,"experiments/E08/mic.json")


if __name__ == "__main__":
    run()
