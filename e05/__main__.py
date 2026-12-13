"""Run from the repository root with python -m e05."""
import argparse
from dataclasses import replace
from .common import MODELS, OUT, dump, emissions, model


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("phones", "per", "wav", "compare", "control", "live", "g2p", "audit", "pruning"):
        p = sub.add_parser(name)
        if name == "g2p":
            p.add_argument("text")
        if name in ("audit", "g2p"):
            continue
        p.add_argument("--model", choices=MODELS, default="E01" if name in ("phones", "per") else "E02")
        if name in ("phones", "per"):
            p.add_argument("--penalty", type=float, default=0.)
            p.add_argument("--bigram", metavar="TRAIN_TEXT")
            if name == "per":
                p.add_argument("--manual", metavar="REFERENCE_SCP")
            p.add_argument("--out")
            p.set_defaults(wav=None)
        if name in ("phones", "wav"):
            p.add_argument("wav")
        if name in ("per", "compare", "pruning"):
            p.add_argument("--data", default="data/dev_small")
            p.add_argument("--limit", type=int, default=2 if name == "compare" else 32)
        if name == "compare":
            p.add_argument("--baseline", action="store_true")
        if name == "wav":
            p.add_argument("--ref", default="")
            p.add_argument("--out")
            for key in ("beam", "lm_scale", "word_penalty", "max_active", "max_histories", "max_word_ends"):
                p.add_argument("--"+key.replace("_", "-"), type=int if key.startswith("max") else float)
        if name == "live":
            p.add_argument("--device")
            p.add_argument("--wav", help="replay file instead of opening input device")
            p.add_argument("--seconds", type=float, default=20)
            p.add_argument("--block-ms", type=float, default=100)
            p.add_argument("--end-silence", type=float, default=.8)
            p.add_argument("--pre-roll-ms", type=int, default=400, choices=range(300, 501, 20))
            p.add_argument("--out", required=True, help="new directory")
    args = parser.parse_args()
    action = args.action
    if action in ("phones", "per"):
        from .loop import run
        run(args)
    elif action in ("g2p", "audit"):
        from .audit import audit, probe
        if action == "audit":
            audit()
        else:
            dump(probe(args.text))
    elif action == "wav":
        from .lexical import analyze
        from ruasr.audio.io import load_audio
        m = model(args.model)
        changes = {k: v for k, v in vars(args).items() if v is not None and hasattr(m.decoder_cfg, k)}
        cfg = replace(m.decoder_cfg, **changes)
        r = analyze(m, cfg, emissions(m, load_audio(args.wav)), args.ref, True)
        if not args.ref:
            for k in ("PER", "S", "I", "D", "N", "CER", "WER", "confusion", "reference_source"):
                r.pop(k, None)
        dump(dict(model=args.model, config=vars(cfg), **r), args.out)
    elif action == "live":
        from .live import run
        if min(args.seconds, args.block_ms, args.end_silence) <= 0:
            parser.error("positive durations required")
        run(args)
    else:
        from .bench import compare, controls, pruning, SEARCH
        if action == "pruning":
            pruning(args.model, args.data, args.limit)
        elif action == "control":
            OUT.mkdir(parents=True, exist_ok=True)
            controls(args.model)
        else:
            compare(args.model, args.data, args.limit, {"default": {}} if args.baseline else SEARCH,
                    "base" if args.baseline else "search")


if __name__ == "__main__":
    main()
