"""Try an E11 arm on local files without repacking the original model."""
import argparse
from pathlib import Path

from ruasr.audio.io import load_audio
from ruasr.runtime.model import recognize_waveform
from .run import recognizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("base","text","mix"))
    parser.add_argument("size", type=int, choices=(44537,50000,100000))
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    rec,_ = recognizer(args)
    for path in args.files:
        result = recognize_waveform(rec,load_audio(str(path),rec.sample_rate))
        print(f"{path}\t{result.text}\tRTF={result.rtf:.3f}")


if __name__ == "__main__":
    main()
