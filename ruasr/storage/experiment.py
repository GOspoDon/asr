"""Optional experiment output, separate from the recognizer package."""
import json
from pathlib import Path

import numpy as np

from ruasr.config import save_json, to_dict
from .acoustic_io import save_acoustic
from .manifest import frontend


class Experiment:
    def __init__(self, path, train_cfg, cfg, prior, source):
        self.root = Path(path)
        self.root.mkdir(parents=True, exist_ok=True)
        if any(self.root.iterdir()):
            raise FileExistsError("choose a new experiment directory")
        self.cfg, self.prior, self.step = cfg, prior, 0
        save_json(self.root / "config.json", dict(version=1, training=to_dict(train_cfg),
                  frontend=frontend(cfg, prior), source=source))

    def checkpoint(self, model, iteration, stats):
        self.step += 1
        path = self.root / "checkpoints" / f"{self.step:05d}"
        save_acoustic(path, model, self.cfg, self.prior)
        record = dict(step=self.step, iteration=iteration, mixtures=model.n_mix,
                      frames=stats.frames, utterances=stats.utts, failed=stats.failed,
                      score_per_frame=stats.score / stats.frames)
        with (self.root / "training.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")

    def alignments(self, rows):
        path = self.root / "alignments"
        path.mkdir()
        with (path / "index.tsv").open("w", encoding="utf8", newline="") as f:
            f.write("utt_id\tfile\tnum_frames\n")
            for i, (uid, frames) in enumerate(rows):
                if frames is None:
                    f.write(f"{uid}\t-\t0\n")
                    continue
                name = f"{i:06d}.npy"
                np.save(path / name, frames.astype(np.int32), allow_pickle=False)
                f.write(f"{uid}\t{name}\t{len(frames)}\n")
