"""Конфигурация: dataclass'ы, сохраняются в model/config.json."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from typing import List, Optional


@dataclass
class FeatureConfig:
    """Признаки: 13 MFCC (c1..c12,c0) + Δ + ΔΔ = 39 измерений на кадр."""
    sample_rate: int = 16000
    frame_length_ms: float = 25.0
    frame_shift_ms: float = 10.0
    preemphasis: float = 0.97
    n_fft: int = 512
    n_mels: int = 26
    n_ceps: int = 13                 # c0..c12
    low_freq: float = 20.0
    high_freq: float = 7600.0
    lifter: float = 22.0
    cmn_window: int = 300            # окно скользящей (каузальной) CMN, кадров; 0 = выключить
    cmn_prior_weight: float = 100.0  # вес начального среднего (cmn_prior), в кадрах

    @property
    def feat_dim(self) -> int:
        return self.n_ceps * 3


@dataclass
class TrainConfig:
    """Обучение монофонной GMM-HMM (Viterbi или Baum–Welch)."""
    mixtures: Optional[List[int]] = None   # расписание числа гауссиан на состояние
    iters: Optional[List[int]] = None      # итераций на каждом этапе
    var_floor_ratio: float = 0.02          # нижняя граница дисперсии = ratio * глобальная дисперсия
    min_comp_occ: float = 5.0              # мин. число кадров на гауссиану для обновления
    sil_prob: float = 0.3                  # вероятность паузы между словами при выравнивании
    min_utt_sec: float = 0.3
    max_utt_sec: float = 30.0
    n_jobs: int = 1
    algorithm: str = "viterbi"
    seed: int = 42

    def __post_init__(self):
        if self.mixtures is None:
            self.mixtures = [1, 2, 4, 8, 16]
        if self.iters is None:
            self.iters = [6, 4, 4, 4, 6]
        if len(self.iters) != len(self.mixtures):
            raise ValueError("iters и mixtures должны быть одной длины")


@dataclass
class DecoderConfig:
    """Параметры потокового декодера (подбираются командой `tune`)."""
    beam: float = 250.0           # ширина луча (лог-правдоподобие)
    lm_scale: float = 10.0        # вес языковой модели
    word_penalty: float = 0.0     # штраф (<0) / бонус (>0) за каждое слово
    sil_prob: float = 0.3         # вероятность паузы после слова
    max_active: int = 768
    max_histories: int = 4
    max_word_ends: int = 40       # сколько гипотез конца слова рассматривать за кадр
    lookahead: bool = False
    recombine_first: bool = False

    def preset(self, mode):
        from dataclasses import replace
        if mode == "legacy":
            return replace(self, lookahead=False, recombine_first=False)
        if mode == "e06":
            return replace(self, lookahead=True, recombine_first=True,
                           max_active=192, lm_scale=10., word_penalty=0.)
        raise ValueError(mode)


def to_dict(cfg) -> dict:
    data = asdict(cfg)
    # Keep historical model and experiment fingerprints stable.
    if isinstance(cfg, DecoderConfig) and not (cfg.lookahead or cfg.recombine_first):
        del data["lookahead"], data["recombine_first"]
    return data


def from_dict(cls, d: dict):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in (d or {}).items() if k in names})


def save_json(path, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()
