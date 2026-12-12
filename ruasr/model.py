"""Папка модели и потоковый распознаватель.

Папка модели (все файлы — стандартные текстовые форматы):
    hmmdefs       акустическая модель, HTK ASCII (ruasr/htk_hmm.py)
    lexicon.txt   словарь произношений «слово ф1 ф2 ...»
    lm.arpa.gz    языковая модель, ARPA (lm.arpa тоже подходит)
    config.json   параметры признаков (FeatureConfig), начальное среднее CMN `cmn_prior` (c0..c12), параметры декодера
"""
from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .acoustic import AcousticModel, AcousticScorer
from .arpa import ArpaLM
from .audio import to_float32
from .config import DecoderConfig, FeatureConfig, from_dict, load_json, save_json, to_dict
from .decoder import Hypothesis, LexiconTree, StreamingDecoder
from .features import FeatureExtractor
from .g2p import Lexicon

FORMAT = "ruasr-model-1"


def write_model_config(model_dir: str, feat_cfg: FeatureConfig, cmn_prior, decoder_cfg: Optional[DecoderConfig] = None) -> None:
    save_json(os.path.join(model_dir, "config.json"),
              {"format": FORMAT, "features": to_dict(feat_cfg), "cmn_prior": [float(x) for x in cmn_prior],
               "decoder": to_dict(decoder_cfg or DecoderConfig())})


def attach(model_dir: str, lm_path: Optional[str] = None, lexicon_path: Optional[str] = None) -> None:
    """Положить в папку модели языковую модель и/или словарь (копирование файлов)."""
    if lm_path:
        for old in ("lm.arpa", "lm.arpa.gz"):
            if os.path.exists(os.path.join(model_dir, old)):
                os.remove(os.path.join(model_dir, old))
        shutil.copyfile(lm_path, os.path.join(model_dir, "lm.arpa.gz" if lm_path.endswith(".gz") else "lm.arpa"))
    if lexicon_path:
        shutil.copyfile(lexicon_path, os.path.join(model_dir, "lexicon.txt"))


@dataclass
class RecognitionResult:
    text: str
    words: List[Tuple[str, float]] = field(default_factory=list)   # (слово, время конца, с)
    audio_sec: float = 0.0
    proc_sec: float = 0.0

    @property
    def rtf(self) -> float:
        """Real-Time Factor = время обработки / длительность аудио."""
        return self.proc_sec / self.audio_sec if self.audio_sec > 0 else float("nan")


class ASRModel:
    def __init__(self, acoustic: AcousticModel, lexicon: Lexicon, lm: ArpaLM, feat_cfg: FeatureConfig,
                 cmn_prior, decoder_cfg: Optional[DecoderConfig] = None):
        self.acoustic, self.lexicon, self.lm = acoustic, lexicon, lm
        self.feat_cfg = feat_cfg
        self.cmn_prior = np.asarray(cmn_prior, dtype=float)
        self.decoder_cfg = decoder_cfg or DecoderConfig()
        if acoustic.dim != feat_cfg.feat_dim:
            raise ValueError(f"Размерность гауссиан ({acoustic.dim}) не совпадает с признаками ({feat_cfg.feat_dim})")
        self._tree: Optional[LexiconTree] = None
        self._scorer: Optional[AcousticScorer] = None

    @property
    def tree(self) -> LexiconTree:
        if self._tree is None:
            self._tree = LexiconTree(self.lexicon, self.acoustic.phone_to_id, self.acoustic.sil_id, self.acoustic.trans_self)
        return self._tree

    @property
    def scorer(self) -> AcousticScorer:
        if self._scorer is None:
            self._scorer = self.acoustic.scorer()
        return self._scorer

    def set_scorer(self, scorer: AcousticScorer) -> None:
        """Точка расширения: подмена GMM на нейросетевой акустический блок."""
        self._scorer = scorer

    @classmethod
    def load(cls, path: str) -> "ASRModel":
        need = {"hmmdefs": "обучение (train)", "config.json": "обучение (train)", "lexicon.txt": "pack --lexicon",
                "lm": "pack --lm"}
        for f, how in need.items():
            if f == "lm":
                ok = any(os.path.exists(os.path.join(path, x)) for x in ("lm.arpa.gz", "lm.arpa"))
            else:
                ok = os.path.exists(os.path.join(path, f))
            if not ok:
                raise FileNotFoundError(f"В папке модели {path} нет {f if f != 'lm' else 'lm.arpa[.gz]'} — добавьте: {how}")
        cfg = load_json(os.path.join(path, "config.json"))
        lm_file = os.path.join(path, "lm.arpa.gz" if os.path.exists(os.path.join(path, "lm.arpa.gz")) else "lm.arpa")
        return cls(AcousticModel.load(os.path.join(path, "hmmdefs")), Lexicon.load(os.path.join(path, "lexicon.txt")),
                   ArpaLM.load(lm_file), from_dict(FeatureConfig, cfg["features"]), cfg["cmn_prior"],
                   from_dict(DecoderConfig, cfg.get("decoder", {})))

    def recognizer(self, decoder_cfg: Optional[DecoderConfig] = None) -> "StreamingRecognizer":
        return StreamingRecognizer(self, decoder_cfg)


class StreamingRecognizer:
    """accept_waveform() — по мере поступления аудио; partial() — промежуточный текст; finalize() — итог фразы."""

    def __init__(self, model: ASRModel, decoder_cfg: Optional[DecoderConfig] = None):
        self.model = model
        self.sample_rate = model.feat_cfg.sample_rate
        self.fe = FeatureExtractor(model.feat_cfg, model.cmn_prior)
        self.decoder = StreamingDecoder(model.tree, model.lm, decoder_cfg or model.decoder_cfg)
        self.reset()

    def reset(self) -> None:
        self.fe.reset()
        self.decoder.reset()
        self._audio = self._proc = 0.0

    def _feed(self, feats: np.ndarray) -> None:
        if len(feats):
            self.decoder.advance(self.model.scorer.log_likelihoods(feats))

    def accept_waveform(self, samples: np.ndarray) -> None:
        """samples: отсчёты 16 кГц моно, float32 [-1,1] или int16."""
        x = to_float32(samples)
        t0 = time.perf_counter()
        self._feed(self.fe.accept(x))
        self._proc += time.perf_counter() - t0
        self._audio += len(x) / self.sample_rate

    def partial(self) -> str:
        return self.decoder.partial().text

    def finalize(self) -> RecognitionResult:
        t0 = time.perf_counter()
        self._feed(self.fe.flush())
        hyp: Hypothesis = self.decoder.finalize()
        self._proc += time.perf_counter() - t0
        shift = self.model.feat_cfg.frame_shift_ms / 1000.0
        return RecognitionResult(hyp.text, [(w, f * shift) for w, f in zip(hyp.words, hyp.end_frames)],
                                 self._audio, self._proc)


def recognize_waveform(rec: StreamingRecognizer, wave: np.ndarray, chunk_ms: float = 100.0) -> RecognitionResult:
    """Подать запись блоками, как поток (так же работает микрофон)."""
    rec.reset()
    n = max(1, int(rec.sample_rate * chunk_ms / 1000.0))
    for i in range(0, len(wave), n):
        rec.accept_waveform(wave[i:i + n])
    return rec.finalize()
