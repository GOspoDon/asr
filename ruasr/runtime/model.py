"""Packaged model and streaming recognizer."""
from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from ruasr.acoustic.gmm import AcousticModel, AcousticScorer
from ruasr.language.arpa import ArpaLM
from ruasr.audio.io import to_float32
from ruasr.config import DecoderConfig, FeatureConfig
from ruasr.decoding.token_passing import Hypothesis, LexiconTree, StreamingDecoder
from ruasr.features.frontend import FeatureExtractor
from ruasr.phonetics.g2p import Lexicon

from ruasr.storage.experiment import peak_rss
from ruasr.storage.acoustic_io import load_acoustic


def attach(model_dir: str, lm_path: Optional[str] = None, lexicon_path: Optional[str] = None) -> None:
    """Положить в папку модели языковую модель и/или словарь (копирование файлов)."""
    if lm_path:
        name = "lm.arpa.gz" if str(lm_path).endswith(".gz") else "lm.arpa"
        target = os.path.join(model_dir, name)
        if not os.path.exists(target) or not os.path.samefile(lm_path, target):
            shutil.copyfile(lm_path, target)
        old = os.path.join(model_dir, "lm.arpa" if name.endswith(".gz") else "lm.arpa.gz")
        if os.path.exists(old):
            os.remove(old)
    if lexicon_path:
        target = os.path.join(model_dir, "lexicon.txt")
        if not os.path.exists(target) or not os.path.samefile(lexicon_path, target):
            shutil.copyfile(lexicon_path, target)


@dataclass
class RecognitionResult:
    text: str
    words: List[Tuple[str, float]] = field(default_factory=list)   # (слово, время конца, с)
    audio_sec: float = 0.0
    proc_sec: float = 0.0
    score: float = -np.inf
    stats: dict = field(default_factory=dict)

    @property
    def rtf(self) -> float:
        """Real-Time Factor = время обработки / длительность аудио."""
        return self.proc_sec / self.audio_sec if self.audio_sec > 0 else float("nan")


class ASRModel:
    def __init__(self, acoustic: AcousticModel, lexicon: Lexicon, lm: ArpaLM, feat_cfg: FeatureConfig,
                 cmn_prior, decoder_cfg: Optional[DecoderConfig] = None, context_tree=None):
        self.acoustic, self.lexicon, self.lm = acoustic, lexicon, lm
        self.feat_cfg = feat_cfg
        self.cmn_prior = np.asarray(cmn_prior, dtype=float)
        self.decoder_cfg = decoder_cfg or DecoderConfig()
        if acoustic.dim != feat_cfg.feat_dim:
            raise ValueError(f"Размерность гауссиан ({acoustic.dim}) не совпадает с признаками ({feat_cfg.feat_dim})")
        ctx = acoustic.contexts
        self.context_tree = context_tree
        if context_tree is None and (acoustic.bank.pdf_ids.shape != (len(acoustic.phones), 3)
                or np.any(ctx[:, [0, 2]] != -1) or not np.array_equal(ctx[:, 1], np.arange(len(ctx)))):
            raise ValueError("context-dependent acoustic model requires tree.json, questions.json and tying.json")
        self._tree: Optional[LexiconTree] = None
        self._scorer: Optional[AcousticScorer] = None

    @property
    def tree(self) -> LexiconTree:
        if self._tree is None:
            self._tree = LexiconTree(self.lexicon, self.acoustic.phone_to_id, self.acoustic.sil_id, self.acoustic.bank, self.context_tree)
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
    def load(cls, path: str, *, lexicon_path=None) -> "ASRModel":
        need = {"acoustic.npz": "обучение (train)", "config.json": "обучение (train)", "lexicon.txt": "pack --lexicon",
                "lm": "pack --lm"}
        for f, how in need.items():
            if f == "lm":
                ok = any(os.path.exists(os.path.join(path, x)) for x in ("lm.arpa.gz", "lm.arpa"))
            else:
                ok = os.path.exists(os.path.join(path, f))
            if not ok:
                raise FileNotFoundError(f"В папке модели {path} нет {f if f != 'lm' else 'lm.arpa[.gz]'} — добавьте: {how}")
        tree = None
        if any(os.path.exists(os.path.join(path, f)) for f in ("tree.json", "questions.json", "tying.json")):
            from ruasr.storage.triphone import load_tied
            acoustic, tree, cfg, prior, decoder = load_tied(path, with_decoder=True)
        else:
            acoustic, cfg, prior, decoder = load_acoustic(path)
        lm_file = os.path.join(path, "lm.arpa.gz" if os.path.exists(os.path.join(path, "lm.arpa.gz")) else "lm.arpa")
        return cls(acoustic, Lexicon.load(lexicon_path or os.path.join(path, "lexicon.txt")),
                   ArpaLM.load(lm_file), cfg, prior, decoder, tree)

    def recognizer(self, decoder_cfg: Optional[DecoderConfig] = None, *, mode=None) -> "StreamingRecognizer":
        if mode is not None:
            decoder_cfg = (decoder_cfg or self.decoder_cfg).preset(mode)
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
        self._audio = self._proc = self._gauss = self._max_block = 0.0
        self._pending = np.empty(0, dtype=np.float32)

    def _feed(self, feats: np.ndarray) -> None:
        if len(feats):
            t = time.perf_counter()
            emissions = self.model.scorer.log_likelihoods(feats)
            self._gauss += time.perf_counter()-t
            self.decoder.advance(emissions)

    def accept_waveform(self, samples: np.ndarray) -> None:
        """samples: отсчёты 16 кГц моно, float32 [-1,1] или int16."""
        x = to_float32(samples)
        t0 = time.perf_counter()
        # Fixed batches keep BLAS rounding independent of the caller's chunks.
        data = np.concatenate((self._pending, x))
        block = self.sample_rate // 20
        end = len(data) // block * block
        for i in range(0, end, block):
            t = time.perf_counter()
            self._feed(self.fe.accept(data[i:i+block]))
            self._max_block = max(self._max_block, time.perf_counter()-t)
        self._pending = data[end:].copy()
        self._proc += time.perf_counter() - t0
        self._audio += len(x) / self.sample_rate

    def partial(self) -> str:
        return self.decoder.partial().text

    def finalize(self) -> RecognitionResult:
        t0 = time.perf_counter()
        if len(self._pending):
            self._feed(self.fe.accept(self._pending))
            self._pending = self._pending[:0]
        self._feed(self.fe.flush())
        hyp: Hypothesis = self.decoder.finalize()
        self._proc += time.perf_counter() - t0
        shift = self.model.feat_cfg.frame_shift_ms / 1000.0
        return RecognitionResult(hyp.text, [(w, f * shift) for w, f in zip(hyp.words, hyp.end_frames)],
                                 self._audio, self._proc, hyp.score,
                                 dict(self.decoder.stats, gaussian_s=self._gauss, peak_block_s=self._max_block,
                                      peak_bytes=peak_rss() or 0, final_s=time.perf_counter()-t0))


def recognize_waveform(rec: StreamingRecognizer, wave: np.ndarray, chunk_ms: float = 100.0) -> RecognitionResult:
    """Подать запись блоками, как поток (так же работает микрофон)."""
    rec.reset()
    n = max(1, int(rec.sample_rate * chunk_ms / 1000.0))
    for i in range(0, len(wave), n):
        rec.accept_waveform(wave[i:i + n])
    return rec.finalize()
