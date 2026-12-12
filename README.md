# ruasr — локальное потоковое распознавание русской речи (GMM-HMM)

Реальное время, локально на CPU, GMM-HMM, MFCC (13 + Δ + ΔΔ = 39), N-граммная ЯМ + G2P, микрофон / файлы / обучение.
Только стандартные форматы: Kaldi data-директория, признаки HTK, акустика HTK hmmdefs, ЯМ ARPA, словарь `слово фонемы`.
Подробно о файлах и о данных на каждом этапе — `docs/ARCHITECTURE.md`.

```
pip install -r requirements.txt     # numpy; scipy (желательно); sounddevice — для микрофона
# Linux, микрофон:  sudo apt install libportaudio2
```

## Быстрая проверка без данных (синтетика, ~1 мин)
```bash
python tools/make_toy_corpus.py --out /tmp/toy
python -m ruasr features --data /tmp/toy/train --out /tmp/feats
python -m ruasr lexicon  --data /tmp/toy/train --out /tmp/lex_train.txt
python -m ruasr lm       --text /tmp/toy/lm_text.txt --data /tmp/toy/train --out /tmp/lm.arpa.gz
python -m ruasr lexicon  --lm /tmp/lm.arpa.gz --out /tmp/lex_decode.txt
python -m ruasr train    --data /tmp/toy/train --feats /tmp/feats --lexicon /tmp/lex_train.txt --out /tmp/model --mixtures 1,2,4 --iters 4,3,3
python -m ruasr pack     --model /tmp/model --lm /tmp/lm.arpa.gz --lexicon /tmp/lex_decode.txt
python -m ruasr evaluate --model /tmp/model --data /tmp/toy/dev
python -m unittest discover -s tests
```

## Реальные данные (Common Voice, русский)
```bash
python tools/commonvoice_to_kaldi.py --cv-dir cv --out data --max-train 5000 --max-dev 500 --max-test 500   # нужен ffmpeg
python -m ruasr features --data data/train --out work/feats --jobs 4
python -m ruasr lexicon  --data data/train --out work/lex_train.txt
python -m ruasr lm       --text data/lm_text.txt --data data/train --max-vocab 15000 --out work/lm.arpa.gz
python -m ruasr lexicon  --lm work/lm.arpa.gz --out work/lex_decode.txt
python -m ruasr train    --data data/train --feats work/feats --lexicon work/lex_train.txt --out model --jobs 4
python -m ruasr pack     --model model --lm work/lm.arpa.gz --lexicon work/lex_decode.txt
python -m ruasr tune     --model model --data data/dev --save
python -m ruasr evaluate --model model --data data/test
```
Свои данные: подготовьте `data/{wav.scp,text}` (WAV 16 кГц моно; транскрипции словами, без цифр и латиницы).
Свои произношения: `--dict файл` в команде `lexicon`. Готовая ЯМ (KenLM/SRILM): подставьте её ARPA в `pack --lm`.

## Распознавание
```bash
python -m ruasr recognize --model model a.wav b.wav [--partials] [--rtf]
python -m ruasr devices                                    # список микрофонов
python -m ruasr live --model model                         # микрофон по умолчанию
python -m ruasr live --model model --device 3 --output log.txt
python -m ruasr live --model model --source file --file a.wav --realtime       # имитация микрофона
arecord -f S16_LE -r 16000 -c 1 | python -m ruasr live --model model --source stdin
```
Программно:
```python
from ruasr.model import ASRModel
rec = ASRModel.load("model").recognizer()
rec.accept_waveform(chunk)        # float32 или int16, 16 кГц, моно
print(rec.partial()); print(rec.finalize().text)
```

## Ограничения v0
Не проверено на реальной речи и реальном микрофоне. Монофоны; G2P без ударений; числа/латиница не раскрываются;
декодер плотный (до ~10–20 тыс. слов); конец фразы определяется по энергии. Дорожная карта: трифоны → ударения и числа →
LDA/fMLLT, Baum-Welch → декодер с lookahead/WFST → нейросетевой акустический блок (`model.set_scorer`).
