# ruasr — локальное потоковое распознавание русской речи (GMM-HMM)

Реальное время, локально на CPU, GMM-HMM, MFCC (13 + Δ + ΔΔ = 39), N-граммная ЯМ + G2P, микрофон / файлы / обучение.
[Архитектура](docs/architecture.md) · [Форматы](docs/formats.md) · [План](docs/ROADMAP.md) · [Проверки](docs/BASELINE.md)

Основной цикл использует Kaldi data directory, NPY с индексом TSV, акустику NPZ и ARPA. Старые .mfc и hmmdefs в основной CLI не принимаются. Для WAV достаточно штатного PCM-ридера. Для FLAC и Opus нужен soundfile с подходящими кодеками или FFmpeg в PATH.

```
pip install -r requirements.txt     # numpy; scipy (желательно); sounddevice — для микрофона
# Linux, микрофон:  sudo apt install libportaudio2
```

## Быстрая проверка без данных

```bash
python -m unittest discover -s tests
python -m unittest discover -s tests -p test_smoke.py
```

Вторая команда запускает только короткий цикл во временном каталоге. Чтобы сохранить результат, из корня проекта выполните команды ниже. Для нового запуска используйте отдельное имя эксперимента.

```bash
python tools/make_toy_corpus.py --out data/toy --n-train 8 --n-dev 1 --n-lm 100 --seed 7
python -m ruasr features --data data/toy/train --out features/toy --jobs 1 --shard-mib 256
python -m ruasr lexicon --data data/toy/train --out data/toy/lexicon.txt
python -m ruasr lm --text data/toy/lm_text.txt --data data/toy/train --out data/toy/lm.arpa.gz
python -m ruasr train --data data/toy/train --feats features/toy --lexicon data/toy/lexicon.txt --out models/mono_v1 --experiment experiments/mono_v1 --jobs 1 --algorithm baum-welch --mixtures 1 --iters 1
python -m ruasr pack --model models/mono_v1 --lm data/toy/lm.arpa.gz --lexicon data/toy/lexicon.txt
python -m ruasr recognize --model models/mono_v1 data/toy/wav/dev_00000.wav
python -m ruasr evaluate --model models/mono_v1 --data data/toy/dev --metrics experiments/mono_v1/metrics.json
```

Кеш проверяется по списку и метаданным аудио и параметрам frontend. Для пересборки укажите новый каталог. Снимки параметров и финальные выравнивания пишутся только с --experiment. Автоматическое возобновление пока отсутствует.

## Реальные данные (Common Voice, русский)
```bash
python tools/commonvoice_to_kaldi.py --cv-dir cv --out data --max-train 5000 --max-dev 500 --max-test 500   # нужен ffmpeg
python -m ruasr features --data data/train --out features/train --jobs 4
python -m ruasr lexicon  --data data/train --out data/lex_train.txt
python -m ruasr lm       --text data/lm_text.txt --data data/train --max-vocab 15000 --out data/lm.arpa.gz
python -m ruasr lexicon  --lm data/lm.arpa.gz --out data/lex_decode.txt
python -m ruasr train    --data data/train --feats features/train --lexicon data/lex_train.txt --out models/mono_v1 --jobs 4
python -m ruasr pack     --model models/mono_v1 --lm data/lm.arpa.gz --lexicon data/lex_decode.txt
python -m ruasr tune     --model models/mono_v1 --data data/dev --save
python -m ruasr evaluate --model models/mono_v1 --data data/test
```
Свои данные: подготовьте `data/{wav.scp,text}` (WAV 16 кГц моно; транскрипции словами, без цифр и латиницы).
Свои произношения: `--dict файл` в команде `lexicon`. Готовая ЯМ (KenLM/SRILM): подставьте её ARPA в `pack --lm`.

## Распознавание
```bash
python -m ruasr recognize --model models/mono_v1 a.wav b.wav [--partials] [--rtf]
python -m ruasr devices                                    # список микрофонов
python -m ruasr live --model models/mono_v1                         # микрофон по умолчанию
python -m ruasr live --model models/mono_v1 --device 3 --output log.txt
python -m ruasr live --model models/mono_v1 --source file --file a.wav --realtime       # имитация микрофона
arecord -f S16_LE -r 16000 -c 1 | python -m ruasr live --model models/mono_v1 --source stdin
```
Программно:
```python
from ruasr.runtime.model import ASRModel
rec = ASRModel.load("models/mono_v1").recognizer()
rec.accept_waveform(chunk)        # float32 или int16, 16 кГц, моно
print(rec.partial()); print(rec.finalize().text)
```

По умолчанию train использует Viterbi. Параметр --algorithm baum-welch включает мягкое обучение. Оба варианта начинают с равномерной сегментации.

## Ограничения

Распознавание и обучение через CLI пока монофонные. Словарь строится без ударений, числа и латиница не раскрываются. Декодер хранит одну историю, конец фразы определяется по энергии. Проверка на синтетике не даёт оценки качества русской диктовки.
