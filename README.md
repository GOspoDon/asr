# ruasr — локальное потоковое распознавание русской речи (GMM-HMM)

**Цель проекта — универсальное непрерывное распознавание русской речи и диктовка произвольного текста на CPU.**

## Развитие системы

[**Технический отчёт: математические модели, архитектура, обучение и результаты исследования**](docs/DEVELOPMENT.md)

Первоначальная система построена на MFCC-39, монофонных скрытых марковских моделях с гауссовыми смесями (GMM-HMM), фонетическом словаре и триграммной языковой модели. Для обучения реализованы алгоритмы Baum–Welch и Viterbi. Далее добавлены внутрисловные трифоны, связывание состояний посредством фонетических деревьев решений, масштабируемый конвейер обучения и потоковый поиск с предварительной оценкой языковой модели (LM lookahead). Отдельно исследованы варианты произношений, расширение словаря, перенос между корпусами и обработка тишины.

Контрольная классическая конфигурация — Golos100 tri, 3 000 PDF, 8 гауссиан на PDF, G2P v1, триграммная Golos LM и оптимизированный поиск e06 (192 активных токена). На 793 записях Golos dev получены WER 39,03% и CER 19,59%; исходный поиск на той же акустике давал WER 56,09%. Эти показатели относятся к домену Golos, а не к произвольной диктовке.

| Направление разработки | Техническая документация |
|---|---|
| Математические модели, архитектура и результаты | [Общий отчёт](docs/DEVELOPMENT.md) |
| Исходная акустика и обучение | [Базовая модель](docs/BASELINE.md) |
| Контекстно-зависимая акустика | [Трифоны и state tying](docs/triphones.md) |
| Масштабирование | [Подготовка Golos и обучение](docs/E04.md) |
| Потоковый поиск | [Декодер](docs/decoder.md), [LM lookahead](docs/E06.md) |
| Фонетическое представление | [Варианты произношений](docs/E07.md), [G2P v2](docs/E08.md), [согласованное сравнение](docs/E09.md) |
| Языковая модель и словарь | [Триграммы и интерполяция](docs/E11.md) |
| Дополнительная акустика | [VoxForge Russian](docs/E12.md) |
| Надёжность и диктовка | [Стабилизация](docs/E10.md) |
| Микрофон, тишина и паузы | [Захват](docs/E05-mic.md), [диагностика](docs/E13.md), [пустой путь](docs/E14.md) |

## Работа с моделями и словарём

Для подготовки экспериментального G2P v2 нужны артефакты исходной монофонной модели и внешние фонетические таблицы.
`python -m e08.prepare` строит альтернативные словари и аудит по train.
Обычная команда `lexicon` сохраняет прежний G2P. Расширенный словарь требует
акустической модели с соответствующим набором фонем.

Для Golos100 tri рекомендуется явный режим `--decoder e06` (192/10/0).
Без флага используются настройки модели. `--decoder legacy` отключает оба изменения поиска.

```powershell
python -m ruasr recognize --model models/E04_Golos100_tri --decoder e06 sample.wav
python -m ruasr live --model models/E04_Golos100_tri --decoder e06
python -m ruasr evaluate --model models/E04_Golos100_tri --decoder e06 --data data/dev_small --jobs 2
```

Для временного словаря доступен `--lexicon PATH`. В Python используйте
`model.recognizer(mode="e06")` или передайте `model.decoder_cfg.preset("e06")` с индивидуальными параметрами.

Реальное время, локально на CPU, GMM-HMM, MFCC (13 + Δ + ΔΔ = 39), N-граммная ЯМ + G2P, микрофон / файлы / обучение.
[Архитектура](docs/architecture.md) · [Форматы](docs/formats.md) · [План](docs/ROADMAP.md) · [Проверки](docs/BASELINE.md)

Основной цикл использует Kaldi data directory, NPY с индексом TSV, акустику NPZ и ARPA. Старые .mfc и hmmdefs в основной CLI не принимаются. Для WAV достаточно штатного PCM-ридера. Для FLAC и Opus нужен soundfile с подходящими кодеками или FFmpeg в PATH.

```
pip install -r requirements.txt     # numpy; scipy (желательно); sounddevice — для микрофона
# Linux, микрофон:  sudo apt install libportaudio2
```

## [Обучение акустической модели на VoxForge Russian](docs/E12.md)

Запуск и продолжение через `python -m e12.run --resume`. Лог `experiments/E12/night.log`, автоматический отчёт `experiments/E12/report.md`. Исходные акустические модели остаются без изменений.

## [Общеречевая LM и расширение словаря](docs/E11.md)

Девять вариантов сравнивают исходную Golos LM, собственную триграмму Tatoeba + UD Russian-Taiga и их интерполяцию при 44 537, 50 000 и 100 000 словоформ. Акустика Golos100 tri, G2P v1 и поиск E06 фиксированы. [Источники и контрольные суммы](docs/E11_sources.json). Подготовка и результаты приведены в отчёте. Исходный пакет и настройки по умолчанию сохранены.

После подготовки локальных артефактов языковых моделей можно сравнить один файл без переупаковки модели.

```powershell
python -m e11.recognize base 44537 speech.wav
python -m e11.recognize text 100000 speech.wav
python -m e11.recognize mix 100000 speech.wav
```

## [Стабилизация обучения и проверка диктовки](docs/E10.md)

Для самостоятельной записи запустите `python -m e10.general --list`, затем `python -m e10.general --speaker s01`. Говорите после READY. Проверьте результат через `python -m e10.general --check`. Личные записи остаются в игнорируемом Git каталоге `data/dev_general`. Перед подбором словаря и обучением собственной LM используйте `python -m e10.filter_lm --text train.txt --out clean.txt` и проверьте состав источников.

В `evaluate` скорость всего запуска показывает `wall_rtf`. Поле `rtf` сохраняет старое значение `processing_rtf`. Для продолжения обучения используйте `--resume`. Только для заведомо неизменных данных после восстановления доступен `--trust-cache`. Сглаживание Baum–Welch действует со следующего обновления параметров.

## Обучение монофонной акустики на Golos

Из корня проекта в активированном окружении Python 3.11+ выполните следующие команды. В Windows с локальным окружением можно заменить python на `.venv\Scripts\python.exe`.

```bash
python -m pip install -r requirements-golos.txt
python scripts/prepare_golos.py --download
python scripts/train_mono.py E00
python scripts/train_mono.py E01
```

Если Parquet уже есть в data/raw/golos10h, используйте `python scripts/prepare_golos.py --source data/raw/golos10h` вместо скачивания. См. [подробный протокол](docs/golos.md) и [результаты](docs/BASELINE.md).

Продолжение после остановки и примеры отдельных стадий

```bash
python scripts/train_mono.py E00 --resume
python scripts/train_mono.py E01 --resume
python scripts/train_mono.py E01 --resume --start em --end align
python scripts/train_mono.py E01 --start evaluate --end evaluate
```

## Контекстно-зависимая трифонная акустика

Требуются сохранённые результаты E00 и E01, исходные индексы Golos, признаки и монофонные выравнивания. [Описание трифонного обучения](docs/triphones.md) описывает все стадии, [форматы](docs/formats.md) задают схему вопросов и дерева.

```bash
python -m unittest discover -s tests
python scripts/train_tri.py smoke --check-parity
python scripts/train_tri.py E02 --check-parity
python scripts/train_tri.py E02 --resume
```

Последняя команда предназначена для продолжения существующего эксперимента. В `models/tri_v1` сохраняются контекстная акустика, вопросы и дерево. Выравнивания и сравнение условного правдоподобия с E01 находятся в `experiments/E02`. [Потоковый декодер](docs/decoder.md) добавляет словарь и LM к готовой акустике.

```bash
python -m ruasr pack --model models/tri_v1 --lm models/mono_v1/lm.arpa.gz --lexicon models/mono_v1/lexicon.txt
python -m ruasr recognize --model models/tri_v1 file.wav --rtf
python -m ruasr live --model models/tri_v1
python -m ruasr evaluate --model models/tri_v1 --data data/dev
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
python -m ruasr train --data data/toy/train --feats features/toy --lexicon data/toy/lexicon.txt --out models/toy --experiment experiments/toy --jobs 1 --algorithm baum-welch --mixtures 1 --iters 1
python -m ruasr pack --model models/toy --lm data/toy/lm.arpa.gz --lexicon data/toy/lexicon.txt
python -m ruasr recognize --model models/toy data/toy/wav/dev_00000.wav
python -m ruasr evaluate --model models/toy --data data/toy/dev --metrics experiments/toy/metrics.json
```

Кеш проверяется по списку и метаданным аудио и параметрам frontend. Для пересборки укажите новый каталог. Снимки параметров и финальные выравнивания пишутся только с --experiment. Для продолжения добавьте --resume к исходной команде train с тем же --experiment.

## Другой корпус (Common Voice, русский)
```bash
python tools/commonvoice_to_kaldi.py --cv-dir cv --out data/cv --max-train 5000 --max-dev 500 --max-test 500   # нужен ffmpeg
python -m ruasr features --data data/cv/train --out features/commonvoice --jobs 4
python -m ruasr lexicon  --data data/cv/train --out data/lex_train.txt
python -m ruasr lm       --text data/cv/lm_text.txt --data data/cv/train --max-vocab 15000 --out data/lm.arpa.gz
python -m ruasr lexicon  --lm data/lm.arpa.gz --out data/lex_decode.txt
python -m ruasr train    --data data/cv/train --feats features/commonvoice --lexicon data/lex_train.txt --out models/commonvoice --jobs 4
python -m ruasr pack     --model models/commonvoice --lm data/lm.arpa.gz --lexicon data/lex_decode.txt
python -m ruasr tune     --model models/commonvoice --data data/cv/dev --save
python -m ruasr evaluate --model models/commonvoice --data data/cv/test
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

Распознавание поддерживает монофоны и внутрисловные трифоны. Команда train обучает монофоны. Контекстное обучение запускается через scripts/train_tri.py. Словарь строится без ударений, числа и латиница не раскрываются. Декодер хранит несколько историй LM, конец фразы определяется по энергии. Качество на Golos относится к чтению фраз. Свободная диктовка и физический микрофон требуют отдельной проверки.
