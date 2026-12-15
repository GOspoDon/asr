# Потоковый лексический декодер

13 декабря 2026 года. Windows, Ryzen 7 5700X, окружение E02. Акустика, словарь и LM уже построены. Для оценки нужны WAV из dev и штатный frontend с сохранённым CMN prior. Train, кеш признаков, дерево и параметры GMM остаются неизменными. Тестовое разбиение не используется.

## Воспроизведение

Из корня проекта в активированном окружении PowerShell выполнить

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m unittest discover -s tests
New-Item -ItemType Directory -Force experiments/E03
python -m ruasr pack --model models/tri_v1 --lm models/mono_v1/lm.arpa.gz --lexicon models/mono_v1/lexicon.txt
$w = Get-Content data/dev_small/wav.scp -First 3 | ForEach-Object {$_.Split(' ')[1]}
python -m ruasr recognize --model models/tri_v1 --rtf @w
python -m ruasr live --model models/tri_v1 --source file --file $w[0]
python -m ruasr evaluate --model models/tri_v1 --data data/dev_small --jobs 1 --show 0 --metrics experiments/E03/small.json --out experiments/E03/small.tsv
python -m ruasr evaluate --model models/tri_v1 --data data/dev --jobs 8 --show 0 --metrics experiments/E03/tri.json --out experiments/E03/tri.tsv
python -m ruasr evaluate --model models/mono_v1 --data data/dev --jobs 8 --show 0 --metrics experiments/E03/mono.json --out experiments/E03/mono.tsv
python -m ruasr tune --model models/tri_v1 --data data/dev_small --jobs 8 --beam 45,250 --lm-scale 4,7,10 --word-penalty=-10,0,10 | Tee-Object -FilePath experiments/E03/grid.txt
python -m ruasr evaluate --model models/tri_v1 --data data/dev --jobs 8 --lm-scale 7 --show 0 --metrics experiments/E03/tuned.json --out experiments/E03/tuned.tsv
```

Команда `python -m ruasr live --model models/tri_v1` открывает микрофон. С опцией `--source stdin` она принимает сырой PCM s16le, 16 кГц, моно. В live включена сегментация по энергии. Для точного сравнения блоков одной реплики используйте API без сегментации.

```python
from ruasr.runtime.model import ASRModel
from ruasr.audio.io import load_audio

model = ASRModel.load("models/tri_v1")
rec = model.recognizer()
samples = load_audio("file.wav", 16000)
for i in range(0, len(samples), 777):
    rec.accept_waveform(samples[i:i+777])
    print(rec.partial())
result = rec.finalize()
print(result.text, result.words, result.score, result.rtf)
rec.reset()
```

## Граф и оценки

Для каждого произношения expand_word задаёт соседей внутри слова. У границы ID −1. Для всех троек, включая невиданные, ContextTree.lookup возвращает три PDF. load_tied сверяет хеши, вопросы, PDF и инвариант E02, по которому ID матрицы переходов равен ID центральной фонемы. Для E01 берутся явные PDF и ID матрицы из строки монофона. Под одним родителем trie разделяет префиксы с одинаковой позицией, PDF и матрицей. Пауза имеет отдельную ветку.

Каждый кадр расходуется на одно излучающее состояние. Дуга между HMM складывает логарифмы выхода и входа. На выходе слова прибавляются один раз вес LM × ln P(слово | история) и word_penalty. До первого слова и после каждого слова выбирается пауза с вероятностью p или её пропуск с вероятностью 1−p. После выхода из паузы повторного выбора нет. EOS оплачивается только в finalize после завершённого слова с пропуском паузы или после выхода из конечной паузы. Пустая реплика и незавершённый путь дают пустой текст и −∞. Время конца слова равно числу потреблённых кадров × шагу кадра.

Суммы хранятся в float64 без сдвига шкалы. Внутри кадра ключ рекомбинации состоит из узла и последних N−1 слов с заполнением BOS. На границе различаются выходы слова и паузы. Даже для униграмм начальная пауза отличима от конечной, поскольку до первого слова EOS запрещён. Равенства разрешаются стабильным порядком обхода, слова сортируются при компиляции. Ссылки на предков сохраняются только из живых токенов. Память для итогового текста растёт с длиной высказывания. Кеш LM ограничен 32768 записями.

Луч отсекает излучающие состояния относительно лучшего на кадре и отдельно выходы слов относительно лучшего слова. По умолчанию остаются максимум 768 излучающих токенов, 40 выходов слов после LM и 4 разные истории на новых выходах слов за кадр. Лимит историй не распространяется на продолжающиеся слова. Для точного перебора на малых графах применяйте `--beam inf --max-active 0 --max-histories 0 --max-word-ends 0`. Для полного словаря это дорого. Сильное сужение луча может удалить начало нового слова, поскольку стоимость LM уже списана на предыдущей границе, а конкурирующие незавершённые слова ещё не получили оценку LM.

## Оценка качества и скорости

Сравнение режимов поиска, метрики, влияние pruning и обоснование параметров приведены в [техническом отчёте](DEVELOPMENT.md#6-потоковый-поиск-и-его-оптимизация). Для парного сравнения используйте одинаковую акустику, словарь, LM и контрольные записи.
