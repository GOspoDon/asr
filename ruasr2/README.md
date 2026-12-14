# ruasr2

Локальный CPU-распознаватель для vosk-model-small-ru-0.22. Поддерживается
именно эта версия final.mdl. Результаты и ограничения приведены в [E17](../docs/E17.md).
Исходники и лицензии указаны в [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES.md).

## Запуск в PowerShell

Команды выполняются из корня проекта. На машине E17 окружение и импорт уже готовы.

~~~powershell
$py = "$PWD\experiments\E17\env\Scripts\python.exe"
$m = 'models/ruasr2_ru'
& $py -m ruasr2 recognize --model $m speech.wav --rtf
& $py -m ruasr2 live --model $m --rtf
& $py -m ruasr2 evaluate --model $m --data data/dev_small
~~~

Для микрофона дождитесь READY. Завершение по Ctrl+C. Список устройств
выводится командой `& $py -m sounddevice`, номер задаётся через `--device 2`.
Partial и RTF выводятся в stderr, финальные сегменты в stdout.
Live включает endpointing, для WAV он включается флагом `--endpoint`.
Флаги `--no-endpoint`, `--partial` и `--no-partial` переключают режим.
Вход WAV моно 16 кГц. Для stdin вместо имени файла укажите дефис,
передавайте сырой mono signed PCM16 LE, 16 кГц без заголовка.
Пример для cmd.exe с бинарным перенаправлением:

~~~bat
experiments\E17\env\Scripts\python.exe -m ruasr2 recognize --model models/ruasr2_ru - --endpoint --partial --rtf < speech.pcm
~~~

## Подготовка на новом ПК

Python 3.13 x64. Для готовой папки models/ruasr2_ru достаточно установить
зависимости. Ни Vosk, ни Kaldi, ни старый пакет ruasr для работы не нужны.

~~~powershell
py -3.13 -m venv experiments/E17/env
$py = "$PWD\experiments\E17\env\Scripts\python.exe"
& $py -m pip install -r ruasr2/requirements.txt
~~~

Для однократного импорта нужны fstsymbols, fstcompose и fstconvert из OpenFst
с поддержкой olabel_lookahead. Здесь использованы утилиты окружения E16.
Запуск в отдельном окне PowerShell позволяет сохранить PATH основной сессии.

~~~powershell
$py = "$PWD\experiments\E17\env\Scripts\python.exe"
$env:PATH = "$PWD\experiments\E16\env\Library\bin;$env:PATH"
& $py -m ruasr2 import-model --source models/vosk-model-small-ru-0.22 --out models/ruasr2_ru
~~~

WSL не требуется. Импортируйте в новую папку. Для повторного импорта из уже
подготовленных локальных промежуточных файлов hc и words можно добавить
`--prepared experiments/E17`. Загружайте только доверенные файлы модели.
При переносе на другую машину копируйте всю папку импорта, без кэша Numba.

## Потоковый Python API

~~~python
from ruasr2 import Model, Stream
from threadpoolctl import threadpool_limits

with threadpool_limits(limits=1):
    stream = Stream(Model("models/ruasr2_ru"))
    with open("speech.pcm", "rb") as f:
        while block := f.read(3200):
            for segment in stream.accept(block):
                print(segment)
            preview = stream.partial()
    print(stream.flush())
~~~

Каждый блок должен содержать целые отсчёты. Partial может меняться.
Используйте для итогового текста только результаты accept и flush.
Flush завершает остаток и сбрасывает поток, reset отбрасывает незавершённое.
RTF команды учитывает время обработки звука без ожидания микрофона и загрузки
модели. Первый запуск компилирует функции Numba и может занять больше времени.
