"""Local TAR byte ranges encoded as archive.tar#offset:size.opus."""
import atexit
from io import BytesIO
from pathlib import Path
from threading import Lock

_lock = Lock()


def location(value):
    name, marker, tail = str(value).rpartition(".tar#")
    if marker and tail.endswith(".opus"):
        offset, size = map(int, tail[:-5].split(":"))
        if offset < 0 or size <= 0:
            raise ValueError(value)
        return Path(name + ".tar"), offset, size
    return Path(value), None, None


_file = None


@atexit.register
def close_archive():
    global _file
    with _lock:
        if _file is not None:
            _file.close()
            _file = None


def audio_input(value):
    path, offset, size = location(value)
    if offset is None:
        return value
    global _file
    with _lock:
        if _file is None or _file.name != str(path):
            if _file is not None:
                _file.close()
            _file = open(path, "rb")
        _file.seek(offset)
        data = _file.read(size)
    if len(data) != size:
        raise ValueError("short Opus range")
    return BytesIO(data)
