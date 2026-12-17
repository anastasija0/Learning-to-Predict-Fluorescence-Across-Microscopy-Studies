import threading
import time

LOCK = threading.Lock()


def say(who, message):
    line = f"{time.strftime('%H:%M:%S')} [{who}] {message}"
    with LOCK:
        print(line, flush=True)


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {seconds:02d}s"
