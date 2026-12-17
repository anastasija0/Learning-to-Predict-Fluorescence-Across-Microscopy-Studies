import threading

import requests

RETRIES = 3                                       # tries per download before the file counts as failed
LOCAL = threading.local()


def session():
    # one connection pool per thread, kept between files: no new TCP + TLS handshake for every file
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    return LOCAL.session


def download_once(url, dest, part):
    with session().get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        expected = int(response.headers.get("Content-Length", -1))
        with open(part, "wb") as f:
            for chunk in response.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    if expected >= 0 and part.stat().st_size != expected:
        raise OSError(f"incomplete download: {part.stat().st_size} of {expected} bytes")
    part.replace(dest)


def transient(error):
    # the archive often drops connections or stalls: worth another try. A 404 is not.
    if isinstance(error, requests.HTTPError):
        return error.response is not None and error.response.status_code in (429, 500, 502, 503, 504)
    return isinstance(error, OSError)             # includes requests' connection, timeout and short-read errors


def download(url, dest, stop=None):
    stop = stop or threading.Event()              # once set (the run is stopping), no more tries
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        for attempt in range(1, RETRIES + 1):
            try:
                return download_once(url, dest, part)
            except Exception as error:
                if attempt == RETRIES or not transient(error) or stop.wait(5 * attempt):
                    raise
                session().close()                 # the connection may be broken: start a new one
                LOCAL.session = requests.Session()
    finally:
        part.unlink(missing_ok=True)              # still there only if the download failed
