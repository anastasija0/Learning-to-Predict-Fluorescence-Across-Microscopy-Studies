import threading
from contextlib import contextmanager

STOP = threading.Event()


class Budget:
    def __init__(self, limit):
        self.left, self.lock = limit, threading.Lock()

    def take(self):
        if self.left is None:
            return True
        with self.lock:
            if self.left <= 0:
                return False
            self.left -= 1
            return True

    def spent(self):
        return self.left is not None and self.left <= 0


class Claims:
    # staging paths someone is working on, so a worker and the janitor never handle the same file
    def __init__(self):
        self.paths, self.changed = set(), threading.Condition()

    @contextmanager
    def hold(self, path, wait=False):
        # wait=False: yields False at once if someone else has the path; wait=True: waits for it
        with self.changed:
            while wait and path in self.paths:
                self.changed.wait()
            free = path not in self.paths
            self.paths.add(path)
        try:
            yield free
        finally:
            if free:
                with self.changed:
                    self.paths.discard(path)
                    self.changed.notify_all()


CLAIMS = Claims()
