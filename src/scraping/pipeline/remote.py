import os
import secrets
import socket
import subprocess
import time

import requests


def list_files(remote, source_ids):
    found = set()
    for source_id in source_ids:
        base = f"{remote}/{source_id}"
        listing = subprocess.run(["rclone", "lsf", "-R", "--files-only", "--fast-list", base],
                                 capture_output=True, text=True)
        if listing.returncode == 3:               # folder doesn't exist yet: nothing uploaded for this source
            continue
        if listing.returncode:
            raise SystemExit(f"Could not list {base}:\n{listing.stderr.strip()}")
        found.update((source_id, rel_path) for rel_path in listing.stdout.splitlines())
    return found


class RcloneError(Exception):
    pass


class Rclone:
    # One rclone process for the whole run (`rclone rcd`), sent one HTTP request per file.
    # Starting `rclone moveto` for every file is slow: each new process looks up every folder of the
    # Drive path again, one API call per folder, before it uploads anything. The daemon remembers them,
    # and its single rate limiter keeps the workers under Drive's limits.

    def __init__(self, log_path):
        self.log_path, self.process = log_path, None

    def __enter__(self):
        with socket.socket() as probe:            # a free port for the daemon to listen on
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}/"
        self.auth = ("scraper", secrets.token_urlsafe(16))
        env = {**os.environ, "RCLONE_RC_USER": self.auth[0], "RCLONE_RC_PASS": self.auth[1]}   # not on the command line: other users can read that
        # its own process group: Ctrl+C stops the workers, but the daemon stays up for the uploads they finish
        detach = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "ab") as log:
            self.process = subprocess.Popen(["rclone", "rcd", f"--rc-addr=127.0.0.1:{port}"], env=env,
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=log, **detach)
        try:
            self.wait_until_ready()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *exc):
        self.stop()

    def wait_until_ready(self, timeout=30):
        deadline = time.monotonic() + timeout
        while self.process.poll() is None and time.monotonic() < deadline:
            try:
                requests.post(self.url + "rc/noop", auth=self.auth, json={}, timeout=2).raise_for_status()
                return
            except requests.RequestException:
                time.sleep(0.2)
        raise SystemExit(f"rclone rcd did not start; its messages are in {self.log_path}")

    def stop(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def call(self, command, **params):
        try:
            response = requests.post(self.url + command, auth=self.auth, json=params, timeout=(10, 1800))
        except requests.RequestException as error:
            raise RcloneError(f"rclone rcd unreachable ({error}); its messages are in {self.log_path}") from None
        if response.status_code != 200:
            try:
                message = response.json().get("error")
            except ValueError:
                message = None
            raise RcloneError(message or f"rclone {command} failed with HTTP {response.status_code}")
        return response.json()

    def pull(self, remote, rel, dest):
        # copy the file at remote/rel to the local path dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.call("operations/copyfile", srcFs=remote, srcRemote=rel, dstFs=str(dest.parent), dstRemote=dest.name)

    def upload(self, path, remote, rel):
        # moves path to remote/rel: upload, verify, then delete the local file (like `rclone moveto`)
        self.call("operations/movefile", srcFs=str(path.parent), srcRemote=path.name, dstFs=remote, dstRemote=rel)
