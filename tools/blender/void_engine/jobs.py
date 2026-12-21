"""One background job at a time (a `void char build` or a background Blender), its output
kept for the panel and written to a log file. No UI here: ui.py polls `current`."""
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CLI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cli.py")


def void_bin():
    """VOID_BIN, else this checkout's release build, else `void` on PATH."""
    exe = "void.exe" if sys.platform == "win32" else "void"
    for p in (os.environ.get("VOID_BIN"), os.path.join(ROOT, "target", "release", exe)):
        if p and os.path.isfile(p): return p
    return shutil.which("void")


class Job:
    def __init__(self, name, argv, env=None):
        self.name, self.argv = name, argv
        self.lines, self.code = [], None
        self.start, self.end = time.monotonic(), None
        self.log = os.path.join(tempfile.gettempdir(), f"void_{name.split()[0]}.log")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     encoding="utf-8", errors="replace", bufsize=1,
                                     env={**os.environ, **(env or {})}, creationflags=flags)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        with open(self.log, "w", encoding="utf-8") as f:
            f.write(" ".join(self.argv) + "\n")
            for line in self.proc.stdout:
                f.write(line)
                self.lines.append(line.rstrip())
                del self.lines[:-200]
        self.code = self.proc.wait()
        self.end = time.monotonic()

    @property
    def running(self): return self.code is None

    def seconds(self): return (self.end or time.monotonic()) - self.start

    def stop(self):
        if self.running: self.proc.kill()


current = None


def start(name, argv, env=None):
    """Runs `argv` unless a job is already running; the job, or None."""
    global current
    if current and current.running: return None
    current = Job(name, argv, env)
    return current
