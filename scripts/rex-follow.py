"""Stream a single Rex command over SSH, resuming each channel at its byte offset."""

import base64
import os
import shlex
import signal
import subprocess
import sys
import time

# The remote reader is disposable. Only the Rex worker consumes "start".
# Frame stderr separately so an SSH banner cannot change the replay offset.
READER = r"""
import base64, fcntl, os, sys, time
os.chdir(sys.argv[2])
offsets = dict(zip(("stdout", "stderr"), map(int, sys.argv[3:])))
with open("pid") as f:
    worker = int(f.read())
with open("sync.lock", "a") as guard:
    fcntl.flock(guard, fcntl.LOCK_EX)
    if os.path.exists("ready"):
        open("start", "a").close()
while True:
    finished = os.path.exists("status")
    read = False
    for channel in offsets:
        if not os.path.isfile(channel):
            continue
        with open(channel, "rb") as f:
            f.seek(offsets[channel])
            data = f.read(32768)
        if data:
            print(channel, base64.b64encode(data).decode(), flush=True)
            offsets[channel] += len(data)
            read = True
    if not read:
        if finished:
            with open("status") as f:
                print("status", int(f.read()))
            break
        try:
            os.kill(worker, 0)
        except (ProcessLookupError, PermissionError):
            if not os.path.exists("status"):
                print("Rex worker disappeared without a result", file=sys.stderr)
                print("status 125")
                break
        time.sleep(0.2)
"""


def follow(host, options, directory, marker):
    streams = {"stdout": sys.stdout.buffer, "stderr": sys.stderr.buffer}
    offsets = dict.fromkeys(streams, 0)
    for attempt in range(3):
        if attempt:
            print("Rex: reconnecting to the same job", file=sys.stderr)
            time.sleep(attempt)
        cmd = [
            "ssh", *shlex.split(options), host, "python3", "-u", "-", "rex-follow",
            directory, *map(str, offsets.values()),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as reader:
            try:
                reader.stdin.write(READER.encode())
                reader.stdin.close()
                for line in reader.stdout:
                    if not line.endswith(b"\n"):
                        break  # Truncated frame. Request it again.
                    channel, value = line.rstrip().split(b" ", 1)
                    if channel == b"status":
                        status = int(value)
                        if 0 <= status <= 255:
                            with open(marker, "w") as result:
                                result.write(str(status))
                            return status
                        return 125
                    name = channel.decode()
                    data = base64.b64decode(value, validate=True)
                    stream = streams[name]
                    try:
                        stream.write(data)
                        stream.flush()
                    except BrokenPipeError:
                        # The local consumer left. Drain to the real remote status.
                        with open(os.devnull, "wb") as sink:
                            os.dup2(sink.fileno(), stream.fileno())
                    offsets[name] += len(data)
            except (BrokenPipeError, ValueError, KeyError):
                print("Rex: interrupted or invalid frame", file=sys.stderr)
            finally:
                # Popen waits on exit. Stop SSH first, even during cancellation.
                if reader.poll() is None:
                    reader.kill()
    return 125


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda number, frame: sys.exit(128 + number))
    sys.exit(follow(*sys.argv[1:]))
