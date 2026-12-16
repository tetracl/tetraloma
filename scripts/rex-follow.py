"""Stream a single Rex command over SSH, resuming each channel at its byte offset."""

import base64
import shlex
import subprocess
import sys
import time

# The remote reader is disposable. Only the Rex worker consumes "start".
# Frame stderr separately so an SSH banner cannot change the replay offset.
READER = r"""
import base64, os, sys, time
os.chdir(sys.argv[2])
offsets = dict(zip(("stdout", "stderr"), map(int, sys.argv[3:])))
with open("ready") as f:
    worker = int(f.read())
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
        except ProcessLookupError:
            if not os.path.exists("status"):
                sys.exit("Rex worker disappeared without a result")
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
            except BrokenPipeError:
                continue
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
                streams[name].write(data)
                streams[name].flush()
                offsets[name] += len(data)
    return 125


if __name__ == "__main__":
    sys.exit(follow(*sys.argv[1:]))
