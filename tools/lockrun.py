#!/usr/bin/env python3
"""flock(2) wrapper for the shared Metal benchmark lock.

`flock` (the util-linux CLI) is NOT installed on macOS.  This wrapper takes the
same advisory lock on /tmp/metal_bench.lock using fcntl.flock(), which is the
flock(2) syscall the CLI uses, so it interoperates with any other process
(including a real `flock` binary elsewhere) that locks that path.

Usage:  python3 metal/custom/lockrun.py <command...>
Prints acquisition/release timestamps to stderr (for evidence logs).
"""
import fcntl
import subprocess
import sys
import time

PATH = "/tmp/metal_bench.lock"
TIMEOUT = 900.0


def main() -> int:
    f = open(PATH, "a+")
    t0 = time.time()
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            if time.time() - t0 > TIMEOUT:
                print(f"[lockrun] TIMEOUT waiting for {PATH}", file=sys.stderr)
                return 124
            time.sleep(0.2)
    waited = time.time() - t0
    print(f"[lockrun] acquired {PATH} after {waited:.1f}s :: {' '.join(sys.argv[1:])}", file=sys.stderr)
    rc = subprocess.call(sys.argv[1:])
    print(f"[lockrun] release rc={rc} held={time.time() - t0:.1f}s", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
