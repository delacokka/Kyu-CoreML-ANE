#!/usr/bin/env python3
"""Headless libmpv seek/reset test with output dumps (serial vs async prototype).

Usage: mpv_seek_dump.py LIBMPV VIDEO MODELS MODE REUSE SEEK_TO LOGPATH DUMPDIR DUMPMAX
"""
import ctypes, os, sys, time

libpath, video, models, mode, reuse, seek_to, logpath, dumpdir, dumpmax = sys.argv[1:11]
os.environ["LMPV_COREML_DIR"] = models
os.makedirs(dumpdir, exist_ok=True)
if os.path.exists(logpath):
    os.unlink(logpath)

lib = ctypes.CDLL(libpath)
lib.mpv_create.restype = ctypes.c_void_p; lib.mpv_create.argtypes = []
lib.mpv_set_option_string.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]; lib.mpv_set_option_string.restype = ctypes.c_int
lib.mpv_initialize.argtypes = [ctypes.c_void_p]; lib.mpv_initialize.restype = ctypes.c_int
lib.mpv_command_string.argtypes = [ctypes.c_void_p, ctypes.c_char_p]; lib.mpv_command_string.restype = ctypes.c_int
lib.mpv_get_property_string.argtypes = [ctypes.c_void_p, ctypes.c_char_p]; lib.mpv_get_property_string.restype = ctypes.c_void_p
lib.mpv_free.argtypes = [ctypes.c_void_p]; lib.mpv_free.restype = None
lib.mpv_terminate_destroy.argtypes = [ctypes.c_void_p]; lib.mpv_terminate_destroy.restype = None

ctx = lib.mpv_create()
def opt(k, v):
    rc = lib.mpv_set_option_string(ctx, k.encode(), str(v).encode())
    if rc < 0:
        print(f"OPT_FAIL {k}={v}", file=sys.stderr)
def cmd(s):
    return lib.mpv_command_string(ctx, s.encode())
def prop(k):
    p = lib.mpv_get_property_string(ctx, k.encode())
    if not p:
        return None
    v = ctypes.cast(p, ctypes.c_char_p).value.decode()
    lib.mpv_free(p)
    return v

vf = (f"@grainkyu:grainkyu=mode={mode}:reuse={reuse}:profile=yes:verbose=yes"
      f":models-dir={models}:dump-dir={dumpdir}:dump-max={dumpmax}")
for k, v in [
    ("vo", "null"), ("ao", "null"), ("aid", "no"), ("sid", "no"),
    ("terminal", "no"), ("msg-level", "all=info,ffmpeg=warn"),
    ("log-file", logpath), ("keep-open", "no"), ("cache", "no"),
    ("hwdec", "videotoolbox-copy"), ("vf", vf),
]:
    opt(k, v)
print("init rc=", lib.mpv_initialize(ctx))
print("loadfile rc=", cmd(f'loadfile "{video}"'))
t0 = time.time()
seek_rc = None
while time.time() - t0 < 12:
    time.sleep(0.005)
    tp = prop("time-pos")
    idle = prop("idle-active")
    if tp is not None and seek_rc is None:
        try:
            if float(tp) >= 0.25:
                seek_rc = cmd(f"seek {seek_to} absolute")
                print(f"seek {seek_to} at wall {time.time()-t0:.2f}s, time-pos={tp}")
        except (TypeError, ValueError):
            pass
    if seek_rc is not None:
        try:
            if float(tp) >= float(seek_to) + 0.6:
                break
        except (TypeError, ValueError):
            pass
    if idle == "yes":
        break
print("quit rc=", cmd("quit"))
time.sleep(0.2)
lib.mpv_terminate_destroy(ctx)
print("done")
