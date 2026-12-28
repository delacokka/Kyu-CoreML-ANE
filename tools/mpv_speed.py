#!/usr/bin/env python3
"""Headless libmpv speed harness for the grainkyu filter (untimed, vo=null).

Usage:
  mpv_speed.py LIBMPV VIDEO MODELS_DIR MODE REUSE FRAMES LOGPATH [HWDec] [extra vf opts]
Example:
  mpv_speed.py libmpv.dylib F4.mp4 neural upscale no 240 /tmp/run.log no profile=yes
Prints a JSON summary with wall time, FPS, and the grainkyu `prof` breakdown.
"""
import ctypes, json, os, re, sys, time

libpath, video, models, mode, reuse, frames, logpath = sys.argv[1:8]
hwdec = sys.argv[8] if len(sys.argv) > 8 else "no"
vf_extra = sys.argv[9] if len(sys.argv) > 9 else ""
os.environ["LMPV_COREML_DIR"] = models
if os.path.exists(logpath):
    os.unlink(logpath)

lib = ctypes.CDLL(libpath)
lib.mpv_create.restype = ctypes.c_void_p; lib.mpv_create.argtypes = []
lib.mpv_set_option_string.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]; lib.mpv_set_option_string.restype = ctypes.c_int
lib.mpv_initialize.argtypes = [ctypes.c_void_p]; lib.mpv_initialize.restype = ctypes.c_int
lib.mpv_command_string.argtypes = [ctypes.c_void_p, ctypes.c_char_p]; lib.mpv_command_string.restype = ctypes.c_int
lib.mpv_get_property_string.argtypes = [ctypes.c_void_p, ctypes.c_char_p]; lib.mpv_get_property_string.restype = ctypes.c_void_p
lib.mpv_free.argtypes = [ctypes.c_void_p]; lib.mpv_free.restype = None
lib.mpv_error_string.argtypes = [ctypes.c_int]; lib.mpv_error_string.restype = ctypes.c_char_p
lib.mpv_terminate_destroy.argtypes = [ctypes.c_void_p]; lib.mpv_terminate_destroy.restype = None

ctx = lib.mpv_create()
def opt(k, v):
    rc = lib.mpv_set_option_string(ctx, k.encode(), str(v).encode())
    if rc < 0:
        print(f"OPT_FAIL {k}={v}: {lib.mpv_error_string(rc).decode()}", file=sys.stderr)
def cmd(s):
    return lib.mpv_command_string(ctx, s.encode())
def prop(k):
    p = lib.mpv_get_property_string(ctx, k.encode())
    if not p:
        return None
    v = ctypes.cast(p, ctypes.c_char_p).value.decode()
    lib.mpv_free(p)
    return v

vf = f"@grainkyu:grainkyu=mode={mode}:reuse={reuse}:profile=yes:models-dir={models}"
if vf_extra:
    vf += ":" + vf_extra
for k, v in [
    ("vo", "null"), ("ao", "null"), ("aid", "no"), ("sid", "no"),
    ("terminal", "no"), ("msg-level", "all=info,ffmpeg=warn"),
    ("log-file", logpath), ("keep-open", "no"), ("cache", "no"),
    ("frames", str(frames)), ("hwdec", hwdec), ("vf", vf),
]:
    opt(k, v)
if os.environ.get("MPV_SPEED_TIMED") != "1":
    opt("untimed", "yes")
rc_init = lib.mpv_initialize(ctx)
if rc_init < 0:
    print(json.dumps({"error": f"init rc={rc_init}"})); sys.exit(1)
t0 = time.time()
rc_load = cmd(f'loadfile "{video}"')
first_pos = None
saw_pos = False
while time.time() - t0 < 120:
    time.sleep(0.005)
    tp = prop("time-pos")
    idle = prop("idle-active")
    eof = prop("eof-reached")
    if tp:
        saw_pos = True
        if first_pos is None:
            first_pos = time.time() - t0
    if idle == "yes" or eof == "yes":
        break
wall = time.time() - t0
drops = prop("frame-drop-count")
cmd("quit")
time.sleep(0.2)
lib.mpv_terminate_destroy(ctx)

prof = None
warm = None
done = None
try:
    txt = open(logpath, errors="replace").read()
    m = re.search(r"grainkyu: prof frames=(\d+) inf=(\d+) avg_ms total=([0-9.]+) alloc=([0-9.]+) fill=([0-9.]+) pred=([0-9.]+) read=([0-9.]+) luma=([0-9.]+) diff=([0-9.]+) backings=(\w+)", txt)
    if m:
        keys = ["frames", "inf", "total", "alloc", "fill", "pred", "read", "luma", "diff"]
        prof = {k: (int(m.group(i + 1)) if k in ("frames", "inf") else float(m.group(i + 1))) for i, k in enumerate(keys)}
        prof["backings"] = m.group(10)
    m = re.search(r"grainkyu: loaded models for (\d+x\d+).*?warm=([0-9.]+) ms", txt)
    if m:
        warm = {"size": m.group(1), "warm_ms": float(m.group(2))}
    m = re.search(r"grainkyu: done frames=(\d+) reused=(\d+) upscaled=(\d+) reuse=([0-9.]+)% avg_inference=([0-9.]+) ms", txt)
    if m:
        done = {"frames": int(m.group(1)), "reused": int(m.group(2)), "upscaled": int(m.group(3)), "reuse_pct": float(m.group(4)), "avg_inference_ms": float(m.group(5))}
except FileNotFoundError:
    pass
out = {
    "lib": os.path.basename(libpath), "video": os.path.basename(video), "mode": mode, "reuse": reuse,
    "requested_frames": int(frames), "hwdec": hwdec, "timed": os.environ.get("MPV_SPEED_TIMED") == "1",
    "frame_drop_count": drops, "wall_s": round(wall, 4),
    "wall_fps": round(int(frames) / wall, 2) if wall > 0 else None,
    "first_pos_s": round(first_pos, 3) if first_pos is not None else None,
    "warm": warm, "prof": prof, "done": done,
}
print(json.dumps(out, ensure_ascii=False))
