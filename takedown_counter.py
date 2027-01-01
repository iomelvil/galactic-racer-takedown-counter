"""
Takedown counter: listens to your PC's audio, counts a sound effect, and shows
the count on top of the game. Windows 10/11.

It only listens to the speaker output and draws its own window. It does not
touch the game's files, memory or process.

SETUP
    python -m pip install numpy PyAudioWPatch
    Set the game to Borderless or Windowed (not exclusive Fullscreen).

TEACH IT THE SOUND (once)
    1. python takedown_counter.py --record
    2. Race with in-game music off and get a few takedowns, hands on the
       controller. Close the script when done. The whole session is saved in
       the "captures" folder (about 6 MB per minute).
       (Or, without --record, press F9 up to 30 seconds after a takedown.)
    3. Open that file in Audacity, cut it down to just the takedown sound
       (about 0.5 to 1.5 seconds), and export it as a WAV into "templates".
       With 3 or more clips, the script lines them up
       and keeps only what they share, so music and engine noise drop out.
       Cut clips from different points in the music. 5 to 10 is ideal.
    4. Restart the script.

    Once it works, --save-sound stores what it learned in takedown_sound.npy, and
    the clips are no longer needed. Clips in "templates" are used first if present.

HOTKEYS
    F6  subtract 1      F7  add 1
    F8  tap: reset the race count (the total is kept)
        hold 2 seconds: reset the race count and the total
    F9  save the last 30 seconds of audio

OVERLAY
    It only appears while the game is the active window. Counting continues
    when it is hidden. Use --always-show to see it all the time.

NO SOUND?
    The console prints "Hearing sound on: ..." once it hears something, and the
    overlay says NO SOUND HEARD if everything is quiet for 5 seconds.
    Plugged in a headset after starting? Restart the script.
    --device headset   listens only to outputs with "headset" in the name.

TUNING
    python takedown_counter.py --test captures/some_file.wav
        Lists every match plus the closest misses, so you can pick a threshold.
    python takedown_counter.py --threshold 0.35
        Missing takedowns: lower it. False counts: raise it.
"""
import argparse
import faulthandler
import importlib.util
import json
import queue
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

RATE = 48000
NFFT = 2048
HOP = 512
BANDS = 64
FMIN, FMAX = 200, 12000      # skips most low engine rumble
FROZEN = getattr(sys, "frozen", False)        # True when running as the .exe
HERE = Path(sys.executable if FROZEN else __file__).resolve().parent
SOUND = Path(getattr(sys, "_MEIPASS", HERE)) / "takedown_sound.npy"   # learned sound
TEMPLATES = HERE / "templates"
CAPTURES = HERE / "captures"
STATE = HERE / "takedowns.json"
CAPTURE_SECONDS = 30
GAME_TITLE = "galactic racer"  # the overlay only shows while this window is active
GAME_CLASS = "UnrealWindow"
HOLD_SECONDS = 2             # hold F8 this long to reset the total too


# ---------------------------------------------------------------- audio files
def read_wav(path):
    with wave.open(str(path), "rb") as w:
        ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = (np.where(v >= 1 << 23, v - (1 << 24), v) / (1 << 23)).astype(np.float32)
    else:
        raise ValueError(f"{path}: export as 16-bit or 24-bit PCM WAV")
    x = x.reshape(-1, ch).mean(axis=1)
    if rate != RATE:
        t = np.arange(int(len(x) * RATE / rate)) * rate / RATE
        x = np.interp(t, np.arange(len(x)), x).astype(np.float32)
    return x


def write_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


# ------------------------------------------------------------------ detection
def _filterbank():
    edges = np.geomspace(FMIN, FMAX, BANDS + 1)
    freqs = np.fft.rfftfreq(NFFT, 1 / RATE)
    fb = np.zeros((BANDS, len(freqs)), np.float32)
    for i in range(BANDS):
        hit = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if not hit.any():
            hit[np.argmin(np.abs(freqs - (edges[i] + edges[i + 1]) / 2))] = True
        fb[i, hit] = 1 / hit.sum()
    return fb


FB = _filterbank()
WINDOW = np.hanning(NFFT).astype(np.float32)


def column(frame):
    """One time slice of the spectrogram, in log bands."""
    return np.log(FB @ (np.abs(np.fft.rfft(frame * WINDOW)) ** 2) + 1e-4)


def spectrogram(x):
    return np.array([column(x[i:i + NFFT]) for i in range(0, len(x) - NFFT + 1, HOP)])


def similarity(patch, t, w):
    """1 = same pattern, 0 = unrelated. w says how much each cell matters."""
    s = w.sum(axis=0) + 1e-9
    p = patch - (w * patch).sum(axis=0) / s
    q = t - (w * t).sum(axis=0) / s
    return float((w * p * q).sum() /
                 (np.sqrt((w * p * p).sum() * (w * q * q).sum()) + 1e-6))


def combine(clips):
    """Line up several clips and keep what they share, so music drops out.

    Returns (pattern, weights, [(clip name, how well it fits the others)]).
    """
    specs = [spectrogram(x) for _, x in clips]
    specs = [s - s.mean(axis=0) for s in specs]

    def best_offset(s, ref):
        """Where s sits relative to ref, and how similar they are there."""
        best = (-1.0, 0)
        need = int(0.6 * min(len(s), len(ref)))
        for off in range(need - len(s), len(ref) - need + 1):
            a, b = max(0, off), min(len(ref), off + len(s))
            p, q = s[a - off:b - off], ref[a:b]
            best = max(best, (similarity(p, q, np.ones_like(q)), off))
        return best

    # Start from the clip most like all the others, then refine the alignment
    totals = [sum(best_offset(s, r)[0] for s in specs if s is not r) for r in specs]
    ref = specs[int(np.argmax(totals))]
    for _ in range(3):
        fits = [best_offset(s, ref) for s in specs]
        lo = min(o for _, o in fits)
        size = max(o + len(s) for (_, o), s in zip(fits, specs)) - lo
        stack = np.full((len(specs), size, BANDS), np.nan)
        for k, ((_, o), s) in enumerate(zip(fits, specs)):
            stack[k, o - lo:o - lo + len(s)] = s
        covered = (~np.isnan(stack[:, :, 0])).sum(axis=0) >= max(2, 0.7 * len(specs))
        stack = stack[:, covered]
        ref = np.nanmedian(stack, axis=0)

    # Trust the parts that agree between clips, ignore the parts that don't
    spread = np.nanmean((stack - ref) ** 2, axis=0)
    weights = 1 / (spread + 0.25 * np.median(spread) + 1e-6)
    weights = np.minimum(weights / np.median(weights), 4)

    fit = []
    for k, (name, _) in enumerate(clips):       # each clip against the others only
        rest = np.nanmedian(np.delete(stack, k, axis=0), axis=0)
        ok = ~np.isnan(stack[k, :, 0]) & ~np.isnan(rest[:, 0])
        fit.append((name, similarity(stack[k, ok], rest[ok], np.ones_like(rest[ok]))))
    return ref, weights, fit


class Detector:
    def __init__(self, templates, threshold, cooldown, separate=False):
        self.threshold, self.cooldown = threshold, cooldown
        self.templates = []
        for name, x in templates:
            if not 0.2 <= len(x) / RATE <= 4:
                raise ValueError(f"{name}: trim to 0.5-1.5 s (it is {len(x) / RATE:.1f} s)")
        if len(templates) >= 3 and not separate:
            pattern, weights, fit = combine(templates)
            self.templates = [("combined", pattern, weights)]
            print(f"Combined {len(templates)} clips into one {len(pattern) * HOP / RATE:.1f} s pattern. "
                  "How well each clip fits the others:")
            for name, f in sorted(fit, key=lambda p: -p[1]):
                print(f"    {f:.2f}  {name}" + ("   <- doesn't match, try removing it" if f < 0.3 else ""))
        else:
            for name, x in templates:
                spec = spectrogram(x)
                self.templates.append((name, spec, np.ones_like(spec)))
        self.size = max((len(t) for _, t, _ in self.templates), default=1)
        self.cols = np.zeros((self.size, BANDS), np.float32)
        self.seen = 0
        self.pending = np.zeros(0, np.float32)
        self.last_hit = -1e9
        self.best = 0.0
        self.history = None             # set to [] to keep every score (--test)

    def feed(self, x):
        """Feed audio in; returns [(seconds, score, template name), ...]."""
        hits = []
        if not self.templates:
            return hits
        self.pending = np.concatenate([self.pending, x])
        while len(self.pending) >= NFFT:
            self.cols[:-1] = self.cols[1:]
            self.cols[-1] = column(self.pending[:NFFT])
            self.pending = self.pending[HOP:]
            self.seen += 1
            now = self.seen * HOP / RATE
            score, name = max(
                (similarity(self.cols[-len(t):], t, w), n)
                for n, t, w in self.templates)
            if self.seen < self.size:
                continue
            self.best = max(self.best, score)
            if self.history is not None:
                self.history.append((score, now))
            if score >= self.threshold and now - self.last_hit >= self.cooldown:
                self.last_hit = now
                hits.append((now, score, name))
        return hits


def load_templates():
    return [(p.name, read_wav(p)) for p in sorted(TEMPLATES.glob("*.wav"))]


# ------------------------------------------------- exact-sound matching
# The game plays the same recording every time. Above the engine rumble, that
# recording can be found by sliding its waveform along the audio.
BAND = (4000, 12000)
TAPS = 255


def _bandpass():
    n = np.arange(TAPS) - TAPS // 2
    low = lambda f: 2 * f / RATE * np.sinc(2 * f / RATE * n)
    return (low(BAND[1]) - low(BAND[0])) * np.hamming(TAPS)


FIR = _bandpass()


def fftconv(x, h):
    """Convolution, keeping only the fully overlapping part."""
    n = len(x) + len(h) - 1
    size = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(h, size), size)
    return y[len(h) - 1:len(x)]


def slide(x, pattern):
    """Similarity (0 to 1) of pattern against every position in x."""
    n = len(pattern)
    total = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    energy = np.sqrt(np.maximum(total[n:] - total[:-n], 0) + n * 1e-10)
    return fftconv(x, pattern[::-1]) / (energy * np.linalg.norm(pattern) + 1e-12)


def learn_sound(clips):
    """Average the clips, lined up to the exact sample, so only the shared
    recording is left. Returns (pattern, [(clip name, fit with the others)])."""
    xs = [fftconv(np.pad(x, TAPS // 2), FIR) for _, x in clips]

    def lag(x, ref):
        """Where ref starts inside x, and how well it matches."""
        pad = len(ref) // 2
        s = slide(np.pad(x, pad), ref)
        i = int(np.argmax(s))
        return float(s[i]), i - pad

    def cut(x, start, n):
        out = np.zeros(n)
        a, b = max(0, start), min(len(x), start + n)
        if b > a:
            out[a - start:b - start] = x[a:b]
        return out

    totals = [sum(lag(x, r)[0] for x in xs if x is not r) for r in xs]
    ref = xs[int(np.argmax(totals))]
    for _ in range(3):
        stack = np.array([cut(x, lag(x, ref)[1], len(ref)) for x in xs])
        stack /= np.linalg.norm(stack, axis=1, keepdims=True) + 1e-12
        ref = stack.mean(axis=0)

    # Keep the stretch where the clips really agree (in 10 ms steps)
    k, step = len(xs), RATE // 100
    shared = (stack.sum(axis=0) ** 2 - (stack ** 2).sum(axis=0)) / (k * (k - 1))
    shared = np.array([shared[i:i + step].sum() for i in range(0, len(ref), step)])
    run = np.cumsum(np.maximum(shared, 0))
    a = int(np.searchsorted(run, 0.02 * run[-1]))
    b = int(np.searchsorted(run, 0.96 * run[-1])) + 1
    stack = stack[:, a * step:b * step]

    fit = []
    for i, (name, _) in enumerate(clips):       # each clip against the others only
        rest = np.delete(stack, i, axis=0).mean(axis=0)
        fit.append((name, float(stack[i] @ rest /
                                (np.linalg.norm(stack[i]) * np.linalg.norm(rest) + 1e-12))))
    return stack.mean(axis=0), fit


class SoundDetector:
    """Finds one exact recording inside live audio."""
    BLOCK = 2048                        # check about 23 times a second

    def __init__(self, pattern, threshold, cooldown):
        self.templates = [("takedown", pattern, None)]
        self.pattern, self.threshold, self.cooldown = pattern, threshold, cooldown
        self.keep = len(pattern) + TAPS - 2
        self.buf = np.zeros(self.keep, np.float32)
        self.seen = 0
        self.last_hit = -1e9
        self.best = 0.0
        self.history = None

    def feed(self, x):
        self.buf = np.concatenate([self.buf, x])
        hits = []
        while len(self.buf) >= self.keep + self.BLOCK:
            part = self.buf[:self.keep + self.BLOCK]
            self.buf = self.buf[self.BLOCK:]
            s = slide(fftconv(part, FIR), self.pattern)
            i = int(np.argmax(s))
            score, now = float(s[i]), (self.seen + i) / RATE
            self.seen += self.BLOCK
            self.best = max(self.best, score)
            if self.history is not None:
                self.history.append((score, now))
            if score >= self.threshold and now - self.last_hit >= self.cooldown:
                self.last_hit = now
                hits.append((now, score, "takedown"))
        return hits


def make_detector(args):
    """Use exact-sound matching if the clips share a recording, else the looser one."""
    clips = load_templates()
    if not clips and SOUND.exists():
        print("Using the built-in takedown sound.")
        return SoundDetector(np.load(SOUND), args.threshold or 0.30,
                             0.7 if args.cooldown is None else args.cooldown)
    if len(clips) >= 3 and not args.separate:
        pattern, fit = learn_sound(clips)
        if np.median([f for _, f in fit]) >= 0.25:
            print(f"Learned the sound from {len(clips)} clips "
                  f"({len(pattern) / RATE:.2f} s). How clearly each clip contains it:")
            for name, f in sorted(fit, key=lambda p: -p[1]):
                print(f"    {f:.2f}  {name}" + ("   <- doesn't contain it, remove it" if f < 0.15 else ""))
            return SoundDetector(pattern, args.threshold or 0.30,
                                 0.7 if args.cooldown is None else args.cooldown)
        print("The clips don't share one exact recording, using looser matching.")
    return Detector(clips, args.threshold or 0.45,
                    2.0 if args.cooldown is None else args.cooldown, args.separate)


# ------------------------------------------------------------ Windows plumbing
SILENT, AUDIBLE = 1e-4, 1e-3


def open_output(pa, pyaudio, info, chunks):
    """Start listening to one output device. Audio arrives in the chunks queue."""
    dev, rate, ch = info["index"], int(info["defaultSampleRate"]), info["maxInputChannels"]
    state = {"tail": np.zeros(0, np.float32), "pos": 0.0}

    def callback(data, frames, when, status):
        x = np.frombuffer(data, np.float32).reshape(-1, ch).sum(axis=1) / min(2, ch)
        if rate != RATE:                # convert to 48 kHz, seamlessly across chunks
            x = np.concatenate([state["tail"], x])
            t = np.arange(state["pos"], len(x) - 1, rate / RATE)
            y = np.interp(t, np.arange(len(x)), x)
            end = t[-1] + rate / RATE if len(t) else state["pos"]
            keep = min(int(end), len(x) - 1)
            state["tail"], state["pos"] = x[keep:], end - keep
            x = y
        chunks.put((dev, x.astype(np.float32)))
        return None, pyaudio.paContinue

    return pa.open(format=pyaudio.paFloat32, channels=ch, rate=rate, input=True,
                   input_device_index=dev, frames_per_buffer=1024,
                   stream_callback=callback)


def audio_loop(detector, events, ring, lock, record=False, device=None):
    """Listen to every output and follow whichever one is making sound."""
    out = None
    try:
        import pyaudiowpatch as pyaudio
        pa = pyaudio.PyAudio()
        infos = {i["index"]: i for i in pa.get_loopback_device_info_generator()}
        if device:
            infos = {k: i for k, i in infos.items() if device.lower() in i["name"].lower()}
        if not infos:
            raise RuntimeError("no matching output device")

        chunks, streams, names = queue.Queue(), {}, {}
        print("Opening outputs:")
        for k, info in infos.items():
            names[k] = info["name"].replace(" [Loopback]", "")
            print(f"    {names[k]} ... ", end="", flush=True)
            try:
                streams[k] = open_output(pa, pyaudio, info, chunks)
                print("ok", flush=True)
            except Exception as e:
                print(f"failed: {e!r}", flush=True)
        if not streams:
            raise RuntimeError("no output device could be opened")

        if record:
            CAPTURES.mkdir(exist_ok=True)
            path = CAPTURES / time.strftime("session_%Y%m%d_%H%M%S.wav")
            out = wave.open(str(path), "wb")
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(RATE)
            print("Recording everything to", path)

        level = dict.fromkeys(streams, 0.0)
        seen = dict.fromkeys(streams, 0.0)
        active, announced = next(iter(streams)), None
        last_sound, warned = time.monotonic(), False
        while True:
            try:
                dev, x = chunks.get(timeout=0.25)
            except queue.Empty:         # Windows sends nothing at all during silence
                dev, x = None, None
            now = time.monotonic()
            if dev is not None:
                level[dev] = max(float(np.abs(x).max(initial=0)), level[dev] * 0.9)
                seen[dev] = now
            for k in level:
                if now - seen[k] > 0.5:
                    level[k] = 0.0
            loudest = max(level, key=level.get)
            if level[active] < SILENT and level[loudest] > AUDIBLE:
                active = loudest
            if level[active] > AUDIBLE:
                last_sound = now
                if warned:
                    events.put("sound_ok")
                    warned = False
                if announced != active:
                    announced = active
                    print("Hearing sound on:", names[active])
            elif now - last_sound > 5 and not warned:
                warned = True
                print("No sound on any output for 5 seconds.")
                events.put("no_sound")
            if dev is None or dev != active or not len(x):
                continue
            if out:                     # the file stays valid if you just close the script
                out.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
                out._file.flush()
            with lock:
                y = x[-len(ring):]
                ring[:-len(y)] = ring[len(y):].copy()
                ring[-len(y):] = y
            for _, score, name in detector.feed(x):
                print(f"Takedown  score {score:.2f}  ({name})")
                events.put("add")
    except Exception as e:
        print(f"Audio stopped: {e!r}")
        events.put("audio_error")


def hotkey_loop(events):
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    keys = {1: (0x75, "sub"), 2: (0x76, "add"), 3: (0x77, "reset"), 4: (0x78, "capture")}
    for i, (vk, _) in keys.items():
        if not user32.RegisterHotKey(None, i, 0x4000, vk):
            print(f"F{vk - 0x6F} is already used by another program")
    msg = wintypes.MSG()
    while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        if msg.message == 0x0312:
            events.put(keys[msg.wParam][1])


def game_is_active(user32):
    """True if the window you're using is the game. Only reads its title and type."""
    import ctypes
    hwnd = user32.GetForegroundWindow()
    title, kind = ctypes.create_unicode_buffer(256), ctypes.create_unicode_buffer(256)
    user32.GetWindowTextW(hwnd, title, 256)
    user32.GetClassNameW(hwnd, kind, 256)
    return kind.value == GAME_CLASS and GAME_TITLE in title.value.lower()


def run(args):
    import ctypes
    import tkinter as tk
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    try:
        total = json.loads(STATE.read_text())["total"]
    except Exception:
        total = 0
    race = 0

    detector = make_detector(args)
    if detector.templates:
        print("Templates:", ", ".join(n for n, _, _ in detector.templates))
    else:
        print("No templates yet. Run with --record, then see the notes "
              "at the top of this script.")

    events, lock = queue.Queue(), threading.Lock()
    ring = np.zeros(RATE * CAPTURE_SECONDS, np.float32)
    threading.Thread(target=audio_loop, args=(detector, events, ring, lock, args.record, args.device), daemon=True).start()
    threading.Thread(target=hotkey_loop, args=(events,), daemon=True).start()

    key = "#010203"                      # this colour is drawn as see-through
    root = tk.Tk()
    root.overrideredirect(True)
    root.configure(bg=key)
    root.attributes("-topmost", True)
    root.attributes("-transparentcolor", key)
    root.geometry(f"+{args.x}+{args.y}")
    big = tk.Label(root, font=("Segoe UI Black", args.size), fg="#ffc93c", bg=key)
    big.pack(anchor="w")
    small = tk.Label(root, font=("Segoe UI Semibold", max(10, args.size // 3)),
                     fg="white", bg=key)
    small.pack(anchor="w")

    # Click-through, never takes focus, hidden from alt-tab
    root.update_idletasks()
    user32 = ctypes.windll.user32
    hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
    style = user32.GetWindowLongW(hwnd, -20)
    user32.SetWindowLongW(hwnd, -20, style | 0x80000 | 0x20 | 0x08000000 | 0x80)

    note = {"text": "" if detector.templates else "no sound taught yet"}
    if args.record:
        note["text"] = "recording"
    usual = note["text"]                 # what to go back to after a message

    def draw():
        big.config(text=f"TAKEDOWNS {race}")
        small.config(text=note.get("sound") or note["text"] or f"total {total}")

    def clear_note():
        note["text"] = usual
        draw()

    def save_total():
        try:
            STATE.write_text(json.dumps({"total": total}))
        except OSError:
            pass                        # folder is read-only: count still works

    def check_hold(started):
        """Runs while F8 is down; clears the total once it's held long enough."""
        nonlocal race, total
        if not user32.GetAsyncKeyState(0x77) & 0x8000:
            return                      # let go early: only the race was reset
        if time.monotonic() - started < HOLD_SECONDS:
            root.after(50, check_hold, started)
            return
        race = total = 0
        save_total()
        print("Race and total reset")
        note["text"] = "total reset"
        root.after(2000, clear_note)
        draw()

    def poll():
        nonlocal race, total
        while not events.empty():
            e = events.get()
            if e == "add":
                race, total = race + 1, total + 1
                big.config(fg="#ff5a36")
                root.after(400, lambda: big.config(fg="#ffc93c"))
            elif e == "sub" and race > 0:
                race, total = race - 1, max(0, total - 1)
            elif e == "reset":
                race = 0
                root.after(50, check_hold, time.monotonic())
            elif e == "capture":
                CAPTURES.mkdir(exist_ok=True)
                path = CAPTURES / time.strftime("capture_%Y%m%d_%H%M%S.wav")
                with lock:
                    clip = ring.copy()
                write_wav(path, clip)
                print("Saved", path)
                note["text"] = "audio saved"
                root.after(2000, clear_note)
            elif e == "no_sound":
                note["sound"] = "NO SOUND HEARD"
            elif e == "sound_ok":
                note["sound"] = ""
            elif e == "audio_error":
                note["sound"] = "audio error: see console"
            save_total()
            draw()
        root.after(50, poll)

    def follow_game():
        """Show the overlay with the game, hide it otherwise. Never takes focus."""
        show = args.always_show or game_is_active(user32)
        if show != bool(user32.IsWindowVisible(hwnd)):
            user32.ShowWindow(hwnd, 8 if show else 0)      # 8: show, don't activate
            if show:
                root.attributes("-topmost", True)
                root.lift()
        root.after(200, follow_game)

    def stay_on_top():
        if user32.IsWindowVisible(hwnd):
            root.attributes("-topmost", True)
            root.lift()
        root.after(2000, stay_on_top)

    draw()
    poll()
    follow_game()
    stay_on_top()
    if not args.always_show:
        print("The counter appears when the game is the active window.")
    print("Running. Close this console or press Ctrl+C here to quit.")
    root.mainloop()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threshold", type=float, help="0 to 1, default 0.30 (0.45 for looser matching)")
    p.add_argument("--cooldown", type=float, help="minimum seconds between counts, default 0.7")
    p.add_argument("--x", type=int, default=40)
    p.add_argument("--y", type=int, default=40)
    p.add_argument("--size", type=int, default=32)
    p.add_argument("--always-show", action="store_true",
                   help="show the counter even when the game isn't active")
    p.add_argument("--record", action="store_true", help="save the whole session to a WAV")
    p.add_argument("--device", help="only listen to outputs whose name contains this")
    p.add_argument("--separate", action="store_true",
                   help="match each clip on its own instead of combining them")
    p.add_argument("--test", metavar="WAV", help="check a recording instead of listening")
    p.add_argument("--save-sound", action="store_true",
                   help="learn from the templates folder and save takedown_sound.npy")
    args = p.parse_args()

    if args.save_sound:
        d = make_detector(args)
        if not isinstance(d, SoundDetector):
            sys.exit("Need at least 3 clips that share the same sound.")
        np.save(HERE / "takedown_sound.npy", d.pattern.astype(np.float32))
        print("Saved takedown_sound.npy. Run build_exe.bat to put it in the .exe.")
        return

    if args.test:
        d = make_detector(args)
        if not d.templates:
            sys.exit("No takedown_sound.npy and no clips in the templates folder.")
        d.history = []
        audio = read_wav(args.test)
        print(f"Recording: {len(audio) / RATE:.0f} s, loudest point {np.abs(audio).max():.3f}")
        hits = d.feed(audio)
        for t, score, name in hits:
            print(f"{t:7.2f}s  score {score:.2f}  {name}")
        print(f"{len(hits)} match(es), best score {d.best:.2f}, threshold {d.threshold}")
        print("\nClosest matches, counted or not (time is where the sound ends):")
        top = []
        for score, t in sorted(d.history, reverse=True):
            if all(abs(t - u) > 1.5 for _, u in top):
                top.append((score, t))
            if len(top) == 12:
                break
        for score, t in top:
            print(f"  {int(t // 60)}:{t % 60:04.1f}  {score:.2f}" + ("  counted" if score >= d.threshold else ""))
    elif sys.platform != "win32":
        sys.exit("Live mode needs Windows. --test works anywhere.")
    elif not importlib.util.find_spec("pyaudiowpatch"):
        sys.exit(f'Audio library missing. Run this, then try again:\n'
                 f'& "{sys.executable}" -m pip install PyAudioWPatch')
    else:
        faulthandler.enable()           # if something crashes hard, say where
        run(args)


if __name__ == "__main__":
    main()
