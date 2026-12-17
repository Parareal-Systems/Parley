"""Audio helpers shared by the server and the Voice Studio (numpy + ffmpeg only)."""
import io
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

STUDIO_SR = 44100  # recordings are kept at this rate; every model resamples for itself


class AudioError(Exception):
    """The audio could not be read or is unusable. The message is shown to the user."""


def clips(*folders):
    """File name -> path of every .wav in the folders. Of two with the same name, the earlier folder's counts."""
    out, names = {}, set()
    for folder in folders:
        for f in sorted(Path(folder).iterdir()) if folder and Path(folder).is_dir() else ():
            if f.is_file() and f.suffix.lower() == ".wav" and f.name.lower() not in names:
                names.add(f.name.lower())
                out[f.name] = f
    return out


def decode(data, sr=STUDIO_SR, highpass=True):
    """Decode anything ffmpeg understands (webm/opus, mp4/aac, wav, ...) to mono float32.

    Goes through a temp file rather than a pipe: mp4 from phones is often not
    readable from a non-seekable input.
    """
    with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as f:
        f.write(data)
        src = f.name
    try:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", src, "-vn", "-ac", "1", "-ar", str(sr)]
        if highpass:
            cmd += ["-af", "highpass=f=70"]  # removes rumble / handling noise below any voice
        cmd += ["-f", "f32le", "pipe:1"]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=120)
        except FileNotFoundError:
            raise AudioError("ffmpeg is not installed") from None
        except subprocess.TimeoutExpired:
            raise AudioError("Decoding the audio took too long") from None
    finally:
        os.unlink(src)
    if proc.returncode != 0 or not proc.stdout:
        detail = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise AudioError("Could not read that audio" + (f" ({detail[-1]})" if detail else ""))
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def wav_bytes(x, sr):
    """Mono float array -> 16-bit PCM WAV file contents."""
    pcm = (np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


# RIFF INFO tags written into every spoken line (readable by ffprobe, most audio tools,
# and audio.read_metadata()): the source text as the title, the spoken text as the subject,
# the voice as the artist, and everything as JSON in the comment.
INFO_TAGS = {"INAM": "source_text", "ISBJ": "spoken_text", "IART": "voice", "ISFT": "software", "ICRD": "created"}


def with_metadata(data, meta):
    """WAV contents with a LIST/INFO chunk holding `meta` (any earlier LIST/INFO replaced).

    `meta` keys: source_text, spoken_text, voice, model, language, ... ; strings in UTF-8.
    """
    import json
    import struct

    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return data
    chunks, pos = [], 12
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if not (cid == b"LIST" and body[:4] == b"INFO"):
            chunks.append((cid, body))
        pos += 8 + size + (size & 1)
    info = b"INFO"
    fields = dict((tag, str(meta.get(key, "") or "")) for tag, key in INFO_TAGS.items())
    fields["ICMT"] = json.dumps({k: v for k, v in meta.items() if v not in (None, "")}, ensure_ascii=False)
    for tag, value in fields.items():
        if not value:
            continue
        raw = value.encode("utf-8") + b"\0"
        info += tag.encode("ascii") + struct.pack("<I", len(raw)) + raw + (b"\0" if len(raw) & 1 else b"")
    chunks.append((b"LIST", info))
    out = b"".join(cid + struct.pack("<I", len(body)) + body + (b"\0" if len(body) & 1 else b"") for cid, body in chunks)
    return b"RIFF" + struct.pack("<I", 4 + len(out)) + b"WAVE" + out


def read_metadata(data):
    """The INFO tags of a WAV as a dict (ICMT's JSON merged in), or {}."""
    import json
    import struct

    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return {}
    pos, out = 12, {}
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"LIST" and body[:4] == b"INFO":
            p = 4
            while p + 8 <= len(body):
                tag, n = body[p:p + 4].decode("ascii", "replace"), struct.unpack("<I", body[p + 4:p + 8])[0]
                value = body[p + 8:p + 8 + n].rstrip(b"\0").decode("utf-8", "replace")
                if tag == "ICMT":
                    try:
                        out.update(json.loads(value))
                        continue
                    finally:
                        p += 8 + n + (n & 1)
                out[INFO_TAGS.get(tag, tag)] = value
                p += 8 + n + (n & 1)
        pos += 8 + size + (size & 1)
    return out


def write_wav(path, x, sr):
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(wav_bytes(x, sr))
    os.replace(tmp, path)


def read_wav(path):
    """Read a 16-bit mono WAV written by write_wav() / wav_bytes() (a path or a file object)."""
    with wave.open(path if hasattr(path, "read") else str(path), "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32767.0
    return x, sr


def _db(v):
    return 20.0 * np.log10(np.maximum(v, 1e-9))


def _frame_db(x, sr):
    """Loudness of consecutive 20 ms frames -> (dB per frame, frame length in samples)."""
    frame = int(0.02 * sr)
    n = len(x) // frame
    if n == 0:
        return np.zeros(0, dtype=np.float32), frame
    return _db(np.sqrt(np.mean(x[:n * frame].reshape(n, frame) ** 2, axis=1))), frame


def split_speech(x, sr, max_seconds=10.0, min_seconds=1.0):
    """Cut a long recording into clips of at most `max_seconds`, at its pauses.

    Returns [(start, end), ...] in samples. Long pauses always separate clips;
    anything still too long is cut at its longest remaining pause (usually the
    end of a sentence), or, when someone talks without a break, at the quietest
    moment near the middle.
    """
    db, frame = _frame_db(x, sr)
    if len(db) < 25:
        return []
    speech_db = float(np.percentile(db, 90))
    if speech_db < -60:
        return []
    threshold = max(float(np.percentile(db, 8)) + 8.0, speech_db - 32.0)
    active = db > threshold

    # runs of speech, ignoring pauses shorter than 0.3 s (the gaps inside words)
    per_second = sr / frame
    min_gap = int(0.3 * per_second)
    regions = []
    for i in np.flatnonzero(active):
        if regions and i - regions[-1][1] <= min_gap:
            regions[-1][1] = i + 1
        else:
            regions.append([int(i), int(i) + 1])
    regions = [r for r in regions if r[1] - r[0] >= 5]  # shorter than 100 ms: a click
    if not regions:
        return []

    limit = int(max_seconds * per_second)

    def pack(group):
        start, end = group[0][0], group[-1][1]
        if end - start <= limit:
            return [(start, end)]
        if len(group) == 1:
            # no pause to cut at: use the quietest 100 ms in the middle 60%
            lo, hi = start + int(0.2 * (end - start)), end - int(0.2 * (end - start))
            smooth = np.convolve(db[lo:hi], np.ones(5) / 5, mode="same")
            cut = lo + int(np.argmin(smooth))
            return pack([[start, cut]]) + pack([[cut, end]])
        middle = (start + end) / 2
        gaps = [(group[k + 1][0] - group[k][1], -abs((group[k][1] + group[k + 1][0]) / 2 - middle), k) for k in range(len(group) - 1)]
        k = max(gaps)[2]
        return pack(group[:k + 1]) + pack(group[k + 1:])

    # a pause of a second or more always ends a clip
    clips, group = [], [regions[0]]
    for region in regions[1:]:
        if region[0] - group[-1][1] >= per_second:
            clips += pack(group)
            group = []
        group.append(region)
    clips += pack(group)

    pad = int(0.2 * per_second)
    out = []
    for k, (start, end) in enumerate(clips):
        if end - start < min_seconds * per_second:
            continue
        # keep a little room around the speech, without reaching into the neighbours
        a = max(start - pad, (clips[k - 1][1] + start) // 2 if k else 0)
        b = min(end + pad, (end + clips[k + 1][0]) // 2 if k + 1 < len(clips) else len(db))
        out.append((a * frame, b * frame))
    return out


def clean_take(x, sr, taps=True):
    """Trim, level and grade one recorded line.

    Returns (audio, stats). stats has duration / speech_db / snr_db and a list of
    `issues` (short machine-readable codes) describing anything wrong with the take.
    Raises AudioError when there is no usable speech at all.
    """
    # The tap that stops the recording lands in the last ~100 ms; the one that starts
    # it sometimes makes the first few ms. Drop both before measuring anything.
    # (taps=False for audio that was not recorded with the studio's button.)
    head, tail = int(0.03 * sr), int(0.12 * sr)
    if taps and len(x) > head + tail + sr // 2:
        x = x[head:len(x) - tail]

    frame = int(0.02 * sr)
    n = len(x) // frame
    if n < 10:
        raise AudioError("That was too short - hold the button for the whole sentence")
    rms = np.sqrt(np.mean(x[:n * frame].reshape(n, frame) ** 2, axis=1))
    db = _db(rms)
    speech_db = float(np.percentile(db, 90))
    noise_db = float(np.percentile(db, 8))
    if speech_db < -60:
        raise AudioError("No sound was captured - check the microphone")

    # Speech = frames well above the noise floor; a run of 5 (100 ms) marks a real
    # start/end so a lone click or pop is not mistaken for the voice.
    threshold = max(noise_db + 8.0, speech_db - 32.0)
    active = db > threshold
    run = 5
    if n >= run:
        runs = np.convolve(active.astype(np.int32), np.ones(run, dtype=np.int32), mode="valid") == run
        starts = np.flatnonzero(runs)
    else:
        starts = np.array([], dtype=np.int64)
    if len(starts) == 0:
        raise AudioError("Could not hear any speech - try again a little closer to the microphone")
    first, last = int(starts[0]), int(starts[-1]) + run  # frame range holding speech
    pad = int(0.15 * sr)
    a, b = max(0, first * frame - pad), min(len(x), last * frame + pad)
    raw_clip = float(np.mean(np.abs(x[a:b]) >= 0.985))
    y = x[a:b].copy()

    voiced = db[first:last][active[first:last]]
    level_db = float(np.mean(voiced)) if len(voiced) else speech_db
    speech_seconds = (last - first) * frame / sr

    # Level every take to the same loudness so the model does not learn volume jumps.
    gain_db = min(-23.0 - level_db, 30.0)
    peak = float(np.max(np.abs(y))) or 1e-9
    gain = min(10.0 ** (gain_db / 20.0), 0.9 / peak)
    y *= gain
    fade = min(int(0.01 * sr), len(y) // 2)
    if fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]

    issues = []
    if speech_seconds < 0.8:
        raise AudioError("That was too short - read the whole sentence")
    if raw_clip > 0.002:
        issues.append("clipped")
    if level_db < -45.0:
        issues.append("quiet")
    snr = level_db - noise_db
    # Only meaningful when the take has some silence in it to measure the floor from.
    if snr < 15.0 and (a > 0 or b < len(x)):
        issues.append("noisy")
    stats = {
        "duration": round(len(y) / sr, 2),
        "speech_db": round(level_db, 1),
        "snr_db": round(snr, 1),
        "issues": issues,
    }
    return y, stats


def ffmpeg_filter(x, sr, chain):
    """Run mono float audio through an ffmpeg audio filter chain; same sample rate out."""
    fmt = ["-f", "f32le", "-ar", str(int(sr)), "-ac", "1"]
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", *fmt, "-i", "pipe:0", "-af", chain, *fmt, "pipe:1"]
    try:
        proc = subprocess.run(cmd, input=np.asarray(x, dtype=np.float32).tobytes(), capture_output=True, timeout=120)
    except FileNotFoundError:
        raise AudioError("ffmpeg is not installed") from None
    if proc.returncode != 0 or not proc.stdout:
        detail = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise AudioError("The voice effect failed" + (f" ({detail[-1]})" if detail else ""))
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()
