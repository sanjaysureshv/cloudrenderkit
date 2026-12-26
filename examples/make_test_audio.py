"""Generate a 3-second, 48 kHz stereo WAV soundtrack (120 BPM beat + chord pad).

Uses Python stdlib only — zero external dependencies. Intentionally mastered
quiet (~-22 dBFS) so CloudRenderKit's FFmpeg two-pass -14 LUFS loudnorm step
produces a clear, measurable loudness boost in ffprobe/logs.

Usage:
    python examples/make_test_audio.py -o quick_smoke_audio.wav
"""

from __future__ import annotations

import argparse
import math
import struct
import wave
from pathlib import Path

SAMPLE_RATE = 48_000
CHANNELS = 2
DURATION_SEC = 3.0
BPM = 120.0
BEAT_SEC = 60.0 / BPM  # 0.5 s = every 15 frames at 30 fps


def generate_wav(
    output_path: Path,
    duration_sec: float = DURATION_SEC,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    total_samples = int(round(duration_sec * sample_rate))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    chord_freqs = (130.81, 155.56, 196.00, 233.08, 293.66)

    frames = bytearray()
    for i in range(total_samples):
        t = i / sample_rate
        beat_phase = t % BEAT_SEC
        beat_index = int(t / BEAT_SEC)

        pad = 0.0
        for idx, freq in enumerate(chord_freqs):
            detune = 1.0 + (idx - 2) * 0.0015
            pad += math.sin(2.0 * math.pi * freq * detune * t)
        pad = (pad / len(chord_freqs)) * 0.10

        kick_env = math.exp(-beat_phase * 22.0)
        kick_freq = 55.0 + 110.0 * math.exp(-beat_phase * 35.0)
        kick = math.sin(2.0 * math.pi * kick_freq * beat_phase) * kick_env * 0.24

        tick = 0.0
        if beat_index % 4 == 0:
            tick_env = math.exp(-beat_phase * 45.0)
            tick = math.sin(2.0 * math.pi * 880.0 * beat_phase) * tick_env * 0.12

        fade_in = min(1.0, t / 0.04)
        fade_out = min(1.0, (duration_sec - t) / 0.08)
        env = fade_in * fade_out

        pan = 0.12 * math.sin(2.0 * math.pi * 0.5 * t)
        left = (pad * (1.0 - pan) + kick + tick) * env
        right = (pad * (1.0 + pan) + kick + tick) * env

        l_pcm = max(-32767, min(32767, int(left * 32767)))
        r_pcm = max(-32767, min(32767, int(right * 32767)))
        frames.extend(struct.pack("<hh", l_pcm, r_pcm))

    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a short stereo test WAV soundtrack.")
    parser.add_argument("-o", "--output", default="quick_smoke_audio.wav")
    parser.add_argument("--duration", type=float, default=DURATION_SEC)
    args = parser.parse_args()
    out = generate_wav(Path(args.output), duration_sec=args.duration)
    print(f"Generated WAV: {out} ({out.stat().st_size:,} bytes, {args.duration:.1f}s @ {SAMPLE_RATE} Hz stereo)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
