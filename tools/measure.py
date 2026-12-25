#!/usr/bin/env python3
"""Compares two settings of the encoder with perceptual metrics.

Every WAV file in the given folder is encoded, decoded and compared with the
original. Zimtohrli is the main score (a distance, lower is better) and ViSQOL
in audio mode the second opinion (1 to about 4.7, higher is better).

    cargo build --release --example round_trip
    pip install numpy soundfile zimtohrli visqol-python
    tools/measure.py music/heldout --rates 64 96 128 --set trim_slope=5.5

The candidate's bitrate is adjusted until all files together take as many
bytes as with the constants that the encoder has now, so a setting cannot win
by spending more. Files should be 48 kHz stereo and 8 to 15 s long.
"""

import argparse
import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import zimtohrli

ROOT = Path(__file__).resolve().parent.parent
ENCODER = ROOT / "target/release/examples/round_trip"
RATE = 48000
SEGMENT = 2 * RATE  # Samples in a segment.
SILENT = 1e-3  # Segments that stay below this peak are left out.

_references = {}
_visqol = None


def _reference(path):
    if path not in _references:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        if rate != RATE:
            raise ValueError(f"{path} is not at {RATE} Hz")
        _references[path] = audio
    return _references[path]


def _views(audio):
    """The channels, then mid and side, which show damage to the stereo image."""
    if audio.shape[1] == 1:
        return [audio[:, 0]] * 2
    left, right = audio[:, 0], audio[:, 1]
    return [left, right, (left + right) / 2, (left - right) / 2]


def _job(args):
    """Encodes one file. Returns its bytes and scores."""
    path, bitrate, control, tuning, score, with_visqol, folder = args
    out = os.path.join(folder, f"{os.getpid()}.f32")
    command = [str(ENCODER), path, out, str(int(bitrate)), control]
    command += [f"{name}={float(value)!r}" for name, value in tuning.items()]
    size = int(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    result = {"bytes": size}
    if not score:
        return result

    original = _reference(path)
    decoded = np.fromfile(out, "<f4").reshape(original.shape)
    metric = zimtohrli.Pyohrli()
    result["zimtohrli"], result["mid_side"] = [], []
    for start in range(0, len(original) - SEGMENT + 1, SEGMENT):
        a = original[start : start + SEGMENT]
        b = decoded[start : start + SEGMENT]
        if np.abs(a).max() < SILENT:
            continue
        d = [
            metric.distance(x, y) if np.abs(x).max() >= SILENT else 0.0
            for x, y in zip(_views(a), _views(b))
        ]
        # As Zimtohrli's own tool combines channels.
        result["zimtohrli"].append(float(np.sqrt(np.mean(np.square(d[:2])))))
        result["mid_side"].append(float(np.sqrt(np.mean(np.square(d[2:] or d)))))
    if with_visqol:
        global _visqol
        if _visqol is None:
            from visqol.api import VisqolApi

            _visqol = VisqolApi()
            _visqol.create(mode="audio")
        a, b = (np.asarray(x.mean(axis=1), np.float64) for x in (original, decoded))
        result["visqol"] = float(_visqol.measure_from_arrays(a, b, RATE).moslqo)
    return result


def worst(values, share=0.05):
    """Mean of the largest values."""
    values = np.sort(values)[::-1]
    return float(np.mean(values[: max(1, round(len(values) * share))]))


class Bench:
    """Encodes and scores a set of files, several at once."""

    def __init__(self, files, control="vbr", jobs=None):
        self.files = [str(f) for f in files]
        self.control = control
        self.seconds = sum(sf.info(f).duration for f in self.files)
        self.folder = tempfile.mkdtemp(prefix="opus-tracer-")
        atexit.register(shutil.rmtree, self.folder, ignore_errors=True)
        self.pool = ProcessPoolExecutor(jobs or os.cpu_count())

    def _run(self, bitrate, tuning, score, visqol):
        jobs = [
            (f, bitrate, self.control, tuning, score, visqol, self.folder) for f in self.files
        ]
        return list(self.pool.map(_job, jobs))

    def size(self, bitrate, tuning):
        return sum(r["bytes"] for r in self._run(bitrate, tuning, False, False))

    def match(self, target, bitrate, tuning, tolerance=0.0005):
        """Bitrate at which all files together take `target` bytes."""
        x0, y0 = None, None
        best = None
        x = bitrate
        for _ in range(8):
            y = self.size(x, tuning)
            error = abs(y / target - 1)
            if best is None or error < best[0]:
                best = (error, x)
            if error <= tolerance:
                break
            slope = (y - y0) / (x - x0) if x0 not in (None, x) and y != y0 else y / x
            x0, y0 = x, y
            x = min(max(x + (target - y) / slope, 0.5 * bitrate), 2 * bitrate)
        return best[1]

    def score(self, bitrate, tuning, visqol=False):
        """Scores over the segments of all files, and per file."""
        results = self._run(bitrate, tuning, True, visqol)
        out = {
            "bytes": sum(r["bytes"] for r in results),
            "nominal": bitrate,
            "files": [float(np.mean(r["zimtohrli"] or [0.0])) for r in results],
        }
        out["kbps"] = out["bytes"] * 8 / self.seconds / 1000
        for name in ("zimtohrli", "mid_side"):
            segments = np.concatenate([r[name] for r in results])
            out[name] = float(np.mean(segments))
            out[name + "_worst"] = worst(segments)
        if visqol:
            out["visqol"] = float(np.mean([r["visqol"] for r in results]))
            out["visqol_worst"] = -worst([-r["visqol"] for r in results])
            out["visqol_files"] = [r["visqol"] for r in results]
        return out


def find_files(folders):
    files = [f for folder in folders for f in sorted(Path(folder).rglob("*.wav"))]
    if not files:
        sys.exit("no WAV files found")
    return files


def parse_settings(settings, file):
    tuning = json.loads(Path(file).read_text()) if file else {}
    for setting in settings:
        name, value = setting.split("=")
        tuning[name] = float(value)
    return tuning


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--rates", nargs="+", type=float, default=[64, 96, 128], help="in kb/s")
    parser.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE")
    parser.add_argument("--tuning", help="JSON file with constants, as tune.py writes it")
    parser.add_argument("--control", default="vbr", choices=["vbr", "cvbr", "cbr"])
    parser.add_argument("--no-visqol", action="store_true")
    parser.add_argument("--per-file", action="store_true")
    parser.add_argument("--jobs", type=int)
    args = parser.parse_args()

    tuning = parse_settings(args.set, args.tuning)
    files = find_files(args.folders)
    bench = Bench(files, args.control, args.jobs)
    metrics = [
        ("zimtohrli", "Zimtohrli, mean", 1e6),
        ("zimtohrli_worst", "Zimtohrli, worst 5%", 1e6),
        ("mid_side", "Zimtohrli mid/side, mean", 1e6),
        ("mid_side_worst", "Zimtohrli mid/side, worst 5%", 1e6),
    ]
    if not args.no_visqol:
        metrics += [("visqol", "ViSQOL, mean", 1), ("visqol_worst", "ViSQOL, worst 5% of files", 1)]
    print(f"{len(files)} files, {bench.seconds:.0f} s. Zimtohrli distances are in millionths.")
    for rate in args.rates:
        old = bench.score(rate * 1000, {}, not args.no_visqol)
        print(f"\n{rate:g} kb/s nominal, {old['kbps']:.2f} kb/s in fact")
        if not tuning:
            for name, label, scale in metrics:
                print(f"  {label:30} {old[name] * scale:10.4g}")
            continue
        nominal = bench.match(old["bytes"], rate * 1000, tuning)
        new = bench.score(nominal, tuning, not args.no_visqol)
        print(f"  {'bytes':30} {old['bytes']:10} {new['bytes']:10} {new['bytes'] / old['bytes'] - 1:+9.2%}")
        for name, label, scale in metrics:
            a, b = old[name], new[name]
            print(f"  {label:30} {a * scale:10.4g} {b * scale:10.4g} {b / a - 1:+9.2%}")
        better = sum(b < a for a, b in zip(old["files"], new["files"]))
        print(f"  files that Zimtohrli prefers    {better} of {len(files)}")
        if args.per_file:
            for file, a, b in zip(files, old["files"], new["files"]):
                print(f"    {file.stem[:40]:40} {a * 1e6:8.1f} {b * 1e6:8.1f} {b / max(a, 1e-9) - 1:+9.2%}")


if __name__ == "__main__":
    main()
