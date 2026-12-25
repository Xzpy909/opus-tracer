#!/usr/bin/env python3
"""Searches for encoder constants that sound better at the same size.

Minimizes Zimtohrli distance with CMA-ES at equal total bytes, starting from
the constants that the encoder has now. ViSQOL and the held-out files are left
for `measure.py`, which should decide whether a result is worth keeping.

    cargo build --release --example round_trip
    pip install numpy soundfile zimtohrli cma
    tools/tune.py music/tuning --group trim boost --sweep --out effects.json
    tools/tune.py music/tuning --group trim --out trim.json
    tools/measure.py music/heldout --tuning trim.json
"""

import argparse
import json
import math
import subprocess
import time

import cma

from measure import ENCODER, Bench, find_files, parse_settings

# Size of a sensible first step for each constant.
STEPS = {
    "vbr_activity": 0.1,
    "vbr_stereo_max": 0.15,
    "vbr_stereo_offset": 0.1,
    "vbr_transient_gain": 0.3,
    "vbr_transient_offset": 0.05,
    "vbr_tonal_gain": 0.4,
    "vbr_tonal_floor": 0.05,
    "vbr_tonal_offset": 0.05,
    "vbr_pitch_change": 0.3,
    "boost_rise": 0.4,
    "boost_fall": 0.5,
    "boost_median": 0.3,
    "boost_cross": 1.0,
    "boost_low": 0.5,
    "boost_mid": 0.3,
    "boost_high": 0.2,
    "boost_leak": 0.4,
    "boost_max": 1.0,
    "trim_low_rate": 0.5,
    "trim_high_rate": 0.5,
    "trim_stereo": 0.25,
    "trim_slope_offset": 0.5,
    "trim_slope": 1.5,
    "trim_slope_max": 0.5,
    "trim_transient": 0.7,
    "trim_tonal": 0.7,
    "trim_tonal_offset": 0.05,
    "tf_bias": 0.02,
    "tf_center": 0.2,
    "tf_change": 30,
    "tf_change_low": 8000,
    "vbr_temporal": 0.000002,
    "vbr_boost_offset": 6,
    "intensity_rate": 0.25,
    "dual_stereo": 0.04,
    "skip_start": 2,
    "skip_hold": 2,
    "spread_offset": 40,
    "energy_hold": 0.15,
    "transient_threshold": 40,
    "transient_forward": 0.015,
    "transient_backward": 0.03,
    "transient_floor": 6,
    "transient_jump": 0.2,
    "mask_up": 0.5,
    "mask_down": 0.5,
    "mask_range": 2,
}
MAY_BE_NEGATIVE = {"trim_slope_offset", "trim_tonal_offset", "vbr_stereo_offset", "boost_median", "spread_offset"}
# The more a term matters, the higher its weight.
WEIGHTS = {"zimtohrli": 1.0, "zimtohrli_worst": 0.3, "mid_side": 0.3}


class Objective:
    """Mean log ratio of the distances to those of the constants in use."""

    def __init__(self, bench, rates, fixed):
        self.bench = bench
        self.fixed = fixed
        self.rates = {}
        for rate in rates:
            base = bench.score(rate, {})
            more = bench.score(rate * 1.03, {})
            # How fast each distance falls with the size, to make up for what
            # is left of a difference in size.
            grow = math.log(more["bytes"] / base["bytes"])
            slopes = {k: math.log(more[k] / base[k]) / grow for k in WEIGHTS}
            self.rates[rate] = {"base": base, "slopes": slopes, "nominal": rate}

    def __call__(self, tuning):
        tuning = {**self.fixed, **tuning}
        total = 0.0
        for state in self.rates.values():
            base = state["base"]
            new = self.bench.score(state["nominal"], tuning)
            excess = math.log(new["bytes"] / base["bytes"])
            if abs(excess) > 0.005:
                guess = state["nominal"] / math.exp(excess)
                state["nominal"] = self.bench.match(base["bytes"], guess, tuning, 0.003)
                new = self.bench.score(state["nominal"], tuning)
                excess = math.log(new["bytes"] / base["bytes"])
            for name, weight in WEIGHTS.items():
                ratio = math.log(new[name] / base[name]) - state["slopes"][name] * excess
                total += weight * ratio
        return total / len(self.rates) / sum(WEIGHTS.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--group", nargs="+", required=True, help="prefixes of constants to change")
    parser.add_argument("--rates", nargs="+", type=float, default=[64, 96, 128], help="in kb/s")
    parser.add_argument("--control", default="vbr", choices=["vbr", "cvbr", "cbr"])
    parser.add_argument("--start", help="JSON file with constants to start from")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sweep", action="store_true", help="only try each constant on its own")
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--step", type=float, default=0.7, help="first step, relative to STEPS")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    listing = subprocess.run([str(ENCODER), "--list"], check=True, capture_output=True, text=True)
    now = {n: float(v) for n, v in (line.split() for line in listing.stdout.splitlines())}
    fixed = parse_settings([], args.start)
    names = [n for n in now if n in STEPS and any(n.startswith(g) for g in args.group)]
    if not names:
        parser.error("no such constants")
    start = [fixed.get(n, now[n]) for n in names]

    def tuning_of(x):
        out = {}
        for name, first, v in zip(names, start, x):
            value = first + v * STEPS[name]
            out[name] = float(value if name in MAY_BE_NEGATIVE else max(value, 0.0))
        return out

    bench = Bench(find_files(args.folders), args.control)
    objective = Objective(bench, [r * 1000 for r in args.rates], fixed)
    zero = [0.0] * len(names)
    best = (objective(tuning_of(zero)), tuning_of(zero))
    print(f"{len(bench.files)} files, {len(names)} constants, start {best[0]:+.4%}", flush=True)

    if args.sweep:
        effects = {}
        for i, name in enumerate(names):
            effects[name] = []
            for step in (-1.0, 1.0):
                x = list(zero)
                x[i] = step
                effects[name].append(objective(tuning_of(x)))
            print(f"{name:24} {effects[name][0]:+8.3%} {effects[name][1]:+8.3%}", flush=True)
        with open(args.out, "w") as f:
            json.dump(effects, f, indent=1)
        return

    options = {"seed": args.seed, "verbose": -9, "timeout": args.minutes * 60}
    search = cma.CMAEvolutionStrategy(zero, args.step, options)
    begin = time.time()
    while not search.stop():
        points = search.ask()
        values = [objective(tuning_of(p)) for p in points]
        search.tell(points, values)
        value, point = min(zip(values, points), key=lambda p: p[0])
        if value < best[0]:
            best = (value, tuning_of(point))
            with open(args.out, "w") as f:
                json.dump({**fixed, **best[1]}, f, indent=1)
        print(
            f"{(time.time() - begin) / 60:5.1f} min, {search.countevals:4} tried, "
            f"mean {sum(values) / len(values):+.4%}, best {best[0]:+.4%}",
            flush=True,
        )
    # The centre of the search is often better than any point it tried.
    centre = tuning_of(search.result.xfavorite)
    value = objective(centre)
    if value < best[0]:
        best = (value, centre)
    with open(args.out, "w") as f:
        json.dump({**fixed, **best[1]}, f, indent=1)
    print(f"{best[0]:+.4%} {json.dumps(best[1])}")


if __name__ == "__main__":
    main()
