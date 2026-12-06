# MIT License
#
# Copyright (C) 2026 The Little Hackers.  All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files (the
# "Software"), to deal in the Software without restriction, including
# without limitation the rights to use, copy, modify, merge, publish,
# distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject to
# the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

"""
Compare candidate default values with the current ones, using the verdicts
recorded with `review.py` as ground truth.

In the first round, only pictures that the current defaults reject are
reviewed, in groups of rejection reasons and ranges of values.  Each of these
verdicts is weighted by the number of pictures it stands for, to estimate
figures over all the rejected pictures of the dataset.

The pictures of the second round are chosen differently: they are reported
apart, sample by sample.  Only its random sample is representative of the
newly accepted pictures.

Usage:

    python evaluate.py --candidate name=value [--candidate name=value ...]
"""

import argparse
import collections
import json
import math
import random
from pathlib import Path

from analyze import CURRENT_DEFAULTS
from analyze import failed_checks
from review import ADJUSTABLE_GROUPS
from review import RANDOM_SAMPLE
from review import VALUE_BINS
from review import passes
from review import reason_group


BOOTSTRAP_ITERATIONS = 2000


def build_strata(records: dict[int, dict]) -> dict[int, tuple[str, int]]:
    """
    Return, for each rejected picture, its group of rejection reasons and its
    range of values within this group.
    """
    groups = collections.defaultdict(list)
    for record in records.values():
        if record['outcome'] != 'accepted':
            groups[reason_group(record)].append(record)

    strata = {}
    for name, members in groups.items():
        if name in ADJUSTABLE_GROUPS:
            members.sort(key=ADJUSTABLE_GROUPS[name])
        for position, record in enumerate(members):
            value_bin = position * VALUE_BINS // len(members) if name in ADJUSTABLE_GROUPS else 0
            strata[record['index']] = (name, value_bin)
    return strata


def estimate(sample: dict, sizes: dict, records: dict, thresholds: dict) -> dict:
    """
    Estimate, over all the pictures that the current defaults reject, how the
    candidate values treat those to accept and those to reject.
    """
    totals = collections.Counter()
    for stratum, verdicts in sample.items():
        weight = sizes[stratum] / len(verdicts)
        for index, verdict in verdicts:
            totals[verdict, passes(records[index], thresholds)] += weight

    def share(part, *whole):
        return part / sum(whole) if sum(whole) else float('nan')

    good_passing, good_failing = totals['accept', True], totals['accept', False]
    bad_passing, bad_failing = totals['reject', True], totals['reject', False]
    return {
        'rejected today that you would accept': share(
            good_passing + good_failing, good_passing + good_failing, bad_passing + bad_failing),
        'good ones now accepted': share(good_passing, good_passing, good_failing),
        'bad ones still rejected': share(bad_failing, bad_passing, bad_failing),
        'newly accepted that you would accept': share(good_passing, good_passing, bad_passing),
    }


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """
    Return the 95% confidence interval of a proportion.
    """
    z = 1.96
    proportion = successes / total
    center = proportion + z * z / (2 * total)
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
    return (center - margin) / (1 + z * z / total), (center + margin) / (1 + z * z / total)


def report_second_round(entries: dict, records: dict, thresholds: dict) -> None:
    samples = collections.defaultdict(collections.Counter)
    for index, entry in entries.items():
        samples[entry['sample']][entry['verdict'], passes(records[index], thresholds)] += 1
    print(f'\nSecond round: {len(entries)} verdicts (unweighted, "pass" with the candidate values)')
    for name, counts in sorted(samples.items()):
        print(
            f'  {name:44s} accept: {counts["accept", True]} pass, {counts["accept", False]} do not'
            f'   reject: {counts["reject", True]} pass, {counts["reject", False]} do not'
        )
    good, bad = samples[RANDOM_SAMPLE]['accept', True], samples[RANDOM_SAMPLE]['reject', True]
    if good + bad:
        low, high = wilson_interval(good, good + bad)
        print(
            f'  Random newly accepted pictures you would accept: {good / (good + bad):.1%} '
            f'of {good + bad} (95% interval {low:.1%} - {high:.1%})'
        )


def main() -> None:
    results_path = Path(__file__).parent / 'results'
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--results', type=Path, default=results_path / 'measures.jsonl')
    parser.add_argument('--verdicts', type=Path, default=results_path / 'verdicts.jsonl')
    parser.add_argument('--candidate', action='append', default=[], help="name=value")
    arguments = parser.parse_args()

    candidate = dict(CURRENT_DEFAULTS)
    for item in arguments.candidate:
        name, value = item.split('=')
        if name not in candidate:
            parser.error(f"Unknown requirement '{name}'")
        candidate[name] = float(value)

    with arguments.results.open() as file:
        records = {record['index']: record for record in map(json.loads, file)}
    verdicts = {}
    for line in arguments.verdicts.read_text().splitlines():
        entry = json.loads(line)
        verdicts[entry['index']] = entry
    all_decided = {index: entry for index, entry in verdicts.items() if entry['verdict'] != 'skip'}
    decided = {index: entry for index, entry in all_decided.items() if entry.get('round', 1) == 1}
    second_round = {index: entry for index, entry in all_decided.items() if entry.get('round', 1) == 2}

    strata = build_strata(records)
    sizes = collections.Counter(strata.values())
    sample = collections.defaultdict(list)
    for index, entry in decided.items():
        sample[strata[index]].append((index, entry['verdict']))
    covered = sum(sizes[stratum] for stratum in sample)

    total = len(records)
    for label, thresholds in (('current', CURRENT_DEFAULTS), ('candidate', candidate)):
        accepted = sum(passes(record, thresholds) for record in records.values())
        print(f'{label}: {accepted} of {total} pictures accepted ({accepted / total:.1%})')
    print(f'\nFirst round: {len(decided)} verdicts, standing for {covered} of {len(strata)} rejected pictures')

    figures = estimate(sample, sizes, records, candidate)
    generator = random.Random(0)
    draws = [
        estimate(
            {stratum: generator.choices(items, k=len(items)) for stratum, items in sample.items()},
            sizes, records, candidate
        )
        for _ in range(BOOTSTRAP_ITERATIONS)
    ]
    for name, value in figures.items():
        values = sorted(draw[name] for draw in draws)
        low, high = values[int(0.025 * len(values))], values[int(0.975 * len(values))]
        print(f'  {name}: {value:.1%} (95% interval {low:.1%} - {high:.1%})')

    print('\nPer group of rejection reasons (verdicts, unweighted)')
    groups = collections.defaultdict(collections.Counter)
    for index, entry in decided.items():
        groups[strata[index][0]][entry['verdict'], passes(records[index], candidate)] += 1
    for name, counts in sorted(groups.items()):
        print(
            f'  {name:32s} accept: {counts["accept", True]}/{counts["accept", True] + counts["accept", False]} pass'
            f'   reject: {counts["reject", False]}/{counts["reject", True] + counts["reject", False]} still rejected'
        )

    report_second_round(second_round, records, candidate)

    for verdict, expected in (('accept', True), ('reject', False)):
        wrong = [
            (index, failed_checks(records[index], candidate) if records[index]['values'] else ['face detection'])
            for index, entry in sorted(all_decided.items())
            if entry['verdict'] == verdict and passes(records[index], candidate) != expected
        ]
        print(f'\nYour "{verdict}" pictures that the candidate values contradict: {len(wrong)}')
        for index, failures in wrong:
            print(f'  {index}.jpg {", ".join(failures)}')


if __name__ == '__main__':
    main()
