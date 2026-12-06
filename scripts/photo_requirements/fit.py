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
Search the default values that agree best with the verdicts of both review
rounds.

Reviewed pictures are not a random sample: each verdict is weighted by the
inverse of the probability that its picture was chosen for review, to
estimate figures over the pictures of the dataset.  Pictures that the current
defaults accept were reviewed only where the first suggested values rejected
them, so no figure covers the others.

The search is cross-validated: the values chosen on four fifths of the
verdicts are measured on the remaining fifth.

Usage:

    python fit.py --first-suggestion name=value [--candidate name=value ...]
"""

import argparse
import collections
import itertools
import json
from pathlib import Path

import numpy

from analyze import CURRENT_DEFAULTS
from analyze import required_mouth_ratio
from evaluate import build_strata
from review import RANDOM_SAMPLE
from review import build_second_round
from review import passes


GRID = {
    'minimum_eyelid_openness_threshold': (0.16, 0.17, 0.18, 0.19, 0.2, 0.21, 0.22),
    'maximum_eyelid_openness_threshold': (0.9888,),
    'maximum_eye_area_difference_ratio': (0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.2, 0.25),
    'maximum_face_perpendicularity_deviation': (0.06, 0.07, 0.08, 0.09, 0.1, 0.11),
    'maximum_face_alignment_deviation': (0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6),
    'maximum_rima_oris_lip_area_ratio': (0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0),
}

# How much worse it is to accept a picture to reject than to reject a picture
# to accept.
COSTS = (1, 2, 4, 8)

FOLDS = 5


def inclusion_probabilities(records: dict, verdicts: dict, first_suggestion: dict) -> dict[int, float]:
    """
    Return, for each reviewed picture, the probability that it was chosen in
    either of the two rounds.
    """
    strata = build_strata(records)
    sizes = collections.Counter(strata.values())
    first = {i for i, v in verdicts.items() if v.get('round', 1) == 1}
    reviewed_per_stratum = collections.Counter(strata[i] for i in first)

    # Size of the population of each sample of the second round, and number of
    # its pictures that were reviewed.
    samples = collections.Counter(v['sample'] for v in verdicts.values() if v.get('round') == 2)
    accepted = [
        r for r in records.values()
        if r['index'] not in first and r['outcome'] != 'accepted' and passes(r, first_suggestion)
    ]
    # Each sample drawn without a size limit lists all its pictures at risk.
    everything = build_second_round(records, first_suggestion, first, unlimited=True)
    populations = collections.defaultdict(set)
    for index, name in everything:
        populations[name].add(index)

    probabilities = {}
    for index in verdicts:
        missed = 1.0
        if index in strata:
            stratum = strata[index]
            missed *= 1 - reviewed_per_stratum[stratum] / sizes[stratum]
        if index not in first:
            for name, members in populations.items():
                if index in members:
                    size = len(accepted) if name == RANDOM_SAMPLE else len(members)
                    missed *= 1 - min(1.0, samples[name] / size)
        probabilities[index] = max(1 - missed, 1e-9)
    return probabilities


def acceptance_matrix(records: list[dict], combinations: numpy.ndarray) -> numpy.ndarray:
    """
    Tell, for each combination of values (row) and each picture (column),
    whether the picture is accepted.
    """
    def column(function, missing):
        return numpy.array([
            missing if r['values'] is None or r['values']['mouth_orifice_area'] is None else function(r)
            for r in records
        ])

    def values(name):
        return lambda r: r['values'][name]

    lowest = column(lambda r: min(r['values']['left_openness'], r['values']['right_openness']), -numpy.inf)
    highest = column(lambda r: max(r['values']['left_openness'], r['values']['right_openness']), numpy.inf)
    difference = column(values('eye_area_difference'), numpy.inf)
    perpendicularity = column(values('perpendicularity'), numpy.inf)
    alignment = column(values('alignment'), numpy.inf)
    mouth = column(required_mouth_ratio, numpy.inf)

    c = combinations.T[:, :, None]
    return (
        (lowest >= c[0]) & (highest <= c[1]) & (difference <= c[2])
        & (perpendicularity <= c[3]) & (alignment <= c[4]) & (mouth <= c[5])
    )


def main() -> None:
    results_path = Path(__file__).parent / 'results'
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--results', type=Path, default=results_path / 'measures.jsonl')
    parser.add_argument('--verdicts', type=Path, default=results_path / 'verdicts.jsonl')
    parser.add_argument('--first-suggestion', action='append', default=[], required=True,
                        help="name=value used to run the second round")
    parser.add_argument('--candidate', action='append', default=[], help="name=value of another set to measure")
    arguments = parser.parse_args()

    def parse(items, base):
        thresholds = dict(base)
        for item in items:
            name, value = item.split('=')
            if name not in thresholds:
                parser.error(f"Unknown requirement '{name}'")
            thresholds[name] = float(value)
        return thresholds

    first_suggestion = parse(arguments.first_suggestion, CURRENT_DEFAULTS)

    with arguments.results.open() as file:
        records = {record['index']: record for record in map(json.loads, file)}
    verdicts = {}
    for line in arguments.verdicts.read_text().splitlines():
        entry = json.loads(line)
        verdicts[entry['index']] = entry

    probabilities = inclusion_probabilities(records, verdicts, first_suggestion)
    indices = sorted(i for i, v in verdicts.items() if v['verdict'] != 'skip')
    reviewed = [records[i] for i in indices]
    weights = numpy.array([1 / probabilities[i] for i in indices])
    good = numpy.array([verdicts[i]['verdict'] == 'accept' for i in indices])

    names = list(CURRENT_DEFAULTS)
    combinations = numpy.array(list(itertools.product(*(GRID[name] for name in names))))
    accepted = acceptance_matrix(reviewed, combinations)

    def errors(matrix, subset):
        lost = ((~matrix) * (weights * good * subset)).sum(axis=1)
        admitted = (matrix * (weights * ~good * subset)).sum(axis=1)
        return lost, admitted

    def figures(thresholds):
        row = acceptance_matrix(reviewed, numpy.array([[thresholds[n] for n in names]]))[0]
        total = sum(passes(r, thresholds) for r in records.values())
        return (
            f'accepts {total / len(records):.1%} of the pictures | '
            f'good accepted {(weights * (row & good)).sum() / (weights * good).sum():.1%} | '
            f'bad rejected {(weights * (~row & ~good)).sum() / (weights * ~good).sum():.1%} | '
            f'accepted ones that are bad {(weights * (row & ~good)).sum() / (weights * row).sum():.1%}'
        )

    print(f'{len(indices)} verdicts: {good.sum()} accept, {(~good).sum()} reject\n')
    # Few of the pictures that the current defaults accept have a verdict: no
    # other figure can be given for these defaults.
    print(f'current:          {figures(CURRENT_DEFAULTS).split(" | ")[0]}')
    print(f'first suggestion: {figures(first_suggestion)}')
    if arguments.candidate:
        print(f'candidate:        {figures(parse(arguments.candidate, CURRENT_DEFAULTS))}')

    folds = numpy.random.default_rng(0).permutation(len(indices)) % FOLDS
    for cost in COSTS:
        lost, admitted = errors(accepted, numpy.ones(len(indices), bool))
        score = lost + cost * admitted
        # Among equally good combinations, take the median one: it keeps a
        # margin on both sides.
        best = numpy.flatnonzero(numpy.isclose(score, score.min()))
        chosen = combinations[best[len(best) // 2]]
        print(f'\n--- a bad picture accepted costs {cost} times a good picture rejected')
        for position, name in enumerate(names):
            ties = sorted(set(combinations[best, position]))
            print(f'  {name} = {chosen[position]:g}' + (f'  (equally good: {ties})' if len(ties) > 1 else ''))
        print(f'  {figures(dict(zip(names, chosen)))}')

        held_out_lost = held_out_admitted = 0.0
        for fold in range(FOLDS):
            lost, admitted = errors(accepted, folds != fold)
            score = lost + cost * admitted
            row = accepted[numpy.argmin(score)][None, :]
            fold_lost, fold_admitted = errors(row, folds == fold)
            held_out_lost += fold_lost[0]
            held_out_admitted += fold_admitted[0]
        row = acceptance_matrix(reviewed, numpy.array([[first_suggestion[n] for n in names]]))
        first_lost, first_admitted = errors(row, numpy.ones(len(indices), bool))
        print(
            f'  cross-validated cost: {held_out_lost + cost * held_out_admitted:.0f} '
            f'(first suggestion: {first_lost[0] + cost * first_admitted[0]:.0f})'
        )


if __name__ == '__main__':
    main()
