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
Analyze the results of `measure.py`: rejection reasons logged by the
library, distributions of the values measured behind each requirement,
comparison with the annotations of the dataset, and rejection rates of
candidate default values.

Usage:

    python analyze.py [--candidate name=value ...]
"""

import argparse
import collections
import json
import re
from pathlib import Path

import numpy

from thelittlehackers.tools.photoidmagick import constants


CURRENT_DEFAULTS = {
    'minimum_eyelid_openness_threshold': constants.DEFAULT_MINIMUM_EYELID_OPENNESS_THRESHOLD,
    'maximum_eyelid_openness_threshold': constants.DEFAULT_MAXIMUM_EYELID_OPENNESS_THRESHOLD,
    'maximum_eye_area_difference_ratio': constants.DEFAULT_MAXIMUM_EYE_AREA_DIFFERENCE_RATIO,
    'maximum_face_perpendicularity_deviation': constants.DEFAULT_MAXIMUM_FACE_PERPENDICULARITY_DEVIATION,
    'maximum_face_alignment_deviation': constants.DEFAULT_MAXIMUM_FACE_ALIGNMENT_DEVIATION,
    'maximum_rima_oris_lip_area_ratio': constants.DEFAULT_MAXIMUM_RIMA_ORIS_LIP_AREA_RATIO,
}

PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)

# Limits used to build the groups of pictures from the dataset annotations.
FRONTAL_MAXIMUM_YAW = 5.0          # degrees
TURNED_MINIMUM_YAW = 20.0          # degrees
CLOSED_MOUTH_MAXIMUM_RATIO = 0.02  # mouth mask area / lips mask area
OPEN_MOUTH_MINIMUM_RATIO = 0.30
OPEN_EYE_MINIMUM_ASPECT = 0.28     # height / width of the eye mask
CLOSED_EYE_MAXIMUM_ASPECT = 0.18


def mouth_ratio(record: dict) -> float | None:
    masks = record['masks']
    lips = sum(masks[part]['area'] for part in ('u_lip', 'l_lip') if masks[part])
    if not lips:
        return None
    return (masks['mouth']['area'] if masks['mouth'] else 0) / lips


def eye_aspects(record: dict) -> tuple[float, float]:
    """
    Return the height / width ratio of each eye mask, `0` for a missing one.
    """
    return tuple(
        mask['height'] / mask['width'] if (mask := record['masks'][part]) else 0.0
        for part in ('l_eye', 'r_eye')
    )


def eye_mask_area_difference(record: dict) -> float | None:
    left, right = record['masks']['l_eye'], record['masks']['r_eye']
    if not left or not right:
        return None
    return abs(left['area'] - right['area']) / (left['area'] + right['area']) * 2


def required_mouth_ratio(record: dict) -> float:
    """
    Return the smallest value of `maximum_rima_oris_lip_area_ratio` that
    accepts the picture (infinite if no value can accept it).
    """
    values = record['values']
    if values['mouth_orifice_area'] > values['mouth_lips_area']:
        return float('inf')
    return 1 - values['mouth_relative_difference']


def failed_checks(record: dict, thresholds: dict) -> list[str]:
    """
    Return the requirements a picture doesn't meet, in the order the library
    checks them.  Every requirement is evaluated, while the library stops at
    the first one.
    """
    values = record['values']
    failures = []

    if values['perpendicularity'] is None:
        failures.append('unprocessable (pose)')
    elif values['perpendicularity'] > thresholds['maximum_face_perpendicularity_deviation']:
        failures.append('perpendicularity')

    if values['alignment'] is None:
        failures.append('unprocessable (pose)')
    elif values['alignment'] > thresholds['maximum_face_alignment_deviation']:
        failures.append('alignment')

    if values['mouth_orifice_area'] is None:
        failures.append('unprocessable (mouth)')
    elif (
        values['mouth_orifice_area'] > values['mouth_lips_area']
        or values['mouth_relative_difference'] < 1 - thresholds['maximum_rima_oris_lip_area_ratio']
    ):
        failures.append('mouth')

    for side in ('left', 'right'):
        openness = values[f'{side}_openness']
        if openness is None:
            failures.append(f'unprocessable ({side} eyelid)')
        elif openness < thresholds['minimum_eyelid_openness_threshold']:
            failures.append(f'{side} eyelid narrowed or closed')
        elif openness > thresholds['maximum_eyelid_openness_threshold']:
            failures.append(f'{side} eyelid widely open')

    if values['eye_area_difference'] is None:
        failures.append('unprocessable (eye area)')
    elif values['eye_area_difference'] > thresholds['maximum_eye_area_difference_ratio']:
        failures.append('eye area difference')

    return failures


def logged_reason(record: dict) -> str:
    """
    Summarize the reason the library gave for rejecting a picture, from the
    exception it raised and the messages it logged.
    """
    outcome = record['outcome']
    text = ' '.join(record['warnings']) + ' ' + (record['message'] or '')
    if outcome == 'accepted':
        return 'accepted'
    if outcome == 'ObliqueFacePoseException':
        return f"{outcome}: {'perpendicularity' if 'perpendicularity deviation' in text else 'alignment'}"
    if outcome == 'MouthOpenOrSmilingException':
        return f"{outcome}: {'orifice larger than lips' if 'larger than the' in text else 'relative area difference'}"
    if outcome == 'AbnormalEyelidOpeningStateException':
        match = re.search(r'The (left|right) eyelid is (\w+)', text)
        return f"{outcome}: {match[1]} {match[2]}"
    if outcome == 'UnprocessablePictureException':
        return f"{outcome}: {record['message'].split(': ', 1)[-1]}"
    return outcome


def expected_outcome(record: dict) -> str:
    """
    Predict the outcome of the library from the measured values, to verify
    that they are the values it compares with the thresholds.
    """
    if record['values'] is None:
        return record['outcome'] if record['outcome'] in (
            'NoFaceDetectedException', 'MultipleFacesDetectedException', 'UnreadablePictureException'
        ) else 'unknown'
    failures = failed_checks(record, CURRENT_DEFAULTS)
    if not failures:
        # The values computed after the requirements may still fail.
        return 'accepted'
    first = failures[0]
    if first.startswith('unprocessable'):
        return 'UnprocessablePictureException'
    if first in ('perpendicularity', 'alignment'):
        return f'ObliqueFacePoseException: {first}'
    if first == 'mouth':
        return 'MouthOpenOrSmilingException'
    if first == 'eye area difference':
        return 'UnevenlyOpenEyelidException'
    side, _, state = first.split(' ', 2)
    state = 'widely_open' if state == 'widely open' else 'narrowed_or_closed'
    return f'AbnormalEyelidOpeningStateException: {side} {state}'


def table(header: list[str], rows: list[list]) -> str:
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(' --- ' for _ in header) + '|']
    lines += ['| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows]
    return '\n'.join(lines)


def percent(count: int, total: int) -> str:
    return f'{count / total:.1%}' if total else '-'


def percentile_row(name: str, values: list) -> list:
    array = numpy.array([value for value in values if value is not None and numpy.isfinite(value)])
    if not len(array):
        return [name, 0] + ['-'] * len(PERCENTILES)
    return [name, len(array)] + [f'{value:.3f}' for value in numpy.percentile(array, PERCENTILES)]


def area_under_curve(negatives: list, positives: list) -> float:
    """
    Probability that a picture of the group to reject has a higher value than
    a picture of the group to accept (0.5: the value tells nothing apart).
    """
    negatives = numpy.sort(numpy.array(negatives, dtype=float))
    positives = numpy.array(positives, dtype=float)
    if not len(negatives) or not len(positives):
        return float('nan')
    lower = numpy.searchsorted(negatives, positives, side='left')
    upper = numpy.searchsorted(negatives, positives, side='right')
    return float((lower + upper).sum() / 2 / len(negatives) / len(positives))


def build_groups(records: list[dict]) -> dict[str, list[dict]]:
    def yaw(record):
        return abs(record['pose']['yaw'])

    def attribute(record, name):
        return record['attributes'][name]

    frontal = [r for r in records if yaw(r) <= FRONTAL_MAXIMUM_YAW]
    closed_mouth = [
        r for r in records
        if not attribute(r, 'Mouth_Slightly_Open')
        and (ratio := mouth_ratio(r)) is not None and ratio <= CLOSED_MOUTH_MAXIMUM_RATIO
    ]
    open_eyes = [
        r for r in records
        if not attribute(r, 'Narrow_Eyes') and not attribute(r, 'Eyeglasses')
        and min(eye_aspects(r)) >= OPEN_EYE_MINIMUM_ASPECT
    ]
    good = (
        {r['index'] for r in frontal}
        & {r['index'] for r in closed_mouth}
        & {r['index'] for r in open_eyes}
    )
    return {
        'all': records,
        'frontal': frontal,
        'turned': [r for r in records if yaw(r) >= TURNED_MINIMUM_YAW],
        'good (frontal, mouth closed, eyes open)': [r for r in records if r['index'] in good],
        'mouth closed': closed_mouth,
        'mouth closed, smiling': [r for r in closed_mouth if attribute(r, 'Smiling')],
        'mouth open': [
            r for r in records
            if attribute(r, 'Mouth_Slightly_Open')
            and (ratio := mouth_ratio(r)) is not None and ratio >= OPEN_MOUTH_MINIMUM_RATIO
        ],
        'eyes open': open_eyes,
        'eyeglasses': [r for r in records if attribute(r, 'Eyeglasses')],
        'narrow eyes': [r for r in records if attribute(r, 'Narrow_Eyes')],
        'eyes closed (masks)': [
            r for r in records
            if not attribute(r, 'Eyeglasses') and max(eye_aspects(r)) <= CLOSED_EYE_MAXIMUM_ASPECT
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--results', type=Path, default=Path(__file__).parent / 'results' / 'measures.jsonl')
    parser.add_argument('--candidate', action='append', default=[], help="name=value")
    arguments = parser.parse_args()

    candidate = dict(CURRENT_DEFAULTS)
    for item in arguments.candidate:
        name, value = item.split('=')
        if name not in candidate:
            parser.error(f"Unknown requirement '{name}'")
        candidate[name] = float(value)

    with arguments.results.open() as file:
        records = sorted((json.loads(line) for line in file), key=lambda r: r['index'])
    total = len(records)
    detected = [r for r in records if r['values'] is not None]
    output = [f'# Photo requirements on CelebAMask-HQ ({total} pictures)']

    output.append('\n## Rejection reasons logged by the library (current defaults, first failure only)\n')
    reasons = collections.Counter(logged_reason(r) for r in records)
    output.append(table(
        ['reason', 'pictures', 'share'],
        [[reason, count, percent(count, total)] for reason, count in reasons.most_common()]
    ))

    mismatches = [
        r['index'] for r in records
        if not logged_reason(r).startswith(expected_outcome(r))
        and not (r['values'] is not None and r['outcome'] == 'UnprocessablePictureException')
    ]
    output.append(
        f'\nOutcomes that the measured values do not reproduce: {len(mismatches)} {mismatches[:20]}'
    )

    output.append(f'\n## Each requirement evaluated alone ({len(detected)} pictures with one face)\n')
    groups = build_groups(detected)
    checks = [
        'perpendicularity', 'alignment', 'mouth',
        'left eyelid narrowed or closed', 'right eyelid narrowed or closed',
        'left eyelid widely open', 'right eyelid widely open', 'eye area difference'
    ]
    failures = {r['index']: failed_checks(r, CURRENT_DEFAULTS) for r in detected}

    def share_of_each_group(condition):
        return [percent(sum(condition(r) for r in group), len(group)) for group in groups.values()]

    output.append(table(
        ['requirement not met'] + [f'{name} ({len(group)})' for name, group in groups.items()],
        [
            [check] + share_of_each_group(lambda r: check in failures[r['index']])
            for check in checks
        ] + [
            ['**any**'] + share_of_each_group(lambda r: bool(failures[r['index']]))
        ]
    ))

    output.append('\n## Distributions of the measured values\n')
    measures = {
        'perpendicularity': lambda r: r['values']['perpendicularity'],
        'alignment': lambda r: r['values']['alignment'],
        'required rima oris / lip ratio': required_mouth_ratio,
        'eyelid openness, lowest eye': lambda r: min(r['values']['left_openness'], r['values']['right_openness']),
        'eyelid openness, highest eye': lambda r: max(r['values']['left_openness'], r['values']['right_openness']),
        'eye area difference': lambda r: r['values']['eye_area_difference'],
    }
    measured = [
        r for r in detected
        if all(r['values'][name] is not None for name in (
            'perpendicularity', 'alignment', 'mouth_orifice_area', 'left_openness', 'right_openness',
            'eye_area_difference'
        ))
    ]
    measured_groups = build_groups(measured)
    for name, function in measures.items():
        output.append(f'\n### {name}\n')
        output.append(table(
            ['group', 'pictures'] + [f'p{p}' for p in PERCENTILES],
            [percentile_row(group_name, [function(r) for r in group]) for group_name, group in measured_groups.items()]
        ))

    output.append('\n## How well each value separates pictures to accept from pictures to reject (AUC)\n')
    lowest = measures['eyelid openness, lowest eye']
    highest = measures['eyelid openness, highest eye']

    def capped_mouth(record):
        return min(required_mouth_ratio(record), 10)

    separations = [
        ('perpendicularity', measures['perpendicularity'], 'frontal', 'turned'),
        ('alignment', measures['alignment'], 'frontal', 'turned'),
        ('mouth ratio', capped_mouth, 'mouth closed', 'mouth open'),
        ('eyelid openness (low = closed)', lambda r: -lowest(r), 'eyes open', 'eyes closed (masks)'),
        ('eyelid openness (low = narrow)', lambda r: -lowest(r), 'eyes open', 'narrow eyes'),
        ('eyelid openness (high = wide)', highest, 'eyes open', 'eyes closed (masks)'),
        ('eye area difference', measures['eye area difference'], 'eyes open', 'eyes closed (masks)'),
    ]
    rows = []
    for name, function, accept, reject in separations:
        accepted_values = [function(r) for r in measured_groups[accept]]
        rejected_values = [function(r) for r in measured_groups[reject]]
        rows.append([
            name, f'{accept} ({len(accepted_values)})', f'{reject} ({len(rejected_values)})',
            f'{area_under_curve(accepted_values, rejected_values):.3f}'
        ])
    output.append(table(['value', 'to accept', 'to reject', 'AUC'], rows))

    output.append('\n## Threshold sweeps (share of each group rejected by this requirement alone)\n')
    pose_groups = ('good (frontal, mouth closed, eyes open)', 'frontal', 'all', 'turned')
    sweeps = [
        ('maximum_face_perpendicularity_deviation', (0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.2, 0.25),
         lambda r, t: measures['perpendicularity'](r) > t, pose_groups),
        ('maximum_face_alignment_deviation', (0.1, 0.14, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8),
         lambda r, t: measures['alignment'](r) > t, pose_groups),
        ('maximum_rima_oris_lip_area_ratio', (0.0, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4),
         lambda r, t: required_mouth_ratio(r) > t, ('mouth closed', 'mouth closed, smiling', 'all', 'mouth open')),
        ('minimum_eyelid_openness_threshold', (0.08, 0.12, 0.16, 0.2, 0.24, 0.28, 0.32),
         lambda r, t: lowest(r) < t, ('eyes open', 'eyeglasses', 'narrow eyes', 'eyes closed (masks)')),
        ('maximum_eyelid_openness_threshold', (0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9888),
         lambda r, t: highest(r) > t, ('eyes open', 'eyeglasses', 'all', 'eyes closed (masks)')),
        ('maximum_eye_area_difference_ratio', (0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5),
         lambda r, t: measures['eye area difference'](r) > t, ('eyes open', 'frontal', 'all', 'eyes closed (masks)')),
    ]
    for name, thresholds, rejects, group_names in sweeps:
        output.append(f'\n### {name} (current: {CURRENT_DEFAULTS[name]})\n')
        output.append(table(
            ['threshold'] + list(group_names),
            [
                [threshold] + [
                    percent(sum(rejects(r, threshold) for r in measured_groups[g]), len(measured_groups[g]))
                    for g in group_names
                ]
                for threshold in thresholds
            ]
        ))

    output.append('\n## Pose measures by head yaw (annotation of the dataset)\n')
    bins = (0, 3, 5, 8, 10, 15, 20, 30, 45, 90)

    def share_with_pose_rejected(group, thresholds):
        pose = {'perpendicularity', 'alignment'}
        return percent(sum(bool(pose & set(failed_checks(r, thresholds))) for r in group), len(group))

    rows = []
    for low, high in zip(bins, bins[1:]):
        group = [r for r in measured if low <= abs(r['pose']['yaw']) < high]
        if not group:
            continue
        rows.append([
            f'{low}-{high}°', len(group),
            f"{numpy.median([r['values']['perpendicularity'] for r in group]):.3f}",
            f"{numpy.median([r['values']['alignment'] for r in group]):.3f}",
            share_with_pose_rejected(group, CURRENT_DEFAULTS),
            share_with_pose_rejected(group, candidate),
        ])
    output.append(table(
        ['abs yaw', 'pictures', 'median perpendicularity', 'median alignment',
         'rejected, current', 'rejected, candidate'],
        rows
    ))

    output.append('\n## Current defaults compared with the candidate values\n')
    output.append(table(
        ['requirement', 'current', 'candidate'],
        [[name, CURRENT_DEFAULTS[name], candidate[name]] for name in CURRENT_DEFAULTS]
    ))
    output.append('')
    all_groups = build_groups(records)
    rows = []
    for name, group in all_groups.items():
        rates = []
        for thresholds in (CURRENT_DEFAULTS, candidate):
            rejected = sum(r['values'] is None or bool(failed_checks(r, thresholds)) for r in group)
            rates.append(percent(rejected, len(group)))
        rows.append([name, len(group)] + rates)
    output.append(table(['group', 'pictures', 'rejected, current', 'rejected, candidate'], rows))

    report = '\n'.join(output) + '\n'
    name = 'report.md' if candidate == CURRENT_DEFAULTS else 'report_candidate.md'
    (arguments.results.parent / name).write_text(report)
    print(report)


if __name__ == '__main__':
    main()
