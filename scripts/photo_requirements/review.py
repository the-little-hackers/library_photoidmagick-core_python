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
Serve a local web page to review the pictures that the library rejects
(see `measure.py`), and to record whether each of them should be accepted
or rejected.

Pictures are offered in an order that covers all rejection reasons, and,
for each reason, the whole range of the measured value, from just over the
limit to far beyond it.  Stopping at any point therefore leaves a balanced
set of verdicts.

With candidate values, the page runs a second round instead, on the
pictures that these values would treat differently from the current ones,
leaving out those reviewed in the first round.  It alternates a random sample
of the newly accepted pictures with pictures at risk: suspected closed eyes,
values just under a candidate limit, and newly rejected pictures.

Each verdict is appended to a JSON Lines file.  The latest verdict given
for a picture replaces the previous ones.

The server only listens on this computer: the pictures of the dataset
must not be published.

Usage:

    python review.py --dataset ~/Downloads/CelebAMask-HQ [--port 8765]
        [--candidate name=value ...]
"""

import argparse
import datetime
import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path

from analyze import CLOSED_EYE_MAXIMUM_ASPECT
from analyze import CURRENT_DEFAULTS
from analyze import eye_aspects
from analyze import failed_checks
from analyze import logged_reason
from analyze import required_mouth_ratio


VERDICTS = ('accept', 'reject', 'skip')
PROBLEMS = ('head', 'mouth', 'eyes', 'occlusion', 'other')
VALUE_BINS = 5

# Groups of rejection reasons that no threshold can change are offered less
# often than the others.
UNADJUSTABLE_GROUPS_PERIOD = 5

# Number of pictures of each sample of the second round.
RANDOM_SAMPLE_SIZE = 150
RISK_SAMPLE_SIZE = 40
RANDOM_SAMPLE = 'Random newly accepted'


def _lowest_openness(values):
    return min(values['left_openness'], values['right_openness'])


def _highest_openness(values):
    return max(values['left_openness'], values['right_openness'])


# For each group of rejection reasons: the value measured behind it.
ADJUSTABLE_GROUPS = {
    'Head pose: perpendicularity': lambda r: r['values']['perpendicularity'],
    'Head pose: alignment': lambda r: r['values']['alignment'],
    'Mouth open or smiling': lambda r: required_mouth_ratio(r),
    'Eyelid narrowed or closed': lambda r: _lowest_openness(r['values']),
    'Eyelid widely open': lambda r: _highest_openness(r['values']),
    'Eyes unevenly open': lambda r: r['values']['eye_area_difference'],
}


def reason_group(record: dict) -> str:
    reason = logged_reason(record)
    if reason == 'ObliqueFacePoseException: perpendicularity':
        return 'Head pose: perpendicularity'
    if reason == 'ObliqueFacePoseException: alignment':
        return 'Head pose: alignment'
    if reason == 'MouthOpenOrSmilingException: relative area difference':
        return 'Mouth open or smiling'
    if reason.startswith('MouthOpenOrSmilingException'):
        return 'Mouth opening larger than lips'
    if reason.startswith('AbnormalEyelidOpeningStateException'):
        return 'Eyelid widely open' if reason.endswith('widely_open') else 'Eyelid narrowed or closed'
    if reason == 'UnevenlyOpenEyelidException':
        return 'Eyes unevenly open'
    return re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', reason.split(':')[0].removesuffix('Exception'))


def _shuffle_key(index: int | str) -> bytes:
    return hashlib.sha256(f'review-{index}'.encode()).digest()


def _interleave(lists: list[list]) -> list:
    result = []
    for position in range(max(map(len, lists), default=0)):
        result.extend(items[position] for items in lists if position < len(items))
    return result


def build_queue(records: dict[int, dict]) -> list[tuple[int, str]]:
    groups: dict[str, list[dict]] = {}
    for record in records.values():
        if record['outcome'] != 'accepted':
            groups.setdefault(reason_group(record), []).append(record)

    adjustable, unadjustable = [], []
    for name in sorted(groups):
        members = groups[name]
        if name in ADJUSTABLE_GROUPS:
            members.sort(key=ADJUSTABLE_GROUPS[name])
            size = len(members) / VALUE_BINS
            bins = [members[round(i * size):round((i + 1) * size)] for i in range(VALUE_BINS)]
            for items in bins:
                items.sort(key=lambda r: _shuffle_key(r['index']))
            adjustable.append([(r['index'], name) for r in _interleave(bins)])
        else:
            members.sort(key=lambda r: _shuffle_key(r['index']))
            unadjustable.append([(r['index'], name) for r in members])

    main_queue = _interleave(adjustable)
    other_queue = _interleave(unadjustable)
    period = UNADJUSTABLE_GROUPS_PERIOD * max(1, len(adjustable))
    queue = []
    while main_queue or other_queue:
        queue.extend(main_queue[:period])
        main_queue = main_queue[period:]
        queue.extend(other_queue[:len(unadjustable) or 1])
        other_queue = other_queue[len(unadjustable) or 1:]
    return queue


def passes(record: dict, thresholds: dict) -> bool:
    return record['values'] is not None and not failed_checks(record, thresholds)


def build_second_round(
        records: dict[int, dict],
        candidate: dict,
        excluded: set[int],
        unlimited: bool = False
) -> list[tuple[int, str]]:
    """
    Return the pictures of the second round, in the order they are offered.
    With `unlimited`, list instead all the pictures each sample is drawn from.
    """
    def shuffled(members):
        return sorted(members, key=lambda r: _shuffle_key(f"round2-{r['index']}"))

    available = [r for r in records.values() if r['index'] not in excluded]
    accepted = [r for r in available if r['outcome'] != 'accepted' and passes(r, candidate)]
    rejected = [r for r in available if r['outcome'] == 'accepted' and not passes(r, candidate)]

    def near_maximum(name, measure):
        # The upper fifth of the range that the candidate limit newly opens.
        limit, current = candidate[name], CURRENT_DEFAULTS[name]
        low = limit - (limit - current) / 5 if limit > current else limit * 0.8
        return lambda r: low <= measure(r) <= limit

    minimum_openness = candidate['minimum_eyelid_openness_threshold']
    risks = {
        'Suspected closed eyes': lambda r: (
            not r['attributes']['Eyeglasses'] and max(eye_aspects(r)) <= CLOSED_EYE_MAXIMUM_ASPECT
        ),
        'Eyelid openness just over the minimum': lambda r: (
            _lowest_openness(r['values']) < minimum_openness + 0.04
        ),
        'Alignment just under the maximum': near_maximum(
            'maximum_face_alignment_deviation', lambda r: r['values']['alignment']),
        'Perpendicularity just under the maximum': near_maximum(
            'maximum_face_perpendicularity_deviation', lambda r: r['values']['perpendicularity']),
        'Eye area difference just under the maximum': near_maximum(
            'maximum_eye_area_difference_ratio', lambda r: r['values']['eye_area_difference']),
        'Mouth just under the maximum': near_maximum(
            'maximum_rima_oris_lip_area_ratio', required_mouth_ratio),
    }

    # The random sample is drawn first, from all the newly accepted
    # pictures, so that it stays representative of them.
    random_size = None if unlimited else RANDOM_SAMPLE_SIZE
    risk_size = None if unlimited else RISK_SAMPLE_SIZE
    random_sample = shuffled(accepted)[:random_size]
    taken = set() if unlimited else {r['index'] for r in random_sample}
    risk_samples = []
    for name, is_at_risk in risks.items():
        members = shuffled(r for r in accepted if r['index'] not in taken and is_at_risk(r))[:risk_size]
        if not unlimited:
            taken.update(r['index'] for r in members)
        risk_samples.append([(r['index'], name) for r in members])
    risk_samples.append([(r['index'], 'Newly rejected') for r in shuffled(rejected)[:risk_size]])

    return _interleave([
        [(r['index'], RANDOM_SAMPLE) for r in random_sample],
        _interleave(risk_samples),
    ])


def describe_measures(record: dict, candidate: dict | None = None) -> list[dict]:
    values = record['values']
    if values is None:
        return []
    limits = CURRENT_DEFAULTS
    rows = []

    def check(value, minimum_name, maximum_name, thresholds):
        minimum = thresholds.get(minimum_name)
        maximum = thresholds.get(maximum_name)
        parts = ([f'min {minimum}'] if minimum is not None else []) \
            + ([f'max {maximum}'] if maximum is not None else [])
        over = (minimum is not None and value < minimum) or (maximum is not None and value > maximum)
        return ', '.join(parts), over

    def add(name, value, minimum=None, maximum=None):
        if value is None:
            rows.append({'name': name, 'value': '-', 'limit': '-', 'over': False})
            return
        text = 'larger than lips' if value == float('inf') else f'{value:.3f}'
        limit, over = check(value, minimum, maximum, limits)
        row = {'name': name, 'value': text, 'limit': limit, 'over': over}
        if candidate:
            row['suggested'], row['over_suggested'] = check(value, minimum, maximum, candidate)
        rows.append(row)

    add('Face perpendicularity', values['perpendicularity'], maximum='maximum_face_perpendicularity_deviation')
    add('Face alignment', values['alignment'], maximum='maximum_face_alignment_deviation')
    add('Mouth (rima oris ratio needed)',
        None if values['mouth_orifice_area'] is None else max(0.0, required_mouth_ratio(record)),
        maximum='maximum_rima_oris_lip_area_ratio')
    for side in ('left', 'right'):
        add(f'Eyelid openness, {side}', values[f'{side}_openness'],
            minimum='minimum_eyelid_openness_threshold',
            maximum='maximum_eyelid_openness_threshold')
    add('Eye area difference', values['eye_area_difference'], maximum='maximum_eye_area_difference_ratio')
    return rows


class Store:
    def __init__(self, results_path: Path, verdicts_path: Path, candidate: dict | None = None):
        self.candidate = candidate
        self.round = 2 if candidate else 1
        self.__results_path = results_path
        self.__verdicts_path = verdicts_path
        self.__signature = None
        self.__lock = threading.Lock()  # Requests are served concurrently.
        self.records: dict[int, dict] = {}
        self.queue: list[tuple[int, str]] = []
        self.verdicts: dict[int, dict] = {}
        if verdicts_path.exists():
            for line in verdicts_path.read_text().splitlines():
                verdict = json.loads(line)
                self.verdicts[verdict['index']] = verdict

    def refresh(self) -> None:
        """
        Reload the results if they have changed, e.g., while `measure.py` is
        still running.
        """
        with self.__lock:
            status = self.__results_path.stat()
            signature = (status.st_size, status.st_mtime_ns)
            if signature == self.__signature:
                return
            records = {}
            with self.__results_path.open() as file:
                for line in file:
                    if not line.endswith('\n'):
                        break  # A line still being written.
                    record = json.loads(line)
                    records[record['index']] = record
            self.records = records
            if self.candidate:
                reviewed_before = {i for i, v in self.verdicts.items() if v.get('round', 1) != self.round}
                self.queue = build_second_round(records, self.candidate, reviewed_before)
            else:
                self.queue = build_queue(records)
            self.__signature = signature

    def add_verdict(self, index: int, verdict: str, problems: list[str]) -> None:
        record = self.records[index]
        entry = {
            'index': index,
            'verdict': verdict,
            'problems': problems,
            'library_reason': logged_reason(record),
            'round': self.round,
            'sample': dict(self.queue).get(index),
            'reviewed_at': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
        }
        with self.__lock:
            with self.__verdicts_path.open('a') as file:
                file.write(json.dumps(entry) + '\n')
            self.verdicts[index] = entry


def create_handler(store: Store, dataset_path: Path, port: int):
    page_path = Path(__file__).parent / 'review.html'
    allowed_hosts = {f'localhost:{port}', f'127.0.0.1:{port}'}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *arguments):
            pass

        def __send(self, content: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(content)

        def __send_json(self, value, status: int = 200) -> None:
            self.__send(json.dumps(value).encode(), 'application/json', status)

        def do_GET(self):
            if self.headers.get('Host') not in allowed_hosts:
                return self.__send_json({'error': 'forbidden'}, 403)
            if self.path == '/':
                return self.__send(page_path.read_bytes(), 'text/html; charset=utf-8')
            if self.path == '/queue':
                store.refresh()
                return self.__send_json({
                    'round': store.round,
                    'measured': len(store.records),
                    'queue': store.queue,
                    'verdicts': {
                        index: {'verdict': v['verdict'], 'problems': v['problems']}
                        for index, v in store.verdicts.items()
                    },
                })
            if match := re.fullmatch(r'/(item|image)/(\d+)', self.path):
                kind, index = match[1], int(match[2])
                record = store.records.get(index)
                if record is None:
                    return self.__send_json({'error': 'not found'}, 404)
                if kind == 'image':
                    path = dataset_path / 'CelebA-HQ-img' / f'{index}.jpg'
                    return self.__send(path.read_bytes(), 'image/jpeg')
                if not store.candidate:
                    title = reason_group(record)
                elif record['outcome'] == 'accepted':
                    title = 'Newly rejected by the suggested values'
                else:
                    title = 'Newly accepted by the suggested values'
                return self.__send_json({
                    'index': index,
                    'group': title,
                    'message': record['message'] or 'Accepted by the current defaults.',
                    'warnings': record['warnings'],
                    'measures': describe_measures(record, store.candidate),
                    'landmarks': record['landmarks'],
                })
            return self.__send_json({'error': 'not found'}, 404)

        def do_POST(self):
            # Requiring the JSON content type prevents a page of another
            # origin from posting verdicts.
            if (
                self.headers.get('Host') not in allowed_hosts
                or self.headers.get('Content-Type') != 'application/json'
                or self.path != '/verdict'
            ):
                return self.__send_json({'error': 'forbidden'}, 403)
            try:
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                index, verdict, problems = body['index'], body['verdict'], body['problems']
                if verdict not in VERDICTS or not set(problems) <= set(PROBLEMS) or index not in store.records:
                    raise ValueError('Invalid verdict')
            except (KeyError, TypeError, ValueError) as error:
                return self.__send_json({'error': str(error)}, 400)
            store.add_verdict(index, verdict, problems)
            return self.__send_json({'saved': True})

    return Handler


def main() -> None:
    results_path = Path(__file__).parent / 'results'
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--results', type=Path, default=results_path / 'measures.jsonl')
    parser.add_argument('--verdicts', type=Path, default=results_path / 'verdicts.jsonl')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--candidate', action='append', default=[], help="name=value: run the second round")
    arguments = parser.parse_args()

    candidate = None
    if arguments.candidate:
        candidate = dict(CURRENT_DEFAULTS)
        for item in arguments.candidate:
            name, value = item.split('=')
            if name not in candidate:
                parser.error(f"Unknown requirement '{name}'")
            candidate[name] = float(value)

    store = Store(arguments.results, arguments.verdicts, candidate)
    store.refresh()
    handler = create_handler(store, arguments.dataset.expanduser().resolve(), arguments.port)
    server = ThreadingHTTPServer(('127.0.0.1', arguments.port), handler)
    print(f"Review page: http://localhost:{arguments.port}  (verdicts saved in {arguments.verdicts})", flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
