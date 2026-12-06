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
Run every picture of CelebAMask-HQ through `BiometricPassportPhoto` with
the default photo requirements, and record, for each picture:

- the outcome of the library: accepted, or the exception raised, with the
  messages the library logged;
- the value measured behind each requirement, whatever the outcome (the
  library stops at the first requirement that a picture doesn't meet);
- the facial landmarks, so the values can be recomputed without detecting
  the faces again;
- the annotations of the dataset used as ground truth (attributes, head
  pose, and segmentation masks of the eyes, mouth, and lips).

The results are derived from a dataset restricted to non-commercial use:
they must not be committed.

Usage:

    python measure.py --dataset ~/Downloads/CelebAMask-HQ [--limit 200]
"""

import argparse
import copy
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy
from loguru import logger
from PIL import Image

from thelittlehackers.tools.photoidmagick import constants
from thelittlehackers.tools.photoidmagick import exceptions
from thelittlehackers.tools.photoidmagick import utils
from thelittlehackers.tools.photoidmagick.photo import BiometricPassportPhoto


MASK_PARTS = ('l_eye', 'r_eye', 'mouth', 'u_lip', 'l_lip', 'eye_g')
MASK_FOLDER_SIZE = 2000

GROUND_TRUTH_ATTRIBUTES = ('Eyeglasses', 'Mouth_Slightly_Open', 'Narrow_Eyes', 'Smiling')

_log_records: list[tuple[str, str]] = []
_detected_face_features: list[dict] = []
_detect_face_features = utils.detect_face_features


def _record_face_features(image):
    """
    Keep a copy of the landmarks the library detects, so that the faces are
    detected only once per picture.
    """
    face_features = _detect_face_features(image)
    _detected_face_features.append(copy.deepcopy(face_features))
    return face_features


def _set_up_worker() -> None:
    logger.remove()
    logger.add(
        lambda message: _log_records.append(
            (message.record['level'].name, message.record['message'])
        ),
        level='DEBUG'
    )
    utils.detect_face_features = _record_face_features


def _measure_eyelid_openness(eye: list, eyebrow: list) -> float:
    """
    Return the value that `utils.detect_eyelid_opening_state` compares with
    the minimum and maximum eyelid openness thresholds.
    """
    eyebrow_top = min(y for _, y in eyebrow)
    return utils.calculate_relative_difference(
        min(y for _, y in eye) - eyebrow_top,
        max(y for _, y in eye) - eyebrow_top
    )


def measure_face_features(face_features: dict) -> dict:
    """
    Compute the value behind each requirement, in the same way as the
    library does.  A value that cannot be computed is set to `None`.
    """
    feature = constants.FaceFeature
    values = {}
    errors = {}

    def compute(name, function):
        try:
            values[name] = function()
        except (ArithmeticError, KeyError, ValueError) as error:
            values[name] = None
            errors[name] = repr(error)

    jawline = face_features[feature.JAWLINE]
    nose_bridge = face_features[feature.NOSE_BRIDGE]
    (left_x, left_y), (right_x, right_y) = jawline[0], jawline[-1]
    (top_x, top_y), (bottom_x, bottom_y) = nose_bridge[0], nose_bridge[-1]

    def angle():
        return utils.calculate_vectors_angle(
            (right_x - left_x, right_y - left_y),
            (bottom_x - top_x, bottom_y - top_y)
        )

    def alignment():
        x, _ = utils.calculate_lines_intersection_from_points(
            jawline[0], jawline[-1], nose_bridge[0], nose_bridge[-1]
        )
        return utils.calculate_relative_difference(abs(left_x - x), abs(right_x - x))

    compute('face_angle', angle)
    compute('perpendicularity', lambda: utils.calculate_relative_difference(angle(), 90))
    compute('alignment', alignment)

    # `calculate_polygon_area` appends a point to the list it receives:
    # always pass it a copy.
    def mouth_areas():
        upper_lip = list(face_features[feature.TOP_LIP])
        lower_lip = list(face_features[feature.BOTTOM_LIP])
        lines = utils.split_line_by_angle(upper_lip, 90)
        if len(lines) != 2:
            raise ValueError("Undetected top lip curve")
        upper_lip_bottom_line = lines[1]
        lines = utils.split_line_by_angle(lower_lip, 90)
        if len(lines) != 2:
            raise ValueError("Undetected bottom lip curve")
        lower_lip_top_line = lines[1]
        orifice = list(reversed(upper_lip_bottom_line)) + list(reversed(lower_lip_top_line))
        orifice_area = utils.calculate_polygon_area(orifice)
        lips_area = (
            utils.calculate_polygon_area(list(upper_lip))
            + utils.calculate_polygon_area(list(lower_lip))
        )
        return orifice_area, lips_area

    compute('mouth_areas', mouth_areas)
    areas = values.pop('mouth_areas')
    if areas is None:
        values['mouth_orifice_area'] = values['mouth_lips_area'] = None
        values['mouth_relative_difference'] = None
    else:
        values['mouth_orifice_area'], values['mouth_lips_area'] = areas
        values['mouth_relative_difference'] = utils.calculate_relative_difference(areas[1], areas[0])

    compute('left_openness', lambda: _measure_eyelid_openness(
        face_features[feature.LEFT_EYE], face_features[feature.LEFT_EYEBROW]
    ))
    compute('right_openness', lambda: _measure_eyelid_openness(
        face_features[feature.RIGHT_EYE], face_features[feature.RIGHT_EYEBROW]
    ))
    compute('left_eye_area', lambda: utils.calculate_polygon_area(list(face_features[feature.LEFT_EYE])))
    compute('right_eye_area', lambda: utils.calculate_polygon_area(list(face_features[feature.RIGHT_EYE])))
    compute('eye_area_difference', lambda: utils.calculate_relative_difference(
        values['left_eye_area'], values['right_eye_area']
    ) if values['left_eye_area'] is not None and values['right_eye_area'] is not None else None)

    values['errors'] = errors
    return values


def measure_masks(dataset_path: Path, index: int) -> dict:
    """
    Measure the segmentation masks of the eyes, mouth, and lips.  A missing
    mask means that the annotators didn't see this part of the face.
    """
    folder = dataset_path / 'CelebAMask-HQ-mask-anno' / str(index // MASK_FOLDER_SIZE)
    masks = {}
    for part in MASK_PARTS:
        path = folder / f'{index:05d}_{part}.png'
        if not path.exists():
            masks[part] = None
            continue
        pixels = numpy.array(Image.open(path).convert('L')) > 127
        rows, columns = numpy.nonzero(pixels)
        if len(rows) == 0:
            masks[part] = None
            continue
        masks[part] = {
            'area': int(len(rows)),
            'width': int(columns.max() - columns.min() + 1),
            'height': int(rows.max() - rows.min() + 1),
        }
    return masks


def process(task: tuple) -> dict:
    dataset_path, index, annotations = task
    image_path = dataset_path / 'CelebA-HQ-img' / f'{index}.jpg'
    _log_records.clear()
    _detected_face_features.clear()

    record = {'index': index, **annotations}
    try:
        BiometricPassportPhoto.from_file(image_path)
        record.update(outcome='accepted', error_code=None, message=None)
    except exceptions.BiometricPassportPhotoException as error:
        record.update(
            outcome=type(error).__name__,
            error_code=str(getattr(error, 'code', None) or getattr(error, 'error_code', None)),
            message=str(error)
        )
    except Exception as error:  # Report it: the library isn't supposed to raise it.
        record.update(outcome=f'unexpected:{type(error).__name__}', error_code=None, message=repr(error))

    record['warnings'] = [message for level, message in _log_records if level == 'WARNING']
    record['eyelid_logs'] = [
        message for level, message in _log_records
        if level == 'DEBUG' and message.startswith('Eyelid classified')
    ]

    if _detected_face_features:
        face_features = _detected_face_features[0]
        record['landmarks'] = {str(key.value): value for key, value in face_features.items()}
        record['values'] = measure_face_features(face_features)
    else:
        record['landmarks'] = record['values'] = None

    record['masks'] = measure_masks(dataset_path, index)
    return record


def load_annotations(dataset_path: Path) -> dict[int, dict]:
    annotations = {}

    lines = (dataset_path / 'CelebAMask-HQ-attribute-anno.txt').read_text().splitlines()
    names = lines[1].split()
    for line in lines[2:]:
        fields = line.split()
        flags = dict(zip(names, (value == '1' for value in fields[1:])))
        annotations[int(Path(fields[0]).stem)] = {
            'attributes': {name: flags[name] for name in GROUND_TRUTH_ATTRIBUTES}
        }

    lines = (dataset_path / 'CelebAMask-HQ-pose-anno.txt').read_text().splitlines()
    for line in lines[2:]:
        fields = line.split()
        annotations[int(Path(fields[0]).stem)]['pose'] = dict(
            zip(('yaw', 'pitch', 'roll'), map(float, fields[1:]))
        )

    return annotations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'results' / 'measures.jsonl')
    parser.add_argument('--limit', type=int, help="Only process this number of pictures, spread over the dataset")
    parser.add_argument('--processes', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    arguments = parser.parse_args()

    dataset_path = arguments.dataset.expanduser().resolve()
    annotations = load_annotations(dataset_path)
    indices = sorted(annotations)
    if arguments.limit:
        indices = indices[::max(1, len(indices) // arguments.limit)][:arguments.limit]

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the results, derived from the dataset, out of the repository.
    (arguments.output.parent / '.gitignore').write_text('*\n')

    # Resume an interrupted run.
    done = set()
    if arguments.output.exists():
        with arguments.output.open() as file:
            done = {json.loads(line)['index'] for line in file}
    tasks = [(dataset_path, index, annotations[index]) for index in indices if index not in done]
    print(f"{len(tasks)} pictures to process ({len(done)} already done)", flush=True)

    start = time.time()
    # One thread per worker process: the parallelism comes from the processes.
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    context = get_context('spawn')
    with context.Pool(arguments.processes, initializer=_set_up_worker) as pool, \
            arguments.output.open('a') as file:
        for count, record in enumerate(pool.imap_unordered(process, tasks, chunksize=4), 1):
            file.write(json.dumps(record) + '\n')
            if count % 500 == 0 or count == len(tasks):
                file.flush()
                rate = count / (time.time() - start)
                print(
                    f"{count}/{len(tasks)} ({rate:.1f} pictures/s, "
                    f"{(len(tasks) - count) / rate / 60:.0f} min left)",
                    flush=True
                )


if __name__ == '__main__':
    sys.exit(main())
