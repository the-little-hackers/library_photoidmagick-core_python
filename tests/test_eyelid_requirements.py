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

import itertools

import pytest
from PIL import Image

from thelittlehackers.tools.photoidmagick import constants
from thelittlehackers.tools.photoidmagick import exceptions
from thelittlehackers.tools.photoidmagick import utils
from thelittlehackers.tools.photoidmagick.models import PhotoIdRequirements
from thelittlehackers.tools.photoidmagick.photo import BiometricPassportPhoto


# The vertical positions of the upper and lower eyelids of an eye, below an
# eyebrow at the position 0.
NORMAL = (40, 60)
CLOSED = (40, 44)
WIDE = (10, 70)
# Normally open, but with a visibly smaller area than `NORMAL`.
SMALLER = (40, 55)

# The states of the left and right eyes of each face.
FACES = {
    'normal': (NORMAL, NORMAL),
    'left closed': (CLOSED, NORMAL),
    'right closed': (NORMAL, CLOSED),
    'both closed': (CLOSED, CLOSED),
    'left wide': (WIDE, NORMAL),
    'right wide': (NORMAL, WIDE),
    'both wide': (WIDE, WIDE),
    'left more open': (NORMAL, SMALLER),
    'right more open': (SMALLER, NORMAL),
    'left closed, right wide': (CLOSED, WIDE),
    'left wide, right closed': (WIDE, CLOSED),
}

# The eight combinations of the flags `forbid_closed_eyelid`,
# `forbid_excessively_open_eyelid`, and `forbid_unevenly_open_eyelid`.
FLAGS = list(itertools.product((True, False), repeat=3))


def build_eye(left: int, eyelids: tuple[int, int]) -> list[tuple[int, int]]:
    top, bottom = eyelids
    return [
        (left, (top + bottom) // 2), (left + 10, top), (left + 30, top),
        (left + 40, (top + bottom) // 2), (left + 30, bottom), (left + 10, bottom)
    ]


def build_face(name: str) -> dict:
    left_eyelids, right_eyelids = FACES[name]
    face_features = {feature: [(0, 0)] for feature in constants.FaceFeature}
    face_features.update({
        constants.FaceFeature.JAWLINE: [(0, 50), (100, 150), (200, 50)],
        constants.FaceFeature.NOSE_BRIDGE: [(100, 50), (100, 90)],
        constants.FaceFeature.LEFT_EYEBROW: [(20, 0), (60, 0)],
        constants.FaceFeature.RIGHT_EYEBROW: [(140, 0), (180, 0)],
        constants.FaceFeature.LEFT_EYE: build_eye(20, left_eyelids),
        constants.FaceFeature.RIGHT_EYE: build_eye(140, right_eyelids),
    })
    return face_features


def expected_rejection(
        name: str,
        forbid_closed: bool,
        forbid_wide: bool,
        forbid_uneven: bool
) -> tuple[type[Exception] | None, str | None]:
    """
    Return the exception expected for a face, with the side of the eye that
    an abnormal eyelid is reported for.
    """
    for side, eyelids in zip(('left', 'right'), FACES[name]):
        if (eyelids == CLOSED and forbid_closed) or (eyelids == WIDE and forbid_wide):
            return exceptions.AbnormalEyelidOpeningStateException, side
    left, right = FACES[name]
    if forbid_uneven and left != right:
        return exceptions.UnevenlyOpenEyelidException, None
    return None, None


def check(function, name, flags):
    exception, side = expected_rejection(name, *flags)
    if exception is None:
        function()
        return
    with pytest.raises(exception) as error:
        function()
    if side:
        assert f"The {side} eyelid" in str(error.value)


@pytest.mark.parametrize('flags', FLAGS)
@pytest.mark.parametrize('name', FACES)
def test_require_opened_eyelids(name, flags):
    forbid_closed, forbid_wide, forbid_uneven = flags
    check(
        lambda: utils.require_opened_eyelids(
            build_face(name),
            forbid_closed_eyelid=forbid_closed,
            forbid_excessively_open_eyelid=forbid_wide,
            forbid_unevenly_open_eyelid=forbid_uneven
        ),
        name,
        flags
    )


@pytest.mark.parametrize('flags', FLAGS)
@pytest.mark.parametrize('name', FACES)
def test_biometric_passport_photo_applies_each_flag(monkeypatch, name, flags):
    forbid_closed, forbid_wide, forbid_uneven = flags
    monkeypatch.setattr(utils, 'detect_face_features', lambda image: build_face(name))
    requirements = PhotoIdRequirements(
        forbid_closed_eyelid=forbid_closed,
        forbid_excessively_open_eyelid=forbid_wide,
        forbid_unevenly_open_eyelid=forbid_uneven,
        forbid_oblique_face=False,
        forbid_open_mouth=False
    )
    check(
        lambda: BiometricPassportPhoto(Image.new('RGB', (200, 200)), requirements),
        name,
        flags
    )
