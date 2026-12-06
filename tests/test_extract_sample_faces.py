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

import logging
from pathlib import Path

from thelittlehackers.tools.photoidmagick.models import PhotoIdRequirements
from thelittlehackers.tools.photoidmagick.photo import BiometricPassportPhoto


logging.basicConfig(level=logging.DEBUG)


def test_extract_sample_faces():
    samples_path = (
        Path(__file__)
        .resolve()
        .parent
        .parent
        .joinpath('samples')
    )

    image_file_path_names = [
        samples_path.joinpath(file_name)
        for file_name in samples_path.iterdir()
        if (
            file_name.is_file()
            and file_name.suffix.lower() in {'.jpg', '.jpeg', '.png'}
            and '_bpp.' not in file_name.name
        )
    ]

    for image_file_path_name in image_file_path_names:
        logging.info(f"Processing {image_file_path_name}")

        biometric_photo_passport = BiometricPassportPhoto.from_file(
            image_file_path_name,
            requirements=PhotoIdRequirements(
                forbid_excessively_open_eyelid=False,
                forbid_closed_eyelid=False,
                forbid_oblique_face=False,
                forbid_open_mouth=False,
                forbid_unevenly_open_eyelid=False
            )
        )

        biometric_photo_passport.extract_face_image((400, 400)) \
            .save(f'{image_file_path_name}_bpp.jpg')

        # except BiometricPassportPhotoException as exception:
        #     logging.warning(f"The processing of the file {image_file_path_name} raised the following exception:")
        #     logging.warning(f"\t{str(exception)}")
        # except (UnidentifiedImageError, FileNotFoundError) as exception:
        #     pass
