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

import argparse
from pathlib import Path

from thelittlehackers.constants.logging import LOG_LEVEL_LITERAL_STRINGS
from thelittlehackers.constants.logging import LogLevelLiteral
from thelittlehackers.utils import env
from thelittlehackers.utils import image_utils
from thelittlehackers.utils import logging_utils

from thelittlehackers.tools.photoidmagick.models import PhotoIdRequirements
from thelittlehackers.tools.photoidmagick.photo import BiometricPassportPhoto


# def rgba_to_rgb(
#         image: Image.Image,
#         background_color=(255, 255, 255)
# ) -> Image.Image:
#     """
#     Convert a PIL RGBA image to RGB, flattening transparency against
#     the given background color (default: white).
#     """
#     if image.mode == "RGBA":
#         background = Image.new("RGBA", image.size, background_color + (255,))
#         return Image.alpha_composite(background, image).convert("RGB")
#     else:
#         return image.convert("RGB")


def main() -> None:
    env.loadenv()
    arguments = parse_arguments()
    logging_utils.set_up_logger(log_level=arguments.log_level_literal)

    image_file_path_name = (
        Path(arguments.file_path_name)
        .expanduser()
        .resolve()
    )

    image_size_str = arguments.image_size
    image_width, image_height = image_size_str.split('x')
    image_size = int(image_width), int(image_height)

    requirements = PhotoIdRequirements(
        forbid_oblique_face=not arguments.allow_oblique_face,
        forbid_open_mouth=not arguments.allow_open_mouth,
        forbid_closed_eyelid=not arguments.allow_abnormally_open_eyelid,
        forbid_excessively_open_eyelid=not arguments.allow_abnormally_open_eyelid,
        forbid_unevenly_open_eyelid=not arguments.allow_unevenly_open_eyelid
    )
    biometric_photo_passport = BiometricPassportPhoto.from_file(
        image_file_path_name,
        requirements=requirements
    )

    if arguments.debug:
        (
            biometric_photo_passport
            .debug_face_features()
            .save(f'{image_file_path_name}.debug.jpg')
        )

    face_image = biometric_photo_passport.extract_face_image(
        image_size,
        remove_background=arguments.remove_background
    )
    face_image = image_utils.convert_image_to_rgb_mode(face_image)
    face_image.save(f'{image_file_path_name}.bpp.jpg')


def parse_arguments() -> argparse.Namespace:
    """
    Parse the command-line arguments.

    This function processes command-line arguments, converting argument
    strings into appropriate Python objects, and assigns them as
    attributes to the returned namespace.


    :return: An instance of ``argparse.Namespace`` containing the parsed
        arguments as attributes.
    """
    parser = argparse.ArgumentParser(description="Photo ID Magick")

    parser.add_argument(
        '--allow-abnormally-open-eyelid',
        dest='allow_abnormally_open_eyelid',
        action='store_true',
        required=False,
        default=False,
        help=(
            "Accept photos where the subject's eyelids are unusually open or closed, "
            "which may violate biometric standards."
        )
    )

    parser.add_argument(
        '--allow-oblique-face',
        dest='allow_oblique_face',
        action='store_true',
        required=False,
        default=False,
        help=(
            "Accept photos with the subject's face at an angle, instead of facing "
            "the camera straight on."
        )
    )

    parser.add_argument(
        '--allow-open-mouth',
        dest='allow_open_mouth',
        action='store_true',
        required=False,
        default=False,
        help=(
            "Accept photos where the subject's mouth is open, which could be "
            "against some biometric guidelines."
        )
    )

    parser.add_argument(
        '--allow-unevenly-open-eyelid',
        dest='allow_unevenly_open_eyelid',
        action='store_true',
        required=False,
        default=False,
        help=(
            "Accept photos where the subject’s eyes are unevenly open, which might "
            "fail automated face detection checks."
        )
    )

    parser.add_argument(
        '--debug',
        dest='debug',
        action='store_true',
        required=False,
        default=False,
        help=(
            "Enable debug mode to display image with face feature outlines for "
            "diagnostics."
        )
    )

    parser.add_argument(
        '-f', '--file',
        dest='file_path_name',
        metavar='FILE',
        required=True,
        help=(
            "Specify the absolute file path of the image to be processed into a "
            "biometric passport photo."
        )
    )

    parser.add_argument(
        '--log-level',
        dest='log_level_literal',
        metavar='LEVEL',
        required=False,
        default=LogLevelLiteral.INFO,
        type=LogLevelLiteral,
        help=(
            f"Specify the logging level ({', '.join(LOG_LEVEL_LITERAL_STRINGS)}). "
            f"Defaults to {LogLevelLiteral.INFO}."
        )
    )

    parser.add_argument(
        '--remove-background',
        dest='remove_background',
        action='store_true',
        required=False,
        default=False,
        help=(
            "Specify whether the background should be automatically removed from "
            "the photo."
        )
    )

    parser.add_argument(
        '-s', '--size',
        dest='image_size',
        metavar='GEOMETRY',
        required=True,
        help=(
            "Define the output image dimensions (width x height) in pixels, e.g., "
            "'600x600'."
        )
    )

    return parser.parse_args()


if __name__ == '__main__':
    main()
