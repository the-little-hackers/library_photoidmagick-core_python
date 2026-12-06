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

from __future__ import annotations

import math
from pathlib import Path

import numpy
import rembg
from loguru import logger
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont
from PIL import UnidentifiedImageError

from thelittlehackers.tools.photoidmagick import constants
from thelittlehackers.tools.photoidmagick import exceptions
from thelittlehackers.tools.photoidmagick import utils
from thelittlehackers.tools.photoidmagick.models import PhotoIdRequirements
from thelittlehackers.utils import image_utils
from thelittlehackers.utils import photo_utils

from thelittlehackers.tools.photoidmagick.utils import ORDERED_FACE_FEATURES

# Default RGB colors used for visualizing detected face features during
# debugging.  Keys represent face features, defined in the `FaceFeature`
# enumeration.  Values are tuples `(R, G, B)`.
DEFAULT_FACE_FEATURE_OUTLINE_COLORS = {
    constants.FaceFeature.BOTTOM_LIP: (255, 0, 0),
    constants.FaceFeature.JAWLINE: (255, 0, 0),
    constants.FaceFeature.LEFT_EYE: (255, 0, 0),
    constants.FaceFeature.LEFT_EYEBROW: (255, 0, 0),
    constants.FaceFeature.NOSE_BRIDGE: (255, 0, 0),
    constants.FaceFeature.NOSE_TIP: (255, 0, 0),
    constants.FaceFeature.RIGHT_EYE: (255, 0, 0),
    constants.FaceFeature.RIGHT_EYEBROW: (255, 0, 0),
    constants.FaceFeature.TOP_LIP: (255, 0, 0),
}

# Default color for area outside the rotated image.
DEFAULT_FILL_COLOR = (255, 255, 255)

# Default padding applied around the detected face as a percentage of
# its size.
DEFAULT_FACE_HORIZONTAL_PADDING = 0.12  # Additional space added to the left and right of the detected face.
DEFAULT_FACE_VERTICAL_PADDING = 0.12 # Additional space added above and below the detected face.


class BiometricPassportPhoto:
    def __init__(
            self,
            image,
            requirements: PhotoIdRequirements | None = None
    ):
        """
        Initialize a `BiometricPassportPhoto` instance from an image and
        validates it against biometric passport photo requirements.

        This class ensures that the image meets strict biometric criteria,
        including facial alignment, eye openness, and mouth position.  If the
        image does not comply with the specified constraints, an exception is
        raised.


        :param image: The input image.

        :param requirements: The requirements that the image must meet.
            Defaults to the default requirements (`PhotoIdRequirements()`).


        :raise BiometricPassportPhotoException: If the image does not meet the
            biometric passport photo requirements.

        :raise ValueError: If the argument `image` is not a `PIL.Image.Image`.
        """
        if not isinstance(image, Image.Image):
            raise ValueError("Invalid argument 'image'")

        image = image_utils.convert_image_to_rgb_mode(image)

        if requirements is None:
            requirements = PhotoIdRequirements()

        logger.debug(f"Option 'forbid_closed_eyelid' set to {requirements.forbid_closed_eyelid}")
        logger.debug(f"Option 'forbid_excessively_open_eyelid' set to {requirements.forbid_excessively_open_eyelid}")
        logger.debug(f"Option 'forbid_oblique_face' set to {requirements.forbid_oblique_face}")
        logger.debug(f"Option 'forbid_open_mouth' set to {requirements.forbid_open_mouth}")
        logger.debug(f"Option 'forbid_unevenly_open_eyelid' set to {requirements.forbid_unevenly_open_eyelid}")

        # A face whose features are inconsistent (e.g., too distorted to
        # measure its pose) is a photo that doesn't meet the requirements,
        # not an error of the library.
        try:
            image_array = numpy.array(image)
            face_features = utils.detect_face_features(image_array)

            utils.require_front_full_face(
                face_features,
                forbid_oblique_face=requirements.forbid_oblique_face,
                maximum_face_perpendicularity_deviation=requirements.maximum_face_perpendicularity_deviation,
                maximum_face_alignment_deviation=requirements.maximum_face_alignment_deviation
            )

            if requirements.forbid_open_mouth:
                utils.require_mouth_closed_with_no_smile(
                    face_features,
                    maximum_rima_oris_lip_area_ratio=requirements.maximum_rima_oris_lip_area_ratio
                )

            utils.require_opened_eyelids(
                face_features,
                forbid_closed_eyelid=requirements.forbid_closed_eyelid,
                forbid_excessively_open_eyelid=requirements.forbid_excessively_open_eyelid,
                forbid_unevenly_open_eyelid=requirements.forbid_unevenly_open_eyelid,
                minimum_eyelid_openness_threshold=requirements.minimum_eyelid_openness_threshold,
                maximum_eyelid_openness_threshold=requirements.maximum_eyelid_openness_threshold,
                maximum_eye_area_difference_ratio=requirements.maximum_eye_area_difference_ratio
            )

            self.__image = image
            self.__face_features = face_features
            self.__face_angle = utils.calculate_face_angle(face_features)
            self.__face_center = utils.get_face_center(face_features)
        except (ArithmeticError, KeyError, ValueError) as error:
            raise exceptions.UnprocessablePictureException(
                f"The features of the face cannot be analyzed: {error!r}"
            ) from error

    def extract_face_image(
            self,
            size: tuple[int, int],
            face_horizontal_padding: int = DEFAULT_FACE_HORIZONTAL_PADDING,
            face_vertical_padding: int = DEFAULT_FACE_VERTICAL_PADDING,
            fill_color: int = DEFAULT_FILL_COLOR,
            remove_background: bool = False
    ) -> Image.Image:
        """
        Generate a new image containing the detected face, cropped and resized
        to the specified dimensions.

        The function ensures that the detected face is properly framed by
        applying optional padding and adjusting the aspect ratio.


        :param size: The target size of the output image in pixels, given as
            a `(width, height)` tuple.

        :param face_horizontal_padding: The padding percentage applied to the
            left and right of the detected face, based on the face’s height.

        :param face_vertical_padding: The padding percentage applied to the
            top and bottom of the detected face, based on the face’s width.

        :param fill_color: The background color used to fill areas exposed due
            to rotation.

        :param remove_background: Specify whether the background should be
            automatically removed from the image.


        :return: A `PIL.Image` instance containing the transformed face image.


        :raise ValueError: If the detected face features are insufficient to
            determine a valid bounding box.
        """
        # Compute the target image aspect ratio.
        output_width, output_height = size
        output_aspect_ratio = output_width / output_height

        # Retrieve the original jawline.  Its landmark points define the
        # leftmost and rightmost edges of the face.
        jawline_points = self.__face_features[constants.FaceFeature.JAWLINE]

        # Rotate each jawline point around the face center using the detected
        # face angle.  This simulates how the face will align after rotation,
        # allowing us to calculate the head bounding box in rotated space.
        rotated_jawline_points = [
            TransformedPoint2D(x, y, angle=self.__face_angle, origin=self.__face_center)
            for x, y in jawline_points
        ]

        # Identify key points on the rotated jawline:
        # - The leftmost jawline landmark (near left ear)
        # - The rightmost jawline landmark (near right ear)
        # - The lowest y among all points (bottom of chin)
        left_jaw_point = rotated_jawline_points[0]
        right_jaw_point = rotated_jawline_points[-1]
        jawline_lowest_y = max(point.y for point in rotated_jawline_points)

        # Estimate the vertical center of the head and then derive the top of
        # the head by mirroring the bottom distance around the center.  This
        # assumes that the jawline is roughly symmetric above and below the
        # head center (a reasonable approximation for frontal faces).
        head_center_y = round((left_jaw_point.y + right_jaw_point.y) / 2)
        head_top_y = 2 * head_center_y - jawline_lowest_y  # <- head_center_y - (jawline_lowest_y - head_center_y)

        # Compute face width (left ear -> right ear) and face height
        # (top -> chin).
        head_width = right_jaw_point.x - left_jaw_point.x + 1
        head_height = jawline_lowest_y - head_top_y + 1

        # Apply padding based on head dimensions:
        # - Horizontal padding (left/right)
        # - Vertical padding (top/bottom)
        horizontal_padding_px = round(head_width * face_horizontal_padding)
        vertical_padding_px = round(head_height * face_vertical_padding)

        # Create the initial crop rectangle with padding.
        crop_left = left_jaw_point.x - horizontal_padding_px
        crop_top = head_top_y - vertical_padding_px
        crop_right = right_jaw_point.x + horizontal_padding_px
        crop_bottom = jawline_lowest_y + vertical_padding_px

        crop_width = crop_right - crop_left + 1
        crop_height = crop_bottom - crop_top + 1
        crop_aspect_ratio = crop_width / crop_height

        # Adjust the crop rectangle to match the target aspect ratio:
        # - If the crop is too narrow (lower ratio), extend width.
        # - If the crop is too tall (higher ratio), extend height.
        if crop_aspect_ratio < output_aspect_ratio:
            # Extend width.
            required_width = output_aspect_ratio * crop_height
            extra_width = required_width - crop_width
            crop_left -= round(extra_width / 2)
            crop_right += round(extra_width / 2)
        else:
            # Extend height.
            required_height = crop_width / output_aspect_ratio
            extra_height = required_height - crop_height
            crop_top -= round(extra_height / 2)
            crop_bottom += round(extra_height / 2)

        crop_width = crop_right - crop_left
        crop_height = crop_bottom - crop_top

        # If background removal is enabled, perform it on the original
        # (full size) image before cropping and resizing, as larger images
        # provide more detail and yield more accurate background extraction.
        image = (
            rembg.remove(self.__image) if remove_background
            else self.__image
        )

        # Rotate the original image, then crop, then resize:
        # - We rotate first so the bounding box aligns correctly with the face.
        # - We use the same angle/center as for the landmarks.
        rotated_image = image.rotate(
            angle=math.degrees(self.__face_angle),
            center=self.__face_center,
            fillcolor=fill_color
        )

        # In some cases, the original photo may not contain enough space around
        # the person’s face, causing the region we need to crop to extend
        # beyond the image boundaries.  However, the cropping function in the
        # Python Imaging Library (PIL) does not allow specifying a fill color
        # for the empty areas that appear around the edges of the image when
        # this happens.  In these cases, we create a larger canvas filled with
        # the specified background color and paste the rotated image onto it.
        rotated_image_width, rotated_image_height = rotated_image.size
        if (
            crop_left < 0
            or crop_top < 0
            or crop_right > rotated_image_width
            or crop_bottom > rotated_image_height
        ):
            logger.debug(f"Rotated image size: {rotated_image_width}x{rotated_image_height}")
            logger.debug(f"Required crop region: ({crop_left}, {crop_top}) - ({crop_right}, {crop_bottom})")

            # Create a larger canvas to accommodate the crop region.
            canvas_width = max(rotated_image_width, crop_right) - min(0, crop_left)
            canvas_height = max(rotated_image_height, crop_bottom) - min(0, crop_top)
            logger.debug(f"Creating a larger canvas {canvas_width}x{canvas_height}")
            canvas = Image.new(rotated_image.mode, (canvas_width, canvas_height), fill_color)

            # Paste the rotated image onto the canvas with offset.
            paste_x = max(0, -crop_left)
            paste_y = max(0, -crop_top)
            logger.debug(f"Pasting the rotated image to the canvas at {paste_x}x{paste_y}")
            canvas.paste(rotated_image, (paste_x, paste_y))
            rotated_image = canvas

            # Update crop coordinates relative to the new canvas.
            crop_left = max(crop_left, 0)
            crop_top = max(crop_top, 0)
            crop_right = crop_left + crop_width
            crop_bottom = crop_top + crop_height
            logger.debug(f"Adjusting the crop area to ({crop_left}, {crop_top}) - ({crop_right}, {crop_bottom})")

        # Crop and resize to the requested output size.
        final_image = rotated_image.crop((crop_left, crop_top, crop_right, crop_bottom))
        final_image = final_image.resize(size, Image.Resampling.LANCZOS)

        return final_image

    def debug_face_features(self) -> Image.Image:
        """
        Generate an image with the outlined polygons of detected face features.

        This function creates a copy of the original image and draws the
        contours of each detected face feature using predefined debug colors.


        :return: A new image with face feature outlines.
        """
        image = self.__image.copy()
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=24)

        point_index = 0

        for face_feature in ORDERED_FACE_FEATURES:
            points = self.__face_features[face_feature]
            color = DEFAULT_FACE_FEATURE_OUTLINE_COLORS[face_feature]

            # Draw the feature contour.
            # draw.line(points, fill=color, width=2)
            if face_feature in [
                constants.FaceFeature.BOTTOM_LIP,
                constants.FaceFeature.LEFT_EYE,
                constants.FaceFeature.RIGHT_EYE,
                constants.FaceFeature.TOP_LIP,
            ]:
                # draw.line([points[-1], points[0]], fill=color, width=2)
                pass

            # Draw each feature point and its index.
            for (x, y) in points:
                r = 2  # Circle radius
                draw.ellipse((x - r, y - r, x + r, y + r), fill=color)

                # Draw the index number slightly below the point.
                text_y = y + 4  # Offset to avoid overlapping the point
                # draw.text((x + 0, text_y), str(point_index), fill=color, font=font)

                point_index += 1

        points = self.__face_features[constants.FaceFeature.JAWLINE]
        color = DEFAULT_FACE_FEATURE_OUTLINE_COLORS[constants.FaceFeature.JAWLINE]
        draw.line([points[-1], points[0]], fill=color, width=2)

        points = self.__face_features[constants.FaceFeature.NOSE_BRIDGE]
        color = DEFAULT_FACE_FEATURE_OUTLINE_COLORS[constants.FaceFeature.NOSE_BRIDGE]
        draw.line([points[-1], points[0]], fill=color, width=2)

        return image

    @staticmethod
    def from_file(
            image_file_path: Path,
            requirements: PhotoIdRequirements | None = None
    ) -> BiometricPassportPhoto:
        """
        Create a `BiometricPassportPhoto` instance from an image file.

        This function loads an image from the specified file, applies
        necessary orientation corrections, and performs biometric validation
        checks based on the provided requirements.


        :param image_file_path: The absolute path to the image file.  Only
            'RGB' (8-bit RGB, 3 channels) and 'L' (grayscale) formats are
            supported.

        :param requirements: The requirements that the image must meet.
            Defaults to the default requirements (`PhotoIdRequirements()`).


        :return: A `BiometricPassportPhoto` instance.


        :raise BiometricPassportPhotoException: If the image does not meet the
            biometric passport photo requirements, cannot be read
            (`UnreadablePictureException`), or its face cannot be analyzed
            (`UnprocessablePictureException`).

        :raise FileNotFoundError: If the file does not exist.

        :raise PermissionError: If the file cannot be read.
        """
        try:
            image = photo_utils.load_image_from_file_with_corrected_orientation(image_file_path)
        except (FileNotFoundError, PermissionError):
            # The file is not available: it is not a problem of the photo.
            raise
        except (Image.DecompressionBombError, OSError, SyntaxError, UnidentifiedImageError) as error:
            raise exceptions.UnreadablePictureException(
                f"The file \"{image_file_path.name}\" is not an image that can be read: {error!r}"
            ) from error

        return BiometricPassportPhoto(image, requirements=requirements)


class TransformedPoint2D:
    """
    A 2D point that has been rotated around a specified origin.
    """
    def __init__(
            self,
            x: int,
            y: int,
            angle: float = 0.0,
            origin: tuple[int, int] = (0, 0)
    ):
        """
         Initialize a 2D point and apply a rotation transformation.

        :param x: The x-coordinate of the original point.

        :param y: The y-coordinate of the original point.

        :param angle: The counterclockwise rotation angle in radians.

        :param origin: A tuple `(x0, y0)` representing the center of rotation.
        """
        self.__x = x
        self.__y = y
        self.__set_angle(angle, origin)

    def __set_angle(
            self,
            angle: float,
            origin:tuple[int, int]
    ) -> None:
        """
        Compute the transformed coordinates after rotating the point.


        :param angle: The counterclockwise rotation angle in radians.

        :param origin: A tuple (x0, y0) representing the center of rotation.
        """
        self.__angle = angle
        if angle == 0:
            self.__transformed_x = self.__x
            self.__transformed_y = self.__y
        else:
            origin_x, origin_y = origin

            self.__transformed_x = round(
                (self.__x - origin_x) * math.cos(angle)
                - (self.__y - origin_y) * math.sin(angle)
            ) + origin_x

            self.__transformed_y = round(
                (self.__x - origin_x) * math.sin(angle)
                + (self.__y - origin_y) * math.cos(angle)
            ) + origin_y

    @property
    def angle(self) -> float:
        """
        Get the rotation angle.


        :return: The rotation angle in radians.
        """
        return self.__angle

    @property
    def x(self) -> int:
        """
        Get the x-coordinate of the transformed point.


        :return: The transformed x-coordinate.
        """
        return self.__transformed_x

    @property
    def y(self) -> int:
        """
        Get the y-coordinate of the transformed point.


        :return: The transformed y-coordinate.
        """
        return self.__transformed_y
