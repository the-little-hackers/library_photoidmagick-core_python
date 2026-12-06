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

import math
from typing import Any

import face_recognition
import numpy
from PIL import Image
from loguru import logger

from thelittlehackers.tools.photoidmagick import constants
from thelittlehackers.tools.photoidmagick import exceptions


# Exif tag which value corresponds to the orientation, which indicates
# the orientation of the camera relative to the captured scene.
EXIF_TAG_ORIENTATION = 'Image Orientation'

EXIF_TAG_ORIENTATION_ROTATION_0 = 1
EXIF_TAG_ORIENTATION_ROTATION_90 = 8
EXIF_TAG_ORIENTATION_ROTATION_180 = 3
EXIF_TAG_ORIENTATION_ROTATION_270 = 6
EXIF_TAG_ORIENTATION_FLIP_LEFT_RIGHT_ROTATION_0 = 2
EXIF_TAG_ORIENTATION_FLIP_LEFT_RIGHT_ROTATION_90 = 7
EXIF_TAG_ORIENTATION_FLIP_LEFT_RIGHT_ROTATION_180 = 4
EXIF_TAG_ORIENTATION_FLIP_LEFT_RIGHT_ROTATION_270 = 5

EXIF_PIL_TRANSPOSITIONS = {
    EXIF_TAG_ORIENTATION_ROTATION_0: [],
    EXIF_TAG_ORIENTATION_ROTATION_90: [Image.Transpose.ROTATE_90],
    EXIF_TAG_ORIENTATION_ROTATION_180: [Image.Transpose.ROTATE_180],
    EXIF_TAG_ORIENTATION_ROTATION_270: [Image.Transpose.ROTATE_270],
    EXIF_TAG_ORIENTATION_FLIP_LEFT_RIGHT_ROTATION_0: [Image.Transpose.FLIP_LEFT_RIGHT],
    EXIF_TAG_ORIENTATION_FLIP_LEFT_RIGHT_ROTATION_90: [Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.ROTATE_90],
    EXIF_TAG_ORIENTATION_FLIP_LEFT_RIGHT_ROTATION_180: [Image.Transpose.FLIP_TOP_BOTTOM],
    EXIF_TAG_ORIENTATION_FLIP_LEFT_RIGHT_ROTATION_270: [Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.ROTATE_270],
}

# Mapping of each facial feature to the inclusive range of landmark
# point indices that define its contour or shape in the facial landmark
# model.  Each tuple represents the ``(start_index, end_index)`` of the
# landmark points associated with the corresponding facial feature.
FACE_FEATURE_LANDMARK_POINT_RANGES = {
    constants.FaceFeature.BOTTOM_LIP: (60, 71),
    constants.FaceFeature.JAWLINE: (0, 16),
    constants.FaceFeature.LEFT_EYE: (36, 41),
    constants.FaceFeature.LEFT_EYEBROW: (17, 21),
    constants.FaceFeature.NOSE_BRIDGE: (27, 30),
    constants.FaceFeature.NOSE_TIP: (31, 35),
    constants.FaceFeature.RIGHT_EYE: (42, 47),
    constants.FaceFeature.RIGHT_EYEBROW: (22, 26),
    constants.FaceFeature.TOP_LIP: (48, 59),
}

# Mapping between the facial feature names returned by the
# `face_recognition` library and the corresponding `FaceFeature`
# enumeration values used in Photo ID Magick.
#
# The `face_recognition` library labels the set of points forming the
# lower contour of the face as "chin".  However, these points (indices
# 0–16 in the standard 68-point facial model) actually define the
# jawline rather than the anatomical chin.  To ensure anatomical
# accuracy and naming consistency, this region is internally mapped to
# `FaceFeature.JAWLINE`.
#
# This mapping allows for a clean, library-agnostic representation of
# facial features throughout Photo ID Magick while preserving
# compatibility with the naming conventions used by `face_recognition`.
FACE_FEATURE_NAME_MAPPING = {
    'bottom_lip': constants.FaceFeature.BOTTOM_LIP,
    'chin': constants.FaceFeature.JAWLINE,
    'left_eye': constants.FaceFeature.LEFT_EYE,
    'left_eyebrow': constants.FaceFeature.LEFT_EYEBROW,
    'nose_bridge': constants.FaceFeature.NOSE_BRIDGE,
    'nose_tip': constants.FaceFeature.NOSE_TIP,
    'right_eye': constants.FaceFeature.RIGHT_EYE,
    'right_eyebrow': constants.FaceFeature.RIGHT_EYEBROW,
    'top_lip': constants.FaceFeature.TOP_LIP,
}

# Ordered list of facial features, arranged according to the ascending
# index of their corresponding landmark points in the facial landmark
# model.
ORDERED_FACE_FEATURES = [
    constants.FaceFeature.JAWLINE,
    constants.FaceFeature.LEFT_EYEBROW,
    constants.FaceFeature.RIGHT_EYEBROW,
    constants.FaceFeature.NOSE_BRIDGE,
    constants.FaceFeature.NOSE_TIP,
    constants.FaceFeature.LEFT_EYE,
    constants.FaceFeature.RIGHT_EYE,
    constants.FaceFeature.TOP_LIP,
    constants.FaceFeature.BOTTOM_LIP,
]


def build_vectors(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """
    Compute the vectors between consecutive points in a given list.

    Each vector represents the displacement from one point to the next in
    a 2D space.


    :param points: A list of 2D points `(x, y)`, where each point is a
        tuple of integer coordinates.


    :return: A list of 2D vectors `(dx, dy)`, where each vector represents
        the difference in x and y coordinates between two consecutive
        points.
    """
    vectors = [
        (
            points[i + 1][0] - points[i][0],
            points[i + 1][1] - points[i][1]
        )
        for i in range(len(points) - 1)
    ]

    return vectors


def calculate_lines_intersection_from_points(
        point1: tuple[int, int],
        point2: tuple[int, int],
        point3: tuple[int, int],
        point4: tuple[int, int]
) -> tuple[float, float]:
    """
    Compute the intersection point of two lines defined by two distinct
    points each.

    Given two lines L1 and L2, each specified by two distinct points, this
    function calculates their intersection coordinates using the
    determinant method.


    :param point1: A point `(x1, y1)` on line L1.

    :param point2: A point `(x2, y2)` on line L1.

    :param point3: A point `(x3, y3)` on line L2.

    :param point4: A point `(x4, y4)` on line L2.


    :return: A tuple `(x, y)` representing the coordinates of the
        intersection point.


    :raise ValueError: If the two lines are parallel and do not intersect.
    """
    x1, y1 = point1
    x2, y2 = point2
    x3, y3 = point3
    x4, y4 = point4

    # Calculate the determinant (https://en.wikipedia.org/wiki/Line–line_intersection)
    denominator = ((x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4))
    if denominator == 0:
        raise ValueError("The two lines are parallel")

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denominator

    # Calculate the coordinates of the points at the intersection between
    # the 2 lines.
    x = x1 + t * (x2 - x1)
    y = y1 + t * (y2 - y1)

    return x, y


def calculate_face_angle(face_features: dict[constants.FaceFeature, Any]) -> float:
    """
    Compute the horizontal rotation angle of the face relative to the x-axis.

    This function estimates the orientation of the face by combining the
    angles of two rigid facial features: the jawline and the nose bridge.
    These features are chosen because they are primarily defined by bone
    structure and are therefore not easily deformed by facial expressions.
    In contrast, features such as the eyes or mouth can be closed, opened,
    or exaggerated, making them unreliable indicators of head orientation.

    We intentionally use **both** the jawline and the nose bridge, rather
    than relying on just one feature, to increase robustness:

    - The jawline typically provides a strong cue for face orientation.
      However, landmark detectors (e.g., dlib or face_recognition) sometimes
      misalign jawline points, resulting in an inaccurate angle.

    - The nose bridge is also a rigid feature, but it becomes diagonally
      oriented when the person is slightly in profile (i.e., turned sideways).
      In such cases, the nose bridge alone produces an incorrect horizontal
      rotation angle.

    By averaging the angles from both features, we mitigate the weaknesses
    of each individual approximation and obtain a more reliable estimate
    of the horizontal face rotation.

    Algorithm:

    1. Compute the horizontal angle of the jawline by forming a vector from
       the leftmost to the rightmost jawline point.
    2. Compute the vertical angle of the nose bridge by forming a vector from
       the top to the bottom landmark.
    3. Convert the nose bridge angle to a horizontal reference.
    4. Average both angles to obtain a stable and accurate rotation estimate.


    :param face_features: A dictionary mapping `FaceFeature` enumeration values
        to lists of `(x, y)` coordinate tuples representing facial landmarks.


    :return: The estimated horizontal rotation angle of the face in radians.


    :raise KeyError: If the jawline or nose bridge feature is missing from
        ``face_features``.
    """
    # Extract jawline points and form a vector from leftmost to rightmost.
    jawline = face_features[constants.FaceFeature.JAWLINE]
    left_ear_top_x, left_ear_top_y = jawline[0]
    right_ear_top_x, right_ear_top_y = jawline[-1]

    vector_x = right_ear_top_x - left_ear_top_x
    vector_y = right_ear_top_y - left_ear_top_y

    # Calculate the angle of the jawline relative to the x-axis (horizontal
    # tilt).
    jawline_horizontal_angle = math.atan(vector_y / vector_x)

    # Extract nose bridge points and form a vector from top to bottom.
    nose_bridge = face_features[constants.FaceFeature.NOSE_BRIDGE]
    top_x, top_y = nose_bridge[0]
    bottom_x, bottom_y = nose_bridge[-1]

    vector_x = top_x - bottom_x
    vector_y = top_y - bottom_y

    # Calculate the angle of the nose bridge relative to the y-axis
    # (vertical tilt).
    #
    # Note: The slope of the nose bridge is vertical by default.  We compute
    # the complementary angle relative to the x-axis.
    nose_bridge_vertical_angle = math.atan(vector_x / vector_y)

    # Average both angles to produce a stable estimate of face rotation.
    return (jawline_horizontal_angle - nose_bridge_vertical_angle) / 2


def calculate_line_equation(
        point1: tuple[int, int],
        point2: tuple[int, int]
) -> tuple[float, float]:
    """
    Calculate the slope and y-intercept of the line passing through two
    points.

    The function computes the equation of the line in the form `y = mx + b`,
    where `m` is the slope and `b` is the y-intercept.


    :param point1: A tuple `(x1, y1)` representing the first point on the line.

    :param point2: A tuple `(x2, y2)` representing the second point on the line.


    :return: A tuple `(m, b)`, where:

    - `m` is the slope, which describes the direction and steepness of the
      line.

    - `b` is the y-intercept, the y-coordinate where the line intersects
      the y-axis.
    """
    x1, y1 = point1
    x2, y2 = point2

    vertical_change = y2 - y1  # rise
    horizontal_change = x2 - x1  # run

    if horizontal_change == 0:
        raise ValueError("The line is vertical, so the slope is undefined")

    m = vertical_change / horizontal_change  # slope
    b = y1 - m * x1  # y-intercept

    return m, b


def calculate_lines_intersection_with_slope(
        line1: tuple[float, float],
        line2: tuple[float, float]
) -> tuple[float, float]:
    """
    Calculate the intersection point of two lines given in slope-intercept
    form.

    The function determines the coordinates of the intersection point of
    two non-parallel lines represented by the equations:

    - Line 1: `y = m1 * x + b1`
    - Line 2: `y = m2 * x + b2`


    :param line1: A tuple `(m1, b1)`, where:
        - `m1` is the slope of the first line.
        - `b1` is the y-intercept of the first line.

    :param line2: A tuple `(m2, b2)`, where:
        - `m2` is the slope of the second line.
        - `b2` is the y-intercept of the second line.


    :return: A tuple `(x, y)` representing the intersection point of the
        two lines.


    :raise ValueError: If the two lines are parallel (i.e., they have the
        same slope), as they do not intersect.
    """
    m1, b1 = line1
    m2, b2 = line2

    slope_difference = m1 - m2
    y_intercept_difference = b2 - b1

    if slope_difference == 0:
        raise ValueError("The two lines are parallel")

    x = y_intercept_difference / slope_difference
    y = m1 * y_intercept_difference / slope_difference + b1

    return x, y


def calculate_polygon_area(points: list[tuple[int, int]]) -> float:
    """
    Compute the area of a simple polygon using the shoelace formula.

    This function calculates the area of a simple, non-self-intersecting
    polygon given its vertices in a 2D Cartesian plane.  The shoelace
    formula (Gauss's area formula) is used for efficient computation.


    :param points: A list of `(x, y)` tuples representing the vertices of
        the polygon, ordered either clockwise or counterclockwise.


    :return: The computed area of the polygon as a floating-point value.


    :raise ValueError: If the `points` list contains fewer than three
        vertices.
    """
    if len(points) < 3:
        raise ValueError("A polygon must be composed of 3 or more points")

    # Append the first point to the end to close the polygon.
    points.append(points[0])

    area = abs(sum(
        (x1 + x2) * (y1 - y2)
        for (x1, y1), (x2, y2) in zip(points, points[1:])
    )) / 2

    return area


def calculate_relative_difference(i: int | float, j: int | float) -> float:
    """
    Compute the relative difference between two numbers.

    The relative difference is calculated as the absolute difference
    between the two numbers divided by the absolute value of their
    arithmetic mean.


    :param i: The first number.

    :param j: The second number.


    :return: The relative difference as a float (a ratio) between the two
        numbers.
    """
    return 0.0 if i + j == 0 else abs(i - j) / abs(i + j) * 2


def calculate_vectors_angle(
        vector1: tuple[int, int],
        vector2: tuple[int, int]
) -> float:
    """
    Compute the counterclockwise angle (in degrees) between two 2D vectors.


    :todo: Move this function to a core maths library.


    :param vector1: A tuple `(x, y)` representing the first vector.

    :param vector2: A tuple `(x, y)` representing the second vector.


    :return: The counterclockwise angle between the two vectors in degrees.
        A negative value indicates a clockwise rotation.


    :raises ValueError: If one or both vectors are zero vectors (magnitude
        is zero), or if the vectors are parallel, making the angle
        undefined.
    """
    x1, y1 = vector1
    x2, y2 = vector2

    vector_dot_product = float(x1 * x2 + y1 * y2)

    vector1_magnitude = math.sqrt(x1 ** 2 + y1 ** 2)
    vector2_magnitude = math.sqrt(x2 ** 2 + y2 ** 2)

    denominator = vector1_magnitude * vector2_magnitude
    if denominator == 0:
        raise ValueError("One or both vectors are zero vectors, making the angle undefined.")

    cosine_angle = vector_dot_product / denominator

    # :patch: Correct floating-point precision issues (e.g.,
    #     -1.0000000000000002).
    angle = math.acos(max(min(1.0, cosine_angle), -1.0))

    # Check if the vectors are parallel (cosine is exactly 1 or -1).
    if angle in (-1.0, 1.0):
        raise ValueError("The vectors are parallel, making the angle undefined.")

    # Determine the sign of the angle between the two vectors using the
    # z-component of the cross-product of the two vectors.
    vector_cross_product_z_component = x1 * y2 - y1 * x2
    if vector_cross_product_z_component < 0:
        angle = -angle

    return math.degrees(angle)


def calculate_vectors_angles(vectors: list[tuple[int, int]]) -> list[float]:
    """
    Compute the counterclockwise angles (in degrees) between consecutive
    2D vectors.


    :todo: Move this function to a core maths library.


    :param vectors: A list of tuples `(x, y)`, where each tuple represents
        a vector.


    :return: A list of angles in degrees, where each angle represents the
        counterclockwise rotation between two consecutive vectors in the
        input list.


    :raise ValueError: If the input list contains fewer than two vectors,
        if one vector is zero vector (magnitude is zero), or if two
        consecutive vectors are parallel, making the angle undefined.
    """
    if len(vectors) < 2:
        raise ValueError("At least two vectors are required to compute angles.")

    vector_angles = [
        calculate_vectors_angle(vectors[i], vectors[i + 1])
        for i in range(len(vectors) - 1)
    ]

    return vector_angles


def detect_eyelid_opening_state(
        eye: list[tuple[int, int]],
        eyebrow: list[tuple[int, int]],
        minimum_eyelid_openness_threshold: float = constants.DEFAULT_MINIMUM_EYELID_OPENNESS_THRESHOLD,
        maximum_eyelid_openness_threshold: float = constants.DEFAULT_MAXIMUM_EYELID_OPENNESS_THRESHOLD
) -> constants.EyelidOpeningState:
    """
    Determine the eyelid opening eyelid_opening_state based on the relative position of
    facial features.

    The function estimates whether the eyelid is widely open, normally
    open, narrowed, or closed by analyzing the relative distances between
    key facial landmarks:

    - **EB (Eyebrow Topmost Position)**
    - **UEL (Upper Eyelid Topmost Position)**
    - **LEL (Lower Eyelid Bottommost Position)**

    The relative difference **R** between the distances **D1** (EB to UEL)
    and **D2** (EB to LEL) is computed:

    - **Low R**: Upper eyelid is far from the eyebrow and close to the
      lower eyelid => **Narrowed or closed**

    - **Medium R**: Upper eyelid is near the midpoint between eyebrow and
      lower eyelid => **Normally open**

    - **High R**: Upper eyelid is close to the eyebrow and far from the
      lower eyelid => **Widely open**


    :param eye: A list of 2D points representing the upper and lower
        eyelids.

    :param eyebrow: A list of 2D points representing the eyebrow above the
        eyelids.

    :param minimum_eyelid_openness_threshold: The minimum relative difference **R**
        for detecting narrowed or closed eyelids.

    :param maximum_eyelid_openness_threshold: The maximum relative difference **R**
        for detecting widely open eyelids.


    :return: An `EyelidOpeningState` enum value representing the detected eyelid eyelid_opening_state.
    """
    # Determine the 2D points representing:
    # - the topmost position of the eyebrow (EB)
    # - the topmost position of the upper eyelid (UEL)
    # - the bottommost position of the lower eyelid (LEL)
    eyebrow_topmost_position = min([y for x, y in eyebrow])
    upper_eyelid_topmost_position = min([y for x, y in eye])
    lower_eyelid_bottommost_position = max([y for x, y in eye])

    # Calculate the distance D1 between EB and UEL, and the distance D2
    # between EB and LEL.
    upper_eyelid_eyebrow_distance = upper_eyelid_topmost_position - eyebrow_topmost_position
    lower_eyelid_eyebrow_distance = lower_eyelid_bottommost_position - eyebrow_topmost_position

    # Calculate the relative difference between these distances D1 and D2.
    eye_eyebrow_relative_distance = calculate_relative_difference(
        upper_eyelid_eyebrow_distance,
        lower_eyelid_eyebrow_distance
    )

    # Determine the eyelid opening eyelid_opening_state
    if eye_eyebrow_relative_distance < minimum_eyelid_openness_threshold:
        eyelid_opening_state = constants.EyelidOpeningState.NARROWED_OR_CLOSED
    elif eye_eyebrow_relative_distance > maximum_eyelid_openness_threshold:
        eyelid_opening_state = constants.EyelidOpeningState.WIDELY_OPEN
    else:
        eyelid_opening_state = constants.EyelidOpeningState.NORMALLY_OPEN

    match eyelid_opening_state:
        case constants.EyelidOpeningState.NARROWED_OR_CLOSED:
            logger.debug(
                "Eyelid classified as 'NARROWED_OR_CLOSED': relative difference "
                f"{eye_eyebrow_relative_distance:.2f} (below threshold "
                f"{minimum_eyelid_openness_threshold:.2f})."
            )
        case constants.EyelidOpeningState.WIDELY_OPEN:
            logger.debug(
                "Eyelid classified as 'WIDELY_OPEN': relative difference "
                f"{eye_eyebrow_relative_distance:.2f} (above threshold "
                f"{maximum_eyelid_openness_threshold:.2f})."
            )
        case constants.EyelidOpeningState.NORMALLY_OPEN:
            logger.debug(
                "Eyelid classified as 'NORMALLY_OPEN': relative difference "
                f"{eye_eyebrow_relative_distance:.2f}, within range "
                f"({minimum_eyelid_openness_threshold:.2f} - {maximum_eyelid_openness_threshold:.2f})."
            )

    return eyelid_opening_state


def detect_face_features(
        image: numpy.ndarray[Any, numpy.dtype]
) -> dict[constants.FaceFeature, list[tuple[Any, Any]]]:
    """
    Detect facial features and their coordinates from an image containing
    a single face.

    This function analyzes the given image to locate key facial features
    such as the eyes, eyebrows, nose, lips, and jawline.  Each detected
    feature is represented by a list of ``(x, y)`` coordinates describing
    the outline or key points of that feature.

    The function ensures that exactly one face is detected before
    returning the coordinates.


    :param image: The input image represented as a NumPy array.


    :return: A dictionary mapping each feature face to a list of ``(x, y)``
        coordinate tuples corresponding to the detected points for that
        feature.


    :raise NoFaceDetectedException: If no face is detected in the image.

    :raise MultipleFacesDetectedException: If more than one face is
        detected in the image.
    """
    # Get a dictionary of face features, such as eyes, nose, etc., for each
    # face in the image.
    faces_feature_locations = face_recognition.face_landmarks(image)

    # Ensure that exactly one face is present.
    if len(faces_feature_locations) == 0:
        raise exceptions.NoFaceDetectedException()
    elif len(faces_feature_locations) > 1:
        raise exceptions.MultipleFacesDetectedException(len(faces_feature_locations))

    # Build the dictionary of features of the detected face in the
    #
    #
    face_feature_locations = faces_feature_locations[0]
    faces_features_dict = {
        FACE_FEATURE_NAME_MAPPING[key]: value
        for key, value in face_feature_locations.items()
    }

    return faces_features_dict


def get_face_center(face_features: dict[constants.FaceFeature, Any]) -> tuple[int, int]:
    """
    Compute the central point of a face based on detected facial features.

    This function determines the center of the face using the `JAWLINE` key
    in the `face_features` dictionary.  It calculates the midpoint between
    the leftmost and rightmost points of the jawline, providing an
    estimate of the facial center.


    :param face_features: A dictionary mapping `FaceFeature` keys to lists
        of `(x, y)` tuples, representing the coordinates of detected facial
        landmarks. The `JAWLINE` key must be present.


    :return: A tuple `(x, y)` representing the computed center of the face.


    :raise KeyError: If the jawline feature is missing from `face_features`.
    """
    jawline = face_features[constants.FaceFeature.JAWLINE]
    left_ear_top_x, left_ear_top_y = jawline[0]
    right_ear_top_x, right_ear_top_y = jawline[-1]

    face_center_x = round((left_ear_top_x + right_ear_top_x) / 2)
    face_center_y = round((left_ear_top_y + right_ear_top_y) / 2)
    return face_center_x, face_center_y


def require_all_face_features(
        face_features: dict[constants.FaceFeature, Any]
) -> None:
    """
    Ensure that all required facial features are detected.


    :param face_features: A dictionary mapping `FaceFeature` enumeration
        items to lists of `(x, y)` coordinate tuples representing detected
        feature points.


    :raise ValueError: If `face_features` is not a dictionary or contains
        invalid keys.

    :raises MissingFaceFeaturesException: If one or more required facial
        features are missing.
    """
    if not isinstance(face_features, dict):
        raise ValueError(
            "Invalid argument: 'face_features' must be a dictionary, but got "
            f"{type(face_features).__name__}"
        )

    invalid_features = [
        feature
        for feature in face_features
        if feature not in constants.FaceFeature
    ]

    if invalid_features:
        raise ValueError(
            f"Invalid face features detected: {invalid_features}.  Keys must be "
            f"items from the 'FaceFeature' enumeration."
        )

    missing_face_features = [
        face_feature
        for face_feature in constants.FaceFeature
        if face_feature not in face_features
    ]

    if len(missing_face_features):
        raise exceptions.MissingFaceFeaturesException(missing_face_features)


def require_front_full_face(
        face_features: dict[constants.FaceFeature, Any],
        forbid_oblique_face: bool = True,
        maximum_face_perpendicularity_deviation: float = constants.DEFAULT_MAXIMUM_FACE_PERPENDICULARITY_DEVIATION,
        maximum_face_alignment_deviation: float = constants.DEFAULT_MAXIMUM_FACE_ALIGNMENT_DEVIATION
) -> None:
    """
    Ensure that the face is directly facing the camera with full
    visibility.

    This function checks whether the face is in a frontal pose by
    verifying:

    1. The perpendicularity of the midsagittal facial line and the
       midhorizontal iris line.
    2. The intersection of these lines near the middle of the face.


    :param face_features: A dictionary mapping `FaceFeature` enum values
        to lists of `(x, y)` coordinates representing detected facial
        landmarks.

    :param forbid_oblique_face: Whether to enforce the detection of
        oblique face poses.  If `True`, the function raises an exception
        if the face is not properly aligned.

    :param maximum_face_perpendicularity_deviation: A float between `0.0`
        and `1.0` defining the maximum allowable deviation from a
        perpendicular alignment between the midsagittal facial line and
        the midhorizontal iris line.

    :param maximum_face_alignment_deviation: A float between
        `0.0` and `1.0` defining the maximum allowable deviation from a
        centered intersection of the midsagittal facial line and the
        midhorizontal iris line.


    :raise ObliqueFacePoseException: If the face is not directly facing
        the camera or does not meet the alignment thresholds.
    """
    require_all_face_features(face_features)

    # Check that the midsagittal facial line (line passing through points 27
    # and 30) is perpendicular to the midhorizontal iris line (line passing
    # through points 0 and 17).
    #
    # For a definition of each point index, see:
    #
    #     https://github.com/the-little-hackers/library_photoidmagick-core_python/blob/main/doc/images/face_feature_points.png
    #
    jawline = face_features[constants.FaceFeature.JAWLINE]
    left_ear_top_x, left_ear_top_y = jawline[0]
    right_ear_top_x, right_ear_top_y = jawline[-1]
    left_right_ear_top_vector = (
        right_ear_top_x - left_ear_top_x,
        right_ear_top_y - left_ear_top_y
    )

    nose_bridge = face_features[constants.FaceFeature.NOSE_BRIDGE]
    nose_bridge_top_x, nose_bridge_top_y = nose_bridge[0]
    nose_bridge_bottom_x, nose_bridge_bottom_y = nose_bridge[-1]
    nose_bridge_vector = (
        nose_bridge_bottom_x - nose_bridge_top_x,
        nose_bridge_bottom_y - nose_bridge_top_y
    )

    if forbid_oblique_face:
        angle = calculate_vectors_angle(left_right_ear_top_vector, nose_bridge_vector)
        perpendicularity = calculate_relative_difference(angle, 90)
        if perpendicularity > maximum_face_perpendicularity_deviation:
            logger.warning(
                f"Face misalignment detected: perpendicularity deviation is "
                f"{perpendicularity}, exceeding the maximum threshold of "
                f"{maximum_face_perpendicularity_deviation}."
            )
            raise exceptions.ObliqueFacePoseException(
                "Face is not facing the camera directly: the midsagittal facial line "
                "and the midhorizontal iris line are not sufficiently perpendicular."
            )

    # Check that the midsagittal facial line (line passing through points 27
    # and 30) intersects the midhorizontal iris line (line passing through
    # points 0 and 17) in almost the middle.
    #
    # @note: We don't try to calculate the slope and the y-intersect of the
    #     midsagittal facial line and the midhorizontal iris line as
    #     midsagittal facial line may be vertical (no y-intersect):
    #
    #       m1, b1 = cls.__calculate_line_equation(
    #           (left_ear_top_x, left_ear_top_y),
    #           (right_ear_top_x, right_ear_top_y))
    #       m2, b2 = cls.__calculate_line_equation(
    #           (nose_bridge_top_x, nose_bridge_top_y),
    #           (nose_bridge_bottom_x, nose_bridge_bottom_y))
    #       x, y = cls.__calculate_line_intersection((m1, b1), (m2, b2))
    if forbid_oblique_face:
        x, y = calculate_lines_intersection_from_points(
            (left_ear_top_x, left_ear_top_y),
            (right_ear_top_x, right_ear_top_y),
            (nose_bridge_top_x, nose_bridge_top_y),
            (nose_bridge_bottom_x, nose_bridge_bottom_y)
        )

        middle = calculate_relative_difference(abs(left_ear_top_x - x), abs(right_ear_top_x - x))
        if middle > maximum_face_alignment_deviation:
            logger.warning(
                f"Face alignment issue: intersection deviation is {middle}, exceeding "
                f"the maximum threshold of {maximum_face_alignment_deviation}."
            )
            raise exceptions.ObliqueFacePoseException(
                "Face is not centered properly: the midsagittal facial line does not "
                "intersect the midhorizontal iris line near the middle of the face."
            )


def require_mouth_closed_with_no_smile(
        face_features: dict,
        maximum_rima_oris_lip_area_ratio: float = constants.DEFAULT_MAXIMUM_RIMA_ORIS_LIP_AREA_RATIO
) -> None:
    """
    Ensure that the mouth is closed and not forming a smile.

    This method verifies that the mouth orifice (rima oris) is not
    excessively open by comparing its area with the combined areas of the
    upper and lower lips. If the relative difference exceeds the specified
    threshold, the method raises an exception.


    :param face_features: A dictionary mapping `FaceFeature` enum values
        to lists of `(x, y)` coordinates representing detected facial
        feature points.

    :param maximum_rima_oris_lip_area_ratio: A floating-point number
        between `0.0` and `1.0` representing the maximum acceptable
        relative difference between the area of the mouth opening (rima
        oris) and the combined areas of the upper and lower lips.  This
        threshold helps determine whether the mouth is excessively open.


    :raises OpenedMouthOrSmileException: If the mouth is detected as open
        or smiling.

    :raises ValueError: If the top or bottom lip curve cannot be determined.
    """
    upper_lip = face_features[constants.FaceFeature.TOP_LIP]
    lower_lip = face_features[constants.FaceFeature.BOTTOM_LIP]

    # Build the polygon corresponding to the orifice of the mouth (rima
    # oris) with the bottom line of the upper lip and the top line of the
    # lower lip.
    lines = split_line_by_angle(upper_lip, 90)
    if len(lines) != 2:
        raise ValueError("Undetected top lip curve")
    upper_lip_bottom_line = lines[1]

    lines = split_line_by_angle(lower_lip, 90)
    if len(lines) != 2:
        raise ValueError("Undetected bottom lip curve")
    lower_lip_top_line = lines[1]

    # The points composing the bottom line of the upper lip are listed from
    # right to left, while those composing the top line of the lower lip are
    # listed from left to right. Reverse these positions to build the
    # polygon corresponding to the mouth's orifice.
    mouth_orifice = list(reversed(upper_lip_bottom_line)) + list(reversed(lower_lip_top_line))

    # Check the relative difference of the mouth orifice's area with those
    # of the upper and lower lips.
    mouth_orifice_area = calculate_polygon_area(mouth_orifice)
    lips_area = calculate_polygon_area(upper_lip) + calculate_polygon_area(lower_lip)

    # Check that the mouth orifice area is not larger than the lips area,
    # and that the relative difference between these 2 areas is below the
    # specified threshold.
    if mouth_orifice_area > lips_area:
        logger.warning(
            f"The mouth orifice area ({mouth_orifice_area:.2f}) is larger than the"
            f"combined lips area ({lips_area:.2f}). The mouth is likely open."
        )
        raise exceptions.MouthOpenOrSmilingException(
            f"Mouth detected as open: orifice area ({mouth_orifice_area:.2f}) exceeds "
            f"the total lips area ({lips_area:.2f})."
        )

    lips_rima_oris_areas_relative_difference = calculate_relative_difference(lips_area, mouth_orifice_area)
    if lips_rima_oris_areas_relative_difference < 1 - maximum_rima_oris_lip_area_ratio:
        logger.warning(
            "The relative difference between the lips' area and the rima oris' area "
            f"is {lips_rima_oris_areas_relative_difference:.2%}, which exceeds the "
            f"maximum allowed threshold of {maximum_rima_oris_lip_area_ratio:.2%}.  "
            "The mouth may be open or smiling."
        )
        raise exceptions.MouthOpenOrSmilingException(
            "Mouth detected as open or smiling: relative area difference "
            f"({lips_rima_oris_areas_relative_difference:.2%}) exceeds the maximum "
            f"threshold ({maximum_rima_oris_lip_area_ratio:.2%})."
        )


def require_opened_eyelids(
        face_features,
        forbid_excessively_open_eyelid: bool = True,
        forbid_unevenly_open_eyelid: bool = True,
        minimum_eyelid_openness_threshold: float = constants.DEFAULT_MINIMUM_EYELID_OPENNESS_THRESHOLD,
        maximum_eyelid_openness_threshold: float = constants.DEFAULT_MAXIMUM_EYELID_OPENNESS_THRESHOLD,
        maximum_eye_area_difference_ratio: float = constants.DEFAULT_MAXIMUM_EYE_AREA_DIFFERENCE_RATIO,
        forbid_closed_eyelid: bool = True
):
    """
    Ensure that both eyelids are normally open.

    This function evaluates the openness of both eyelids using defined
    thresholds and constraints.  It verifies that no eyelid is closed or
    excessively open, and that both eyelids are evenly open.  Each of these
    checks is controlled by its own flag.  If any enabled check fails, an
    exception is raised.


    :param face_features: A dictionary mapping `FaceFeature` keys to lists
        of `(x, y)` tuples representing facial feature points.

    :param forbid_excessively_open_eyelid: Whether to disallow eyelids that
        are excessively open.  If `True`, an exception is raised if an eye is
        considered too wide open.

    :param forbid_unevenly_open_eyelid: Whether to disallow eyes that are
        not evenly open.  If `True`, an exception is raised if one eye is
        significantly more open than the other.

    :param minimum_eyelid_openness_threshold: A floating-point number
        between `0.0` and `1.0` representing the thresholds used to
        determine whether an eyelid is excessively closed.

    :param maximum_eyelid_openness_threshold: A floating-point number
        between `0.0` and `1.0` representing the thresholds used to
        determine whether an eyelid is excessively open.

    :param maximum_eye_area_difference_ratio: A floating-point value
        between `0.0` and `1.0` representing the maximum allowed relative
        difference in visible eye areas.  This threshold helps determine
        if one eye is noticeably more open or closed than the other.

    :param forbid_closed_eyelid: Whether to disallow closed eyelids.  If
        `True`, an exception is raised if an eye is considered narrowed or
        closed.


    :raises AbnormalEyelidOpeningStateException: If an eyelid is
        considered closed or excessively open, and the corresponding check
        is enabled.

    :raises UnevenlyOpenEyelidException: If one eyelid is significantly
        more open than the other.
    """
    forbidden_states = set()
    if forbid_closed_eyelid:
        forbidden_states.add(constants.EyelidOpeningState.NARROWED_OR_CLOSED)
    if forbid_excessively_open_eyelid:
        forbidden_states.add(constants.EyelidOpeningState.WIDELY_OPEN)

    left_eye = face_features[constants.FaceFeature.LEFT_EYE]
    right_eye = face_features[constants.FaceFeature.RIGHT_EYE]

    # Check the openness of both eyelids.
    if forbidden_states:
        for side, eye, eyebrow_feature in (
            ('left', left_eye, constants.FaceFeature.LEFT_EYEBROW),
            ('right', right_eye, constants.FaceFeature.RIGHT_EYEBROW)
        ):
            eyelid_opening_state = detect_eyelid_opening_state(
                eye, face_features[eyebrow_feature],
                minimum_eyelid_openness_threshold=minimum_eyelid_openness_threshold,
                maximum_eyelid_openness_threshold=maximum_eyelid_openness_threshold
            )
            if eyelid_opening_state in forbidden_states:
                raise exceptions.AbnormalEyelidOpeningStateException(
                    f"Abnormal eyelid openness detected: The {side} eyelid is "
                    f"{eyelid_opening_state}.  Expected a normally open state."
                )

    # Check whether the 2 eyelids are evenly open (same area of the
    # visible part of the eyes).
    if forbid_unevenly_open_eyelid:
        left_eye_area = calculate_polygon_area(left_eye)
        right_eye_area = calculate_polygon_area(right_eye)
        eye_areas_relative_difference = calculate_relative_difference(left_eye_area, right_eye_area)

        if eye_areas_relative_difference > maximum_eye_area_difference_ratio:
            less_opened_eye, more_opened_eye = (
                ('right', 'left') if left_eye_area > right_eye_area
                else ('left', 'right')
            )
            logger.warning(
                "Eye openness imbalance detected: The relative difference in eye areas "
                f"is {eye_areas_relative_difference:.2f}, exceeding the allowed "
                f"threshold of {maximum_eye_area_difference_ratio:.2f}."
            )
            raise exceptions.UnevenlyOpenEyelidException(
                f"Significant eye openness imbalance: The {more_opened_eye} eyel "
                f"is noticeably more open than the {less_opened_eye} eye.  Allowed "
                f"maximum difference: {maximum_eye_area_difference_ratio:.2f}, but "
                f"detected: {eye_areas_relative_difference:.2f}."
            )


def split_line_by_angle(
        points: list[tuple[int, int]],
        maximum_angle: float
) -> list[list[tuple[int, int]]]:
    r"""
    Split a line into sub-lines where the angle between two consecutive
    segments exceeds the specified threshold.

    This function examines a sequence of 2D points forming a line and
    identifies points where the change in direction surpasses
    `maximum_angle`.  The line is then split at these points, producing
    multiple sub-lines.

    Example, given a line composed of points [P0, P1, P2, P3]:

    ```
        P0
        o           o P3
         \          |
          \         |
           \ 135°   | 90°
         P1 o-------o P2
    ```

    If `maximum_angle` is 100 degrees, the function splits the line
    into two sub-lines: [P0, P1] and [P1, P2, P3].


    :param points: A list of tuples `(x, y)` representing 2D points that
        form a connected line.

    :param maximum_angle: A positive float specifying the threshold angle
        (in degrees).  When the angle between two consecutive segments
        exceeds this value, the line is split at that point.


    :return: A list of sub-lines, where each sub-line is a list of 2D
        points.

    :raise ValueError: If `points` contains fewer than 3 elements.
    """
    if len(points) < 3:
        raise ValueError('The list must contain 3 or more points')

    vectors = build_vectors(points)
    vectors_angles = calculate_vectors_angles(vectors)

    # Compute split indices based on the angle threshold.
    split_indices = (
            [0]
            + [
                i + 1
                for i, angle in enumerate(vectors_angles)
                if abs(angle) >= maximum_angle
            ]
            + [len(points)]
    )

    # Use list comprehension to generate sub-lines.
    sub_lines = [
        points[start:end]
        for start, end in zip(split_indices, split_indices[1:])
        if start < end
    ]

    return sub_lines
