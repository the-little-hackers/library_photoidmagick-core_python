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

from typing import Any

from thelittlehackers.exceptions import ErrorCodeException

from thelittlehackers.tools.photoidmagick.constants import BiometricPassportPhotoErrorCode


class BiometricPassportPhotoException(ErrorCodeException):
    """
    Base class of biometric passport photo exceptions.
    """


class NoFaceDetectedException(BiometricPassportPhotoException):
    """
    Raised when no face has been detected in a photo
    """
    def __init__(self):
        super().__init__(
            "No face detected in the photo",
            BiometricPassportPhotoErrorCode.NO_FACE_DETECTED
        )


class MultipleFacesDetectedException(BiometricPassportPhotoException):
    """
    Raised when multiple faces have been detected in a photo.
    """
    def __init__(self, faces_count: int):
        super().__init__(
            "Only one face is allowed in a biometric passport photo; "
            f"{faces_count} found",
            BiometricPassportPhotoErrorCode.MULTIPLE_FACES_DETECTED
        )


class MissingFaceFeaturesException(BiometricPassportPhotoException):
    """
    Raised when some features are missing from the detected face.
    """
    def __init__(self, missing_face_features: list[Any]):
        super().__init__(
            f"Missing facial features: {', '.join(missing_face_features)}",
            BiometricPassportPhotoErrorCode.MISSING_FACE_FEATURES
        )


class ObliqueFacePoseException(BiometricPassportPhotoException):
    """
    Raised when the head is not facing the camera straight on.
    """
    def __init__(self, message: str):
        super().__init__(
            message,
            BiometricPassportPhotoErrorCode.OBLIQUE_FACE_POSE
        )


class MouthOpenOrSmilingException(BiometricPassportPhotoException):
    """
    Raised when the mouth is not closed or with a smile.
    """
    def __init__(self, message: str):
        super().__init__(
            message,
            BiometricPassportPhotoErrorCode.MOUTH_OPEN_OR_SMILING
        )


class AbnormalEyelidOpeningStateException(BiometricPassportPhotoException):
    """
    Raised when an eyelid is widely opened, narrowed or closed.
    """
    def __init__(self, message: str):
        super().__init__(
            message,
            BiometricPassportPhotoErrorCode.ABNORMAL_EYELID_OPENING_STATE
        )


class UnevenlyOpenEyelidException(BiometricPassportPhotoException):
    """
    Raised when an eyelid is more opened/closed than the other.
    """
    def __init__(self, message: str):
        super().__init__(
            message,
            BiometricPassportPhotoErrorCode.UNEVENLY_OPEN_EYELID
        )


class UnreadablePictureException(BiometricPassportPhotoException):
    """
    Raised when the file of a photo is not an image that can be read
    (e.g., a corrupted file, or a file that is not an image).
    """
    def __init__(self, message: str):
        super().__init__(
            message,
            BiometricPassportPhotoErrorCode.UNREADABLE_PICTURE
        )


class UnprocessablePictureException(BiometricPassportPhotoException):
    """
    Raised when a face is detected in a photo, but the features of this
    face cannot be analyzed (e.g., a face too distorted to measure its
    pose, or too close to an edge to be extracted).
    """
    def __init__(self, message: str):
        super().__init__(
            message,
            BiometricPassportPhotoErrorCode.UNPROCESSABLE_PICTURE
        )
