# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.0.0] - 2026-12-06

### Changed

- **Breaking:** The root package is `thelittlehackers`.
- **Breaking:** The exceptions derive from `ErrorCodeException` of
  `thelittlehackers-core` (1.6.0 or later).
- The library is released under the MIT license.
- `thelittlehackers-image-utility` is a declared dependency, and
  `tendkid-core` is no longer one.

## [2.0.1] - 2026-12-01

### Fixed

- Each eyelid requirement controls only its own check, on both eyes.
  `forbid_closed_eyelid` rejects a closed eye whatever the other
  requirements are, `forbid_excessively_open_eyelid` rejects a widely
  open eye, and `forbid_unevenly_open_eyelid` compares the areas of
  the eyes.  Before, turning off `forbid_closed_eyelid` disabled every
  eyelid check, the state of the left eye depended on
  `forbid_excessively_open_eyelid`, and the state of the right eye on
  `forbid_unevenly_open_eyelid`.

## [2.0.0] - 2026-12-01

### Changed

- `BiometricPassportPhoto` and `BiometricPassportPhoto.from_file` take
  an instance of `PhotoIdRequirements` as the argument
  `requirements`, instead of one argument for each requirement.  This
  is a breaking change: replace
  `from_file(path, forbid_open_mouth=False)` with
  `from_file(path, PhotoIdRequirements(forbid_open_mouth=False))`.
- The module `thelittlehackers.tools.photoidmagick.models` is renamed
  `thelittlehackers.tools.photoidmagick.photo`.  This is a breaking change:
  import `BiometricPassportPhoto` from the new module.  The module
  `models` now holds the models of `photoidmagick-common`.
- `photoidmagick-common` 1.2.0 with `PhotoIdRequirements` required.

## [1.3.2] - 2026-12-01

### Added

- `BiometricPassportPhoto.from_file` raises
  `UnreadablePictureException` (error code `unreadable_picture`) when
  the file is not an image that can be read.  A file that is missing
  or not readable still raises `FileNotFoundError` or
  `PermissionError`.

### Changed

- `BiometricPassportPhoto` raises `UnprocessablePictureException`
  (error code `unprocessable_picture`) when the features of the
  detected face cannot be analyzed, instead of a `ValueError`, a
  `KeyError`, or an `ArithmeticError`.
- `photoidmagick-common` with the error codes `unreadable_picture`
  and `unprocessable_picture` required.

## [1.3.1] - 2026-02-07

### Fixed

- Support PNG image file

## [1.3.0] - 2025-10-13

### Added

- Include nose bridge for face angle calculation
- Handle cases when the original photo does not contain enough space
  around the person’s face

### Changed

- Default padding applied around the detected face, compliant with ICAO 
  9303 international standard

## [1.2.4] - 2025-07-22

### Changed

- Integrate `dlib` v20.0

## [1.2.0] - 2023-03-25

### Changed

- Refactor packages

## [1.1.11] - 2023-02-21

### Fixed

- Fix the settings of thresholds to inner functions

## [1.1.10] - 2023-02-20

### Added

- Add configurable settings to detect the conformance of a photo to the requirements

## [1.1.6] - 2023-01-31

### Changed

- Replace Pipfile with Poetry

## [1.1.4] - 2021-08-30

### Changed

- Normalize path by collapsing redundant separators and up-level references
- Expand path with user’s home directory

## [1.1.2] - 2020-10-18

### Added

- Add debugging information

## [1.1.0] - 2020-10-18

### Added

- Option `allow-abnormally-open-eyelid` to allow face with eyelids way too open or too close

## [1.0.0] - 2020-08-20

### Added

- Option `allow-oblique-face` to allow oblique face
- Option `allow-open-mouth` to allow face with open mouth
- Option `allow-unevenly-open-eye` to allow face with the 2 eyelids not evenly open

