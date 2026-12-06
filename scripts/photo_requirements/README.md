# Tuning the Default Photo Requirements

Scripts to choose the default values of the photo requirements from
real pictures and human verdicts.  They use
[CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ),
which is restricted to non-commercial research and educational
purposes: **never commit its pictures, or the results derived from
them.**  The scripts write their results to the `results` directory,
which Git ignores.

Run them with the Python environment of this library.

| Script        | Purpose                                                                                   |
| ------------- | ----------------------------------------------------------------------------------------- |
| `measure.py`  | Run every picture through the library, and record its decision and the measured values.   |
| `analyze.py`  | Report the rejection reasons, the distributions of the values, and the effect of changes. |
| `review.py`   | Serve a local page to accept or reject pictures by hand.                                  |
| `evaluate.py` | Compare candidate values with the verdicts.                                               |
| `fit.py`      | Search the values that agree best with the verdicts of both review rounds.                |

## Usage

1. Measure the pictures (about 25 minutes for the 30,000 pictures on
   an Apple M2 Pro):

   ```shell
   python scripts/photo_requirements/measure.py --dataset ~/Downloads/CelebAMask-HQ
   ```

2. Review pictures that the current defaults reject, at
   <http://localhost:8765>:

   ```shell
   python scripts/photo_requirements/review.py --dataset ~/Downloads/CelebAMask-HQ
   ```

3. Evaluate candidate values (repeat `--candidate` for each value):

   ```shell
   python scripts/photo_requirements/evaluate.py --candidate maximum_face_alignment_deviation=0.55
   python scripts/photo_requirements/analyze.py --candidate maximum_face_alignment_deviation=0.55
   ```

4. Run the second review round, on the pictures that the candidate
   values would treat differently, by passing `--candidate` to
   `review.py`.

5. Search values with the verdicts of both rounds.  Pass the values
   used for the second round with `--first-suggestion`:

   ```shell
   python scripts/photo_requirements/fit.py --first-suggestion maximum_face_alignment_deviation=0.55
   ```

The "current" values that the scripts compare with are the defaults of
the installed version of `photoidmagick-common`.  Measure and review
with the same version.

## Results of December 2026

Measured with the defaults of `photoidmagick-common` 1.1.2, with 207
verdicts in the first round and 356 in the second.

| Requirement                               | 1.1.2  | Chosen |
| ----------------------------------------- | ------ | ------ |
| `minimum_eyelid_openness_threshold`       | 0.16   | 0.18   |
| `maximum_eyelid_openness_threshold`       | 0.55   | 0.9888 |
| `maximum_eye_area_difference_ratio`       | 0.08   | 0.18   |
| `maximum_face_perpendicularity_deviation` | 0.1    | 0.1    |
| `maximum_face_alignment_deviation`        | 0.14   | 0.55   |
| `maximum_rima_oris_lip_area_ratio`        | 0.05   | 0.8    |

- The share of accepted pictures goes from 13% to 65%.
- Among the pictures that 1.1.2 rejects, an estimated 94% of those to
  accept now pass, and 93% of those to reject are still rejected.
- No threshold catches the remaining pictures to reject without
  rejecting many good ones: turned or tilted heads, closed or lowered
  eyes, and eyes hidden by sunglasses or hair.  Closed eyes are the
  weakest point.
- The pictures are portraits of celebrities: the values remain to be
  confirmed with pictures taken by the users.
