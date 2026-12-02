from contextlib import redirect_stdout
from io import StringIO
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import app
from app import Vision, webcam_session
from face_lab import Challenge, TemplateStore, cosine_score, normalize


class VisionQualityTests(unittest.TestCase):
    def test_dim_crop_is_brightened_before_feature_extraction(self):
        import cv2
        import numpy as np

        frame = np.full((160, 160, 3), 60, dtype=np.uint8)
        face = [30, 25, 100, 110, 61, 62, 99, 62, 80, 80, 66, 100, 94, 100, 0.99]
        vision = Vision.__new__(Vision)
        vision.cv = cv2
        vision.recognizer = Mock()
        crop = np.full((112, 112, 3), 55, dtype=np.uint8)
        crop[:, np.arange(112) // 14 % 2 == 1] = 65
        vision.recognizer.alignCrop.return_value = crop
        vision.recognizer.feature.return_value = np.ones(128, dtype=np.float32)

        self.assertIsNone(vision.inspect(frame, [face], enrolling=False)[0])
        processed = vision.recognizer.feature.call_args.args[0]
        self.assertGreaterEqual(processed.mean(), 90)
        self.assertLess(processed.mean(), 105)
        self.assertGreater(processed.std(), 8)
        self.assertEqual(crop.mean(), 60)
        frame.fill(25)
        self.assertEqual(vision.inspect(frame, [face], enrolling=False)[0],
                         "Lighting unclear - adjust the light")
        vision.recognizer.feature.assert_called_once()

    def test_borderline_distant_face_uses_verification_size_floor(self):
        import cv2
        import numpy as np

        frame = np.full((120, 120, 3), 120, dtype=np.uint8)
        face = [26, 24, 66, 68, 45, 50, 71, 50, 58, 61, 49, 74, 67, 74, 0.99]
        vision = Vision.__new__(Vision)
        vision.cv = cv2
        vision.recognizer = Mock()
        vision.recognizer.alignCrop.return_value = frame
        vision.recognizer.feature.return_value = np.ones(128, dtype=np.float32)

        self.assertIsNone(vision.inspect(frame, [face], enrolling=False)[0])
        self.assertEqual(vision.inspect(frame, [face], enrolling=True)[0],
                         "Face too small - move closer")
        self.assertIs(vision.recognizer.feature.call_args.args[0], frame)
        face[2] = 63
        self.assertEqual(vision.inspect(frame, [face], enrolling=False)[0],
                         "Face too small - move closer")

    def test_soft_webcam_image_reaches_verification_but_not_enrollment(self):
        import cv2
        import numpy as np

        frame = np.full((160, 160, 3), 110, dtype=np.uint8)
        cv2.ellipse(frame, (80, 80), (33, 43), 0, 0, 360, (160, 160, 160), -1)
        frame = cv2.GaussianBlur(frame, (25, 25), 6)
        face = np.array([30, 25, 100, 110, 61, 62, 99, 62, 80, 80,
                         66, 100, 94, 100, 0.99], dtype=np.float32)
        vision = Vision.__new__(Vision)
        vision.cv = cv2
        vision.recognizer = Mock()
        vision.recognizer.alignCrop.return_value = frame
        vision.recognizer.feature.return_value = np.ones(128, dtype=np.float32)

        problem, observation = vision.inspect(frame, [face], enrolling=False)
        self.assertIsNone(problem)
        self.assertEqual(observation[0], 0)
        self.assertEqual(vision.inspect(frame, [face], enrolling=True),
                         ("Face blurry - hold steady", None))


class MatchingTests(unittest.TestCase):
    def test_normalizes_vectors_and_returns_best_similarity(self):
        self.assertAlmostEqual(
            cosine_score(normalize([3, 4]), [normalize([-1, 0]), normalize([0, 1])]),
            0.8,
        )

    def test_rejects_zero_and_nonfinite_vectors(self):
        for vector in ([0, 0], [1, math.nan], [math.inf, 0]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                normalize(vector)


class EnrollmentTests(unittest.TestCase):
    def test_rejects_different_person_during_enrollment(self):
        first = normalize([1, 0])
        other = normalize([0, 1])
        self.assertEqual(
            app.enrollment_problem(-0.15, other, [first]),
            "Face does not match the first sample",
        )

    def test_requires_different_views_at_the_angle_prompts(self):
        first = normalize([1, 0])
        self.assertIsNotNone(app.enrollment_problem(0, first, [first]))
        self.assertIsNone(app.enrollment_problem(-0.15, first, [first]))
        self.assertIsNotNone(app.enrollment_problem(-0.15, first, [first, first]))
        self.assertIsNone(app.enrollment_problem(0.15, first, [first, first]))


class ChallengeTests(unittest.TestCase):
    def test_turn_prompt_uses_the_testers_own_left_and_right(self):
        for direction, side in ((1, "left"), (-1, "right")):
            with self.subTest(side=side):
                challenge = Challenge(direction, 0, 0.5)
                for now in (0.2, 0.4, 0.6):
                    challenge.observe(now, 0, 0.9)
                self.assertEqual(challenge.prompt, f"Turn to your {side}")
                self.assertIn(f"your {side} shoulder", challenge.guidance(0.6))

    def test_turn_is_measured_from_the_attempts_center_pose(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                challenge = Challenge(direction, 0, 0.5)
                center = -direction * 0.065
                turn = center + direction * 0.13
                poses = [center] * 3 + [turn] * 3 + [center] * 3
                for index, pose in enumerate(poses[:-1]):
                    self.assertIsNone(challenge.observe(index * 0.2, pose, 0.9))
                self.assertEqual(challenge.observe(1.6, poses[-1], 0.9), "Face recognized")

    def test_center_timeout_names_the_missing_pose(self):
        challenge = Challenge(1, 0, 0.5)
        self.assertIsNone(challenge.observe(9, 0.2, 0.9))
        self.assertEqual(challenge.observe(12, 0.2, 0.9), "Timed out waiting for center")

    def test_match_requires_center_requested_turn_and_return(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                challenge = Challenge(direction, 0, 0.5)
                poses = [0.0] * 3 + [direction * 0.20] * 3 + [0.0] * 3
                for index, pose in enumerate(poses[:-1]):
                    self.assertIsNone(challenge.observe(index * 0.2, pose, 0.8))
                self.assertEqual(challenge.observe(1.6, poses[-1], 0.8), "Face recognized")

    def test_wrong_turn_and_static_face_time_out(self):
        for pose in (0.0, -0.22):
            challenge = Challenge(1, 0, 0.5)
            for index in range(3):
                challenge.observe(index * 0.2, 0, 0.8)
            self.assertIsNone(challenge.observe(1, pose, 0.8))
            self.assertEqual(challenge.observe(12, pose, 0.8), "Timed out waiting for left turn")

    def test_weak_match_during_turn_rejects_attempt(self):
        challenge = Challenge(-1, 0, 0.5)
        for index in range(3):
            challenge.observe(index * 0.2, 0, 0.8)
        self.assertEqual(challenge.observe(0.6, -0.2, 0.49), "Face not recognized")
        self.assertEqual(challenge.observe(0.8, -0.2, 0.8), "Face not recognized")

    def test_camera_and_multiple_face_failures_are_terminal(self):
        for reason in ("Camera unavailable", "Multiple faces detected"):
            challenge = Challenge(1, 0, 0.5)
            challenge.reject(reason)
            self.assertEqual(challenge.observe(0.1, 0, 0.9), reason)

    def test_invalid_score_cannot_pass(self):
        challenge = Challenge(-1, 0, 0.5)
        self.assertEqual(challenge.observe(0.1, 0, math.inf), "Face not recognized")


class WebcamWorkflowTests(unittest.TestCase):
    def test_camera_tries_standard_resolution_if_hd_has_no_frame(self):
        frame = Mock(size=1)
        camera = Mock()
        camera.read.side_effect = [(False, None), (True, frame)]
        cv = Mock()
        cv.VideoCapture.return_value = camera
        self.assertEqual(app.open_camera(cv, 0), (camera, frame))
        self.assertEqual([call.args[1] for call in camera.set.call_args_list],
                         [1280, 720, 640, 480])
        cv.VideoCapture.assert_called_once()

    def test_verification_completes_all_three_pose_prompts(self):
        frame = Mock(shape=(480, 640, 3), size=1)
        camera = Mock()
        camera.read.return_value = True, frame
        display = Mock()
        display.getWindowProperty.return_value = 1
        vector = normalize([1, 0])
        vision = Mock()
        vision.inspect.side_effect = (
            [(None, (0, vector))] * 4
            + [(None, (0.2, vector))] * 3
            + [(None, (0, vector))] * 3
        )
        console = StringIO()
        with (
            patch("app.open_camera", return_value=(camera, frame)),
            patch("app.show_preview", side_effect=[ord(" ")] + [0] * 8 + [27]) as preview,
            patch("app.secrets.choice", return_value=1),
            patch("app.time.monotonic", side_effect=[index * 0.2 for index in range(10)]),
            redirect_stdout(console),
        ):
            webcam_session(display, vision, None, [vector], 0, 0.5)
        self.assertEqual(preview.call_args_list[3].args[3], "Turn to your left")
        self.assertEqual(preview.call_args_list[6].args[3], "Return to center")
        self.assertEqual(preview.call_args.args[3:5],
                         ("Hello there! Face recognized", "Face match and head-turn check passed."))
        self.assertEqual(preview.call_args.kwargs["accent"], app.RESULT_PASS_COLOR)
        self.assertIn("Lowest similarity 1.000", preview.call_args.kwargs["detail"])
        self.assertEqual(console.getvalue().splitlines(),
                         ["Face recognized (lowest similarity 1.000)"])

    def test_failed_match_shows_a_distinct_result_and_retry_hint(self):
        frame = Mock(shape=(480, 640, 3), size=1)
        camera = Mock()
        camera.read.return_value = True, frame
        display = Mock()
        display.getWindowProperty.return_value = 1
        vision = Mock()
        vision.inspect.return_value = None, (0, normalize([0, 1]))
        console = StringIO()
        with (
            patch("app.open_camera", return_value=(camera, frame)),
            patch("app.show_preview", side_effect=[ord(" "), 27]) as preview,
            redirect_stdout(console),
        ):
            webcam_session(display, vision, None, [normalize([1, 0])], 0, 0.5)
        self.assertEqual(preview.call_args.args[3], "Stranger danger! Face not recognized")
        self.assertIn("even light", preview.call_args.args[4])
        self.assertEqual(preview.call_args.kwargs["accent"], app.RESULT_FAIL_COLOR)
        self.assertEqual(console.getvalue().splitlines(),
                         ["Face not recognized (lowest similarity 0.000)"])

    def test_falls_back_when_first_open_camera_produces_no_frames(self):
        frame = Mock(size=1)
        failed = Mock()
        failed.read.return_value = False, None
        working = Mock()
        working.read.return_value = True, frame
        cv = Mock()
        cv.VideoCapture.side_effect = [failed, working]
        self.assertEqual(app.open_camera(cv, 0), (working, frame))
        failed.release.assert_called_once()
        working.release.assert_not_called()

    def test_multiple_faces_stop_a_started_attempt(self):
        vision = Vision.__new__(Vision)
        vector = normalize([1, 0])

        class Frame:
            shape = (480, 640, 3)
            size = 1

        class Camera:
            released = False

            def read(self):
                return True, Frame()

            def release(self):
                self.released = True

        class Display:
            WND_PROP_VISIBLE = 4

            def getWindowProperty(self, *_):
                return 1

            def destroyAllWindows(self):
                pass

        camera = Camera()
        real_inspect = vision.inspect
        vision.inspect = lambda frame, faces, *, enrolling: (
            (None, (0, vector)) if len(faces) == 1 else real_inspect(frame, faces, enrolling=enrolling)
        )
        with (
            patch.object(vision, "find_faces", create=True, side_effect=[[None], [None, None]]),
            patch("app.open_camera", return_value=(camera, Frame())),
            patch("app.show_preview", side_effect=[ord(" "), 27]) as preview,
            redirect_stdout(StringIO()),
        ):
            webcam_session(Display(), vision, None, [vector], 0, 0.5)
        self.assertEqual(preview.call_args.args[3], "Multiple faces detected")
        self.assertTrue(camera.released)

    def test_camera_read_failure_during_attempt_releases_camera(self):
        class Camera:
            released = False

            def read(self):
                return False, None

            def release(self):
                self.released = True

        class Display:
            WND_PROP_VISIBLE = 4

            def getWindowProperty(self, *_):
                return 1

            def destroyAllWindows(self):
                pass

        camera = Camera()
        frame = Mock(shape=(480, 640, 3), size=1)
        vector = normalize([1, 0])
        vision = Vision.__new__(Vision)
        with (
            patch.object(vision, "find_faces", return_value=[None]),
            patch.object(vision, "inspect", return_value=(None, (0, vector))),
            patch("app.open_camera", return_value=(camera, frame)),
            patch("app.show_preview", return_value=ord(" ")),
            self.assertRaisesRegex(ValueError, "Camera unavailable"),
        ):
            webcam_session(Display(), vision, None, [vector], 0, 0.5)
        self.assertTrue(camera.released)


@unittest.skipUnless(os.name == "nt", "Requires Windows DPAPI")
class StorageTests(unittest.TestCase):
    def test_persistent_encrypted_enrollment_replace_and_delete(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "enrollment.dpapi"
            store = TemplateStore(path)
            first = [normalize([1, *([0] * 127)])] * 5
            second = [normalize([-1, *([0] * 127)])] * 5
            self.assertIsNone(store.load())
            store.save(first)
            self.assertNotIn(b'"vectors"', path.read_bytes())
            self.assertEqual(TemplateStore(path).load(), first)
            with self.assertRaises(ValueError):
                store.save(second[:1])
            self.assertEqual(store.load(), first)
            store.save(second)
            self.assertEqual(TemplateStore(path).load(), second)
            store.delete()
            store.delete()
            self.assertIsNone(TemplateStore(path).load())

    def test_corrupted_template_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "enrollment.dpapi"
            path.write_bytes(b"not a protected enrollment")
            with self.assertRaises(OSError):
                TemplateStore(path).load()


if __name__ == "__main__":
    unittest.main()
