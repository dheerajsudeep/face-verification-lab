"""Run the local Windows face-verification lab from PowerShell."""

import argparse
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import secrets
import sys
import tempfile
import time
from urllib.request import urlopen

from face_lab import Challenge, DEFAULT_THRESHOLD, SAMPLE_COUNT, TemplateStore
from face_lab import VECTOR_SIZE, cosine_score, normalize


MODEL_DIR = Path(__file__).resolve().parent / "models"
MODELS = (
    ("face_detection_yunet", "face_detection_yunet_2023mar.onnx", 232589,
     "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    ("face_recognition_sface", "face_recognition_sface_2021dec.onnx", 38696353,
     "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
)
WINDOW = "Face Verification Lab"
BLUR_WARNING = "Face blurry - hold steady"
MAX_PROCESSING_EDGE = 960
PREVIEW_COLOR = (245, 205, 115)
RESULT_PASS_COLOR = (150, 220, 100)
RESULT_FAIL_COLOR = (130, 155, 255)
ENROLLMENT_POSES = (
    "Look straight ahead in even light",
    "Turn slightly to your right",
    "Turn slightly to your left",
    "Face forward in slightly dimmer light",
    "Keep the dimmer light and tilt slightly",
)
ENROLLMENT_POSE_RANGES = (
    (-0.085, 0.085),
    (-0.35, -0.10),
    (0.10, 0.35),
    (-0.085, 0.085),
    (-0.25, 0.25),
)


def matches_file(path, size, checksum):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == checksum


def download_models():
    MODEL_DIR.mkdir(exist_ok=True)
    for family, filename, size, checksum in MODELS:
        destination = MODEL_DIR / filename
        if matches_file(destination, size, checksum):
            print(f"Already verified {filename}")
            continue
        sources = (
            f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/{family}/{filename}",
            f"https://huggingface.co/opencv/{family}/resolve/main/{filename}",
        )
        failures = []
        for url in sources:
            with tempfile.NamedTemporaryFile(dir=MODEL_DIR, delete=False) as file:
                temporary_path = Path(file.name)
                try:
                    digest = hashlib.sha256()
                    received = 0
                    with urlopen(url, timeout=30) as response:
                        while chunk := response.read(65536):
                            received += len(chunk)
                            if received > size:
                                raise ValueError("Download exceeds the expected size")
                            digest.update(chunk)
                            file.write(chunk)
                    if received != size or digest.hexdigest() != checksum:
                        raise ValueError("Model size or SHA-256 does not match")
                    file.close()
                    os.replace(temporary_path, destination)
                    print(f"Downloaded and verified {filename}")
                    break
                except (OSError, ValueError) as error:
                    failures.append(str(error))
                finally:
                    file.close()
                    temporary_path.unlink(missing_ok=True)
        else:
            raise ValueError(f"Could not download {filename}. {' / '.join(failures)}")


class Vision:
    def __init__(self, cv):
        self.cv = cv
        paths = []
        for _, filename, size, checksum in MODELS:
            path = MODEL_DIR / filename
            if not matches_file(path, size, checksum):
                raise ValueError(f"Missing or invalid {filename}. Run app.py setup.")
            paths.append(str(path))
        self.detector = cv.FaceDetectorYN.create(paths[0], "", (640, 480), 0.65, 0.3, 5000)
        self.recognizer = cv.FaceRecognizerSF.create(paths[1], "")

    def find_faces(self, frame):
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        return [] if faces is None else faces

    def enhance_dim_crop(self, crop, brightness):
        # Adjust luminance while retaining the original color channels.
        luminance, red_chroma, blue_chroma = self.cv.split(
            self.cv.cvtColor(crop, self.cv.COLOR_BGR2YCrCb)
        )
        lifted = self.cv.convertScaleAbs(luminance, alpha=min(1.5, 90 / brightness))
        equalized = self.cv.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lifted)
        strength = 0.35 * (90 - brightness) / 45
        luminance = self.cv.addWeighted(lifted, 1 - strength, equalized, strength, 0)
        return self.cv.cvtColor(self.cv.merge((luminance, red_chroma, blue_chroma)),
                                self.cv.COLOR_YCrCb2BGR)

    def inspect(self, frame, faces, *, enrolling):
        if len(faces) > 1:
            return "Multiple faces detected", None
        if len(faces) == 0:
            return "No face detected", None

        face = faces[0]
        if len(face) != 15 or any(not math.isfinite(value) for value in face):
            return "Face position unavailable", None
        x, y, width, height = map(int, face[:4])
        frame_height, frame_width = frame.shape[:2]
        if face[14] < 0.85:
            return "Face unclear - face the webcam in even light", None
        if min(width, height) < (72 if enrolling else 64):
            return "Face too small - move closer", None
        if x < 0 or y < 0 or x + width > frame_width or y + height > frame_height:
            return "Face partly out of frame - center yourself", None
        gray = self.cv.cvtColor(frame[y:y + height, x:x + width], self.cv.COLOR_BGR2GRAY)
        brightness = gray.mean()
        if not 45 <= brightness <= 220:
            return "Lighting unclear - adjust the light", None
        # Keep a sharpness floor for saved samples. Verification can use a softer
        # image when its landmarks and identity match are still usable.
        if enrolling and self.cv.Laplacian(gray, self.cv.CV_64F).var() < 25:
            return BLUR_WARNING, None

        eye_one, eye_two = float(face[4]), float(face[6])
        eye_span = abs(eye_one - eye_two)
        if eye_span < 12:
            return "Face position unavailable", None
        # Nose displacement relative to the eyes estimates horizontal head turn.
        pose = (float(face[8]) - (eye_one + eye_two) / 2) / eye_span
        aligned = self.recognizer.alignCrop(frame, face)
        if brightness < 90:
            aligned = self.enhance_dim_crop(aligned, brightness)
        vector = normalize(self.recognizer.feature(aligned).reshape(-1))
        if len(vector) != VECTOR_SIZE:
            raise ValueError("Unexpected size of the face vector")
        return None, (pose, vector)


def open_camera(cv, index):
    for backend in (cv.CAP_DSHOW, cv.CAP_MSMF):
        camera = cv.VideoCapture(index, backend)
        try:
            if camera.isOpened():
                for width, height in ((1280, 720), (640, 480)):
                    try:
                        camera.set(cv.CAP_PROP_FRAME_WIDTH, width)
                        camera.set(cv.CAP_PROP_FRAME_HEIGHT, height)
                        ok, frame = camera.read()
                        if ok and frame is not None and frame.size:
                            return camera, frame
                    except cv.error:
                        # Some camera drivers reject an unsupported mode.
                        continue
        except cv.error:
            # An opened handle can still fail to deliver a usable image.
            pass
        camera.release()
    raise ValueError("Camera unavailable. Check Windows camera permissions and close other camera apps.")


@lru_cache(maxsize=16)
def preview_font(size, bold):
    from PIL import ImageFont

    font_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    filename = "segoeuib.ttf" if bold else "segoeui.ttf"
    try:
        return ImageFont.truetype(str(font_dir / filename), size)
    except OSError:
        return ImageFont.load_default(size=size)


@lru_cache(maxsize=32)
def preview_footer(title, status, detail, accent):
    from PIL import Image, ImageDraw
    import numpy as np

    image = Image.new("RGB", (640, 111), (24, 24, 24))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 639, 3), fill=accent[::-1])
    for text, baseline, size, bold, color in (
        (title, 34, 24, True, accent[::-1]),
        (status, 62, 18, False, (245, 245, 245)),
        (detail, 88, 16, False, (199, 199, 199)),
    ):
        if text:
            font = preview_font(size, bold)
            text_width = font.getlength(text)
            if text_width > 612:
                font = preview_font(int(size * 612 / text_width), bold)
            draw.text((14, baseline), text, font=font, fill=color, anchor="ls")
    return np.asarray(image)[:, :, ::-1]  # OpenCV expects BGR.


def show_preview(cv, frame, faces, title, status, *, accent=PREVIEW_COLOR, detail=None):
    # Copy the preview so these annotations never enter the recognition model.
    preview = frame.copy()
    for face in faces:
        if not all(math.isfinite(value) for value in face[:4]):
            continue
        x, y, width, height = map(int, face[:4])
        cv.rectangle(preview, (x, y), (x + width, y + height), (80, 205, 245), 2)
    if preview.shape[1] != 640:
        width = 640
        height = round(preview.shape[0] * width / preview.shape[1])
        interpolation = cv.INTER_AREA if preview.shape[1] > width else cv.INTER_LINEAR
        preview = cv.resize(preview, (width, height), interpolation=interpolation)
    preview = cv.vconcat((preview, preview_footer(title, status, detail, accent)))
    cv.imshow(WINDOW, preview)
    return cv.waitKey(1) & 0xFF


def enrollment_problem(pose, vector, pending):
    if pending and cosine_score(vector, pending[:1]) < DEFAULT_THRESHOLD:
        return "Face does not match the first sample"
    lower, upper = ENROLLMENT_POSE_RANGES[len(pending)]
    if not lower <= pose <= upper:
        return "Adjust your pose in the direction shown"
    return None


def result_hint(result, problem):
    if problem and problem != result:
        return problem
    if result == "Face recognized":
        return "Face match and head-turn check passed."
    if result == "Face not recognized":
        return "Face the camera in even light and try again."
    if result.startswith("Timed out"):
        return "Hold each pose until the next prompt."
    if result == "Multiple faces detected":
        return "Keep just one face in view before trying again."
    if problem:
        return "Adjust your position or lighting before trying again."
    return "Your face is back in view. You can try again."


def webcam_session(cv, vision, store, samples, camera_index, threshold):
    enrolling = samples is None
    pending = []
    next_sample_at = 0
    challenge = None
    last_result = None
    weakest_score = None
    camera, first_frame = open_camera(cv, camera_index)
    try:
        while True:
            if first_frame is None:
                ok, frame = camera.read()
            else:
                ok, frame = True, first_frame
                first_frame = None
            if not ok or frame is None or not frame.size:
                if challenge is not None:
                    challenge.reject("Camera unavailable")
                raise ValueError("Camera unavailable. The camera stopped sending frames.")
            height, width = frame.shape[:2]
            if max(width, height) > MAX_PROCESSING_EDGE:
                scale = MAX_PROCESSING_EDGE / max(width, height)
                frame = cv.resize(frame, (round(width * scale), round(height * scale)),
                                  interpolation=cv.INTER_AREA)

            faces = vision.find_faces(frame)
            problem, observation = vision.inspect(frame, faces, enrolling=enrolling)
            if enrolling and observation is not None:
                problem = enrollment_problem(*observation, pending)
            ready = problem is None
            accent, detail = PREVIEW_COLOR, None
            if enrolling:
                title = f"Sample {len(pending) + 1}/{SAMPLE_COUNT} - {ENROLLMENT_POSES[len(pending)]}"
                if time.monotonic() < next_sample_at:
                    status = "Change your pose or lighting for the next sample"
                else:
                    status = problem or "Space to capture this sample | Esc to cancel"
            else:
                title = f"Verification | Similarity threshold {threshold:.2f}"
                if challenge is not None:
                    now = time.monotonic()
                    if problem:
                        last_result = challenge.reject(problem)
                    else:
                        pose, vector = observation
                        score = cosine_score(vector, samples)
                        weakest_score = score if weakest_score is None else min(weakest_score, score)
                        last_result = challenge.observe(now, pose, score)
                    if last_result is not None:
                        score_note = (f" (lowest similarity {weakest_score:.3f})"
                                      if weakest_score is not None else "")
                        print(last_result + score_note, flush=True)
                        challenge = None
                if challenge is not None:
                    title = challenge.prompt
                    status = challenge.guidance(now)
                elif last_result is not None:
                    title = last_result
                    status = result_hint(last_result, problem)
                    accent = RESULT_FAIL_COLOR
                    if last_result == "Face recognized":
                        title = f"Hello there! {last_result}"
                        accent = RESULT_PASS_COLOR
                    elif last_result == "Face not recognized":
                        title = f"Stranger danger! {last_result}"
                    detail = "Last attempt"
                    if weakest_score is not None:
                        detail += f" | Lowest similarity {weakest_score:.3f}"
                    detail += " | Space to retry" if ready else " | Esc to close"
                else:
                    status = problem or "Press Space to start | Esc to close"

            key = show_preview(cv, frame, faces, title, status, accent=accent, detail=detail)
            if key in (27, ord("q")) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
                return
            if key != ord(" ") or not ready:
                continue
            if enrolling:
                if time.monotonic() < next_sample_at:
                    continue
                pending.append(observation[1])
                next_sample_at = time.monotonic() + 1
                if len(pending) == SAMPLE_COUNT:
                    store.save(pending)
                    print("Enrollment saved. Run app.py verify to start an attempt.")
                    return
            elif challenge is None:
                last_result = None
                weakest_score = None
                challenge = Challenge(secrets.choice((-1, 1)), time.monotonic(), threshold)
    finally:
        camera.release()
        cv.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Experimental local webcam face verification.")
    parser.add_argument("command", choices=("setup", "check", "enroll", "verify", "delete"))
    parser.add_argument("--camera", type=int, default=0, help="Camera number (default 0).")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"Verification similarity threshold (default {DEFAULT_THRESHOLD}).")
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("--camera must be zero or higher")
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be greater than 0 and at most 1")
    if os.name != "nt":
        parser.error("This app uses Windows DPAPI for enrollment storage")

    try:
        if args.command == "setup":
            download_models()
            return 0
        if args.command != "check":
            directory = Path(os.environ["LOCALAPPDATA"]) / "FaceVerificationLab"
            store = TemplateStore(directory / "enrollment.dpapi")
            if args.command == "delete":
                store.delete()
                print("Enrollment is deleted.")
                return 0
            samples = store.load() if args.command == "verify" else None
            if args.command == "verify" and samples is None:
                raise ValueError("No face enrolled. Run app.py enroll first.")

        import cv2 as cv

        vision = Vision(cv)
        if args.command == "check":
            import numpy as np

            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            if len(vision.find_faces(frame)):
                raise ValueError("Detector unexpectedly found a face in a blank frame")
            crop = np.zeros((112, 112, 3), dtype=np.uint8)
            vector = normalize(vision.recognizer.feature(crop).reshape(-1))
            if len(vector) != VECTOR_SIZE:
                raise ValueError("Unexpected size of the face vector")
            print("OpenCV loaded both models and ran inference on blank images.")
            return 0

        webcam_session(cv, vision, store, samples, args.camera, args.threshold)
        return 0
    except ImportError:
        print("App dependencies unavailable. Install requirements.txt in the project environment.",
              file=sys.stderr)
    except (KeyError, OSError, ValueError, RuntimeError) as error:
        print(f"Stopped - {error}", file=sys.stderr)
    except KeyboardInterrupt:
        print("Stopped.")
        return 130
    except Exception as error:
        # The OpenCV extension raises its own exception type for backend and model errors.
        if type(error).__module__ != "cv2":
            raise
        print(f"Stopped - OpenCV error: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
