"""Face matching, motion challenge, and user-scoped Windows storage."""

import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import tempfile


SAMPLE_COUNT = 5
VECTOR_SIZE = 128
DEFAULT_THRESHOLD = 0.50


def normalize(vector):
    """Convert an embedding to a unit vector so a dot product gives cosine similarity."""
    try:
        values = tuple(float(value) for value in vector)
    except (TypeError, OverflowError) as error:
        raise ValueError("Invalid face vector") from error
    length = math.hypot(*values)
    if not math.isfinite(length) or length == 0:
        raise ValueError("Invalid face vector")
    return tuple(value / length for value in values)


def cosine_score(candidate, samples):
    """Use the best score across the different views captured at enrollment."""
    return max(
        sum(a * b for a, b in zip(candidate, sample, strict=True))
        for sample in samples
    )


class Challenge:
    """Require a short sequence of matching faces in the requested poses."""

    def __init__(self, direction, started, threshold):
        self.direction = direction
        self.deadline = started + 12
        self.threshold = threshold
        self.stage = 0
        self.center_pose = 0.0
        self.hold_start = None
        self.hold_frames = 0
        self.result = None

    @property
    def side(self):
        # The camera sees the tester's left on the right of the unmirrored image.
        return "left" if self.direction == 1 else "right"

    @property
    def prompt(self):
        return ("Look straight at the camera", f"Turn to your {self.side}",
                "Return to center")[self.stage]

    def guidance(self, now):
        if self.hold_frames:
            hint = "Hold steady"
        else:
            hint = ("Face the webcam", f"Point your nose toward your {self.side} shoulder",
                    "Face the webcam again")[self.stage]
        return f"{hint} | {max(0, math.ceil(self.deadline - now))}s left"

    def reject(self, reason):
        self.result = reason
        return reason

    def _reset_hold(self):
        self.hold_start = None
        self.hold_frames = 0

    def observe(self, now, pose, score):
        if self.result is not None:
            return self.result
        if now >= self.deadline:
            pose_name = ("center", f"{self.side} turn", "return to center")[self.stage]
            return self.reject(f"Timed out waiting for {pose_name}")
        if not math.isfinite(score) or score < self.threshold:
            return self.reject("Face not recognized")
        if not math.isfinite(pose):
            return self.reject("Face position unavailable")

        displacement = pose - self.center_pose
        if self.stage == 1:
            target = self.direction * displacement >= 0.12
        else:
            target = abs(displacement) <= 0.085
        if not target:
            self._reset_hold()
            return None

        if self.hold_start is None:
            self.hold_start = now
        self.hold_frames += 1
        if self.hold_frames < 3 or now - self.hold_start < 0.25:
            return None

        if self.stage == 2:
            self.result = "Face recognized"
            return self.result
        if self.stage == 0:
            self.center_pose = pose
        self.stage += 1
        self._reset_hold()
        return None


class DataBlob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.c_void_p)]


def dpapi_transform(data, *, encrypt):
    """Call Windows DPAPI with current-user scope and no interactive prompts."""
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    function = crypt32.CryptProtectData if encrypt else crypt32.CryptUnprotectData
    function.argtypes = [
        ctypes.POINTER(DataBlob), wintypes.LPCWSTR if encrypt else ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(DataBlob),
    ]
    function.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    buffer = ctypes.create_string_buffer(data)
    source = DataBlob(len(data), ctypes.addressof(buffer))
    output = DataBlob()
    forbid_ui = 1
    if not function(ctypes.byref(source), None, None, None, None, forbid_ui,
                    ctypes.byref(output)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(output.data, output.size)
    finally:
        kernel32.LocalFree(output.data)


def validate_samples(samples):
    if not isinstance(samples, list) or len(samples) != SAMPLE_COUNT:
        raise ValueError("Invalid number of enrollment samples")
    if any(not isinstance(vector, (list, tuple)) or len(vector) != VECTOR_SIZE
           for vector in samples):
        raise ValueError("Invalid enrollment vector size")
    return [normalize(vector) for vector in samples]


class TemplateStore:
    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        try:
            with self.path.open("rb") as file:
                ciphertext = file.read(65537)
        except FileNotFoundError:
            return None
        if not ciphertext or len(ciphertext) > 65536:
            raise ValueError("Invalid enrollment file size")
        record = json.loads(dpapi_transform(ciphertext, encrypt=False))
        if not isinstance(record, dict) or record.get("format") != "sface-2021dec-v1":
            raise ValueError("Unsupported enrollment format")
        return validate_samples(record.get("vectors"))

    def save(self, vectors):
        payload = json.dumps(
            {"format": "sface-2021dec-v1", "vectors": validate_samples(vectors)},
            allow_nan=False,
        ).encode("utf-8")
        ciphertext = dpapi_transform(payload, encrypt=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The previous enrollment stays usable until the replacement is written.
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=self.path.parent, prefix=".enrollment-", delete=False
        ) as file:
            temporary_path = Path(file.name)
            try:
                file.write(ciphertext)
                file.flush()
                os.fsync(file.fileno())
                file.close()
                os.replace(temporary_path, self.path)
            finally:
                file.close()
                temporary_path.unlink(missing_ok=True)

    def delete(self):
        self.path.unlink(missing_ok=True)
