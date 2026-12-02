# Face Verification Lab

**A local webcam app for one-to-one face verification.** Enroll your face, follow a short head-turn challenge, and see why each attempt passed or failed. Built with Python, OpenCV, and Pillow for Windows.

| Enroll | Verify | Review |
| --- | --- | --- |
| Capture five samples across different poses and lighting. | Look straight ahead, turn toward your own left or right shoulder, then return to center. | See **Hello there!** when both checks pass, or get a specific reason to retry. |

## Quick start

**Requirements:** Windows, Python 3.14 (tested on 3.14.3), and a webcam. In PowerShell, open the project folder and run:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py setup
.\.venv\Scripts\python.exe app.py check
```

Setup downloads the models and checks their SHA-256 hashes. The `check` command runs both models on blank images. After setup, the app works offline.

```powershell
.\.venv\Scripts\python.exe app.py enroll
```

Click the preview and press **Space** to capture each sample. Follow the pose prompts and take the last two samples in moderately dim light. A complete enrollment replaces the previous one.

```powershell
.\.venv\Scripts\python.exe app.py verify
```

Press **Space** to start. Hold each pose until the next prompt appears. You have 12 seconds to complete the challenge. Use **Space** to retry or **Esc** to close the preview.

## How it works

```mermaid
flowchart LR
    A["Webcam frame"] --> B["YuNet: detect one face"]
    B --> C["Align face and improve dim crops"]
    C --> D["SFace: 128-value embedding"]
    D --> E["Compare with enrollment"]
    F["Encrypted enrollment"] --> E
    E --> G["Check head-turn sequence"]
    G --> H["Show result and retry guidance"]
```

- **Detection and image quality.** YuNet locates faces and landmarks. The app checks for a single face with usable size and lighting. Capture requests 720p and falls back to 640×480. A bounded brightness and local contrast adjustment helps preserve detail in moderately dim crops. [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [OpenCV local contrast](https://docs.opencv.org/4.x/d6/db6/classcv_1_1CLAHE.html)
- **Face comparison.** SFace encodes the aligned face as a 128-value vector. The app uses the best cosine similarity across the five enrolled samples. The default threshold is **0.50**. The result panel shows the lowest measured similarity across the attempt. [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)
- **Experimental liveness.** The app measures nose position relative to the eyes. It requires consecutive matching frames while facing forward, turning in a randomly chosen direction, and returning to the starting pose.

## Evaluation

| Webcam trial | Observed outcome |
| --- | --- |
| Enrolled participant in normal light | Two initial passes at **0.824** and **0.827**. |
| Enrolled participant after moving the laptop | Timed out returning to center on the first try. The retry passed at **0.615**. |
| Another participant | Rejected at **0.116**. |
| Printed photo | Rejected twice at **0.365** and **0.368**. The photo was rejected again after a camera-processing update. |
| Phone photo and prerecorded video | Face detection or image quality blocked the examples tested. |
| Farther tested position | Passed at **0.507** in dim light and **0.680** in normal light. |
| Closer tested position | Rejected at **0.489** in dim light and passed at **0.533** in normal light. |
| Covered webcam | Reported **No face detected**. |

**What the trials showed.** Lighting could flip a result at the same distance, and a high similarity score could still end in a pose timeout. A separate offline comparison of six darkened variants of one portrait found small score increases in five examples after local contrast enhancement. All six already cleared the threshold with the previous method. [Public sample image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)

The webcam trials are a small set of observations. Motion from a moved photograph, a responsive replay, or a synthetic feed can fool the experimental liveness check. Dim light, extreme angles, and distant faces can cause genuine attempts to fail.

### Automated checks

The 23 tests cover matching, pose sequencing, dim-light preprocessing, camera failures, simulated multiple faces, result feedback, and encrypted enrollment storage.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v
.\.venv\Scripts\python.exe app.py check
```

## Local data

Webcam frames and in-progress samples stay in memory. The app saves only the enrollment vectors in `%LOCALAPPDATA%\FaceVerificationLab\enrollment.dpapi`, encrypted for the current Windows user with DPAPI. Other programs running as that user may be able to decrypt the file. Close the preview before running the deletion command. [Microsoft DPAPI documentation](https://learn.microsoft.com/en-us/windows/win32/api/dpapi/nf-dpapi-cryptprotectdata)

```powershell
.\.venv\Scripts\python.exe app.py delete
```

## Troubleshooting

| If you see | Try |
| --- | --- |
| **Camera unavailable** | Check Windows camera permissions and close other apps using the webcam. If you have more than one camera, add `--camera 1` to the enroll and verify commands. |
| **Face unclear**, **Face too small**, or **Lighting unclear** | Keep your whole face in frame, sit closer, and use even light from the front. |
| **Timed out waiting for a pose** | Face the camera at the start, turn toward your own shoulder, and hold until the next prompt. |
| **Missing or invalid model** | Run `app.py setup` and `app.py check` with the project’s Python executable. |
