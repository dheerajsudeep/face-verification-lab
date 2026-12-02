# Face Verification Lab for Windows

This Python app lets you enroll your face and run a verification experiment from your Windows desktop. It uses a webcam, two pretrained OpenCV models, and a short head-turn prompt. It never signs you in to Windows.

## Laptop and Windows findings

The computer reports **Windows 11 Home 25H2 (build 26200)**, an **HP 15-dy1xxx**, an **HP TrueVision HD Camera**, and **Python 3.14.3**. Windows lists no additional camera or biometric device. The built-in webcam appears to be a standard color (RGB) camera. You confirmed that Windows reports it could not find a camera compatible with Windows Hello Face, and that you sign in with a **Microsoft account**.

## Set up and run

Open PowerShell in this project folder. OpenCV and the two model files were installed in this workspace during verification. You can skip directly to enrollment if you are running here. On a fresh copy, run these setup commands first.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py setup
.\.venv\Scripts\python.exe app.py check
```

The setup commands download the Python packages and public model files. The model setup checks both files against their published SHA-256 digests. The `check` command runs both models on blank images. Enrollment, verification, and deletion work offline.

### Enroll

```powershell
.\.venv\Scripts\python.exe app.py enroll
```

Click the preview window so it receives your keystrokes. Follow the five pose and lighting prompts and press **Space** once for each good sample. The app checks that your pose matches the prompt and compares subsequent samples with your first one. Take the last two samples in moderately dim light with your face still visible. Turn only slightly, keep both eyes visible, and avoid backlighting. **Esc** or closing the window cancels. Running `enroll` again replaces your enrollment only after all five new samples are saved.

### Verify

```powershell
.\.venv\Scripts\python.exe app.py verify
```

Click the preview, look straight at the webcam, and press **Space** to start. **Turn to your left** means turn toward your own left shoulder. **Turn to your right** means turn toward your own right shoulder. Hold that pose until **Return to center** appears. The app measures your turn and return from the straight-ahead pose it saw at the start. The preview shows how much time you have left and when to hold steady. An attempt has 12 seconds to pass. A stalled camera driver can delay the timeout message until control returns to the app. The console names the pose the app was waiting for if the attempt times out. Press **Space** to retry or **Esc** to quit.

A green **Hello there! Face recognized** panel means the face match and head-turn check both passed. **Stranger danger! Face not recognized** appears when the match score falls below the threshold. It can also appear for a genuine attempt in poor conditions. Other failures display their specific reason. The bottom line labels the last attempt and shows its lowest similarity when available. Pillow renders the preview text in the Windows Segoe UI font.

The default similarity threshold is **0.50**, an experimental starting point. To try a stricter setting:

```powershell
.\.venv\Scripts\python.exe app.py verify --threshold 0.60
```

A higher threshold rejects more weak matches and may also reject genuine attempts. The score represents the similarity of two face vectors. A score of 0.60 does not represent a 60% chance that the face is yours.

### Delete and uninstall

```powershell
.\.venv\Scripts\python.exe app.py delete
```

Close any running preview before deleting enrollment. The command removes `%LOCALAPPDATA%\FaceVerificationLab\enrollment.dpapi`. If the app cannot run, close it and delete the `FaceVerificationLab` folder inside `%LOCALAPPDATA%` in File Explorer. This also removes any encrypted temporary enrollment file left by a power loss. To uninstall, then remove the project folder, including `.venv` and `models`. Your Windows sign-in continues through its built-in options.

### Troubleshooting

- **Camera unavailable.** Open the Windows Camera app to check the shutter and preview, then close it. Under **Settings → Privacy & security → Camera**, check camera access and desktop app access. Close apps using the camera. If you have another webcam, try `app.py enroll --camera 1` and use the same index for verification.
- **Face unclear or blurry.** Use even light, sit closer, and keep your whole face inside the frame. The blur warning applies during enrollment. Verification can process softer images if the app can detect the landmarks and match the face.
- **Dim light or distance.** The app requests 720p from the webcam, with a 640×480 fallback, and keeps more detail for processing. Verification can use a slightly smaller face if the landmarks are still usable. For moderately dim face crops, the app lifts brightness and blends in a limited amount of local contrast enhancement before producing the face vector. It applies this during enrollment and verification. Severely dark frames still produce a lighting warning. The default threshold is 0.50. Try the existing enrollment first, then re-enroll with two dim-light samples if needed. [OpenCV’s local contrast documentation](https://docs.opencv.org/4.x/d6/db6/classcv_1_1CLAHE.html)
- **Turn prompt times out.** Start straight ahead and use a slow, slight turn until the preview asks you to return to center. If the console shows a weak similarity during movement, try new enrollment samples with similar angles and lighting.
- **Models missing or invalid.** Run `app.py setup` and then `app.py check` with the project Python executable shown above.
- **Enrollment cannot be loaded.** Sign in to the same Windows user that enrolled. If the file is corrupt or you are using another user, delete the old enrollment and enroll again.

## How the app works

| Step | What it measures | How the app uses it |
| --- | --- | --- |
| Detection | Where faces appear in the frame | YuNet finds faces and landmarks. The app requires one detection and checks its size and brightness. Enrollment also checks sharpness before saving samples. A detector can still miss a small, obscured, or dimly lit second face. |
| Verification | How similar this face looks to the enrollment | SFace aligns the face using landmarks and produces a 128-number vector. The app compares it with all five saved vectors using cosine similarity and uses the strongest comparison for that frame. |
| Experimental liveness | Whether the apparent face moves in response to a fresh prompt | The app estimates head turn from the nose position relative to the eyes. It requires center, a randomly selected left or right turn, and a return to center. Each stage needs consecutive matching frames with usable landmarks. A weak match, extra detected face, or camera read failure ends the attempt. |

A moved photograph, a responsive replay, or a synthetic camera feed can fool an RGB motion check. The challenge has only two possible turn directions. These limitations are part of the experiment.

- **OpenCV** performs camera capture, model inference, and preview rendering. The Python wheel packaging is MIT-licensed and OpenCV 4.13 is Apache-2.0. **NumPy** supplies the image and embedding arrays used by OpenCV and is BSD-3-Clause. [OpenCV package and licensing](https://pypi.org/project/opencv-python/4.13.0.92/) · [NumPy license](https://github.com/numpy/numpy/blob/main/LICENSE.txt)
- **YuNet** is distributed under MIT and **SFace** under Apache-2.0 in OpenCV Zoo. The model files are CPU-friendly ONNX exports. [YuNet model and license](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [SFace model and license](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) · [OpenCV tutorial](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html)
- **Windows DPAPI** encrypts the saved template for the Windows user who enrolled it. Preview frames and in-progress samples stay in process memory. Other programs running as your Windows user may be able to decrypt the template. Treat it as sensitive biometric data. The app never requests or stores Windows credentials. [Microsoft DPAPI documentation](https://learn.microsoft.com/en-us/windows/win32/api/dpapi/nf-dpapi-cryptprotectdata)

## Test results and local trial plan

**Verified in this workspace:** Python 3.14.3 with OpenCV 4.13.0.92 and NumPy 2.5.5, model downloads and hashes, and model inference on blank inputs. Automated tests exercised the motion sequence, weak matching, multiple detected faces and camera read failures using simulated inputs, plus actual Windows DPAPI save, reload, replacement, corruption handling, and deletion using synthetic vectors.

To repeat the software checks:

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v
.\.venv\Scripts\python.exe -B app.py check
```

**Physical webcam trials.** After the blur cutoff was limited to enrollment, the enrolled user reported two successful verification attempts with lowest similarities of 0.824 and 0.827. Earlier versions produced two timeouts (0.890 and 0.836) and a blur rejection (0.685). For further trials, use the same threshold for the first round and record only the actual result and lowest similarity from the console when available.

| Condition | Expected result | Actual |
| --- | --- | --- |
| Your face in normal light, then other lighting, angles, and distances | Pass with clear views and completed prompt. Reject unusable views. | Two initial live passes (0.824 and 0.827). At the changed laptop angle and position, the first trial timed out waiting for return to center (0.636) and the retry passed (0.615). |
| Other people, with consent | Reject. | One other person tested. The app reported “Face not recognized (lowest similarity 0.116).” |
| Printed photo of your face | Reject. | Baseline attempts reported “Face not recognized” (0.365 and 0.368). With revised camera processing, the display alternated between “Face unclear” and “Face not recognized.” No acceptance was reported. |
| Photo of your face shown on a phone | Reject. | No face detected in one trial. Verification did not start. |
| Prerecorded video of your face shown on a screen | Reject. | User reported “No face detected” or “Face unclear.” Verification did not start. |
| Another face enters during the challenge | Reject when both faces are detected. | Simulated test passed. Live test deferred because a second participant was unavailable. |
| Reduced lighting at different distances | Pass if the face remains clear and the prompt is completed. Reject unusable views. | Baseline, farthest to closest. “Face not recognized” at 0.428 and 0.443, then “Face unclear - move closer and stay in frame” after recording 0.605. With revised processing, the farthest distance passed in dim light (0.507). Four other dim-light attempts ended with “Face unclear” (0.639 and 0.656 before rejection) or “Face not recognized” (0.484 and 0.474). The closest position did not pass. |
| Farthest tested distance in normal light | Recognize the enrolled face when it remains clear and the prompt is completed. | Passed at 0.680 at the same distance that passed in dim light at 0.507. |
| Closest tested position in dim and normal light | Compare verification at the same position across lighting conditions. | Dim light: “Face not recognized” at 0.489. Normal light: “Face recognized” at 0.533. |
| Covered lens | Refuse to start or end the attempt. | “No face detected.” |
| Camera unavailable or disconnected during an attempt | Show a camera error. Use an external webcam for a physical disconnect test. | Simulated read failure passed. Physical disconnect deferred because an external webcam was unavailable. |
| Delete enrollment, reopen verification, and re-enroll | Verification requires enrollment again. | Pending |

A **false acceptance** is a wrong person or spoof passing. A **false rejection** is your own live attempt failing. Compare the two outcomes before changing the threshold, then retest with fresh trials. A small trial set measures performance only in the conditions you tried.

To compare the revised camera processing with the baseline, keep the existing enrollment and threshold, repeat the three dim-light distances, then test distance alone in normal light. Repeat the printed-photo trial under the revised processing to check for a regression.

For the later local contrast adjustment, an offline check used six artificially darkened variants of one public sample portrait. Compared with the brightness-only method, similarity rose slightly in five variants and fell slightly in one. All six were already above 0.50 with the earlier method. This checks one controlled image comparison. The live dark-room comparison with the updated processing is still pending. [Public sample image documentation](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)

## Windows sign-in feasibility

A credential provider displays a sign-in tile and supplies serialized credentials. Windows validates those credentials through an authentication package. A face similarity score supplies no credential that the built-in packages can validate, including for your Microsoft account. Windows Hello with a compatible near-infrared camera is the practical path to actual face sign-in. Check external camera support and any Enhanced Sign-in Security requirements before buying. Keep your built-in PIN and password available. [Windows credential providers](https://learn.microsoft.com/en-us/windows/win32/secauthn/credential-providers-in-windows) · [Microsoft V2 password-based sample](https://learn.microsoft.com/en-us/samples/microsoft/windows-classic-samples/credential-provider/) · [Windows Hello camera requirements](https://learn.microsoft.com/windows-hardware/design/device-experiences/windows-hello-face-authentication) · [External camera compatibility](https://support.microsoft.com/en-us/windows/security/using-third-party-fingerprint-readers-cameras-with-windows-hello)

For a later credential provider study, use a disposable Windows VM with a snapshot and a working built-in sign-in. Confirm lock, wake when sign-in is required, restart, and power-on after shutdown separately. A future provider would need a trusted component available before user sign-in, an authenticated channel, fresh account-bound results, and a supported Windows credential. A VM can exercise tile behavior and snapshot recovery. Test physical camera behavior on compatible hardware. BitLocker preboot prompts occur before Windows sign-in. [Credential provider usage scenarios](https://learn.microsoft.com/en-us/windows/win32/api/credentialprovider/ne-credentialprovider-credential_provider_usage_scenario) · [BitLocker overview](https://learn.microsoft.com/en-us/windows/security/operating-system-security/data-protection/bitlocker/index)
