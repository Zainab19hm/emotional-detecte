# Emotion detection — project documentation

December 14, 2026 · Slides: [presentation.html](presentation/presentation.html) (open in a browser) or [presentation.pdf](presentation/presentation.pdf)

## Contents

- [Overview](#overview)
- [What we built](#what-we-built)
- [Technology stack](#technology-stack)
- [System architecture](#system-architecture)
- [Image processing pipeline](#image-processing-pipeline)
- [Model and training details](#model-and-training-details)
- [Project structure and how to run it](#project-structure-and-how-to-run-it)
- [Limitations and future work](#limitations-and-future-work)

## Overview

The Facial Emotion Recognition System is a Windows desktop app. It looks at a human face, from a live webcam or a saved photo, and sorts its expression into one of seven emotions: happy, sad, angry, surprise, fear, disgust or neutral. It shows a percentage for every emotion, not only the winner.

The app joins three proven tools. **OpenCV** finds faces with a Haar Cascade classifier. **DeepFace** runs a convolutional neural network (CNN) trained on the FER-2013 dataset to read the expression. **Tkinter** gives it a dark, bilingual English and Arabic interface.

**Why it matters.** Computers that can read facial expressions make some jobs easier:

- **Human–computer interaction:** apps and robots that react to how the user feels.
- **Education and e-learning:** spotting confusion or boredom in online classes.
- **Healthcare and well-being:** supporting research on stress, depression and autism, where expression cues are important.
- **Customer experience and marketing:** measuring real reactions to a product or advert.
- **Safety:** checking whether a driver looks tired or upset.

The project also teaches the core skills of applied computer vision in one small codebase: image capture, face detection, preprocessing, deep-learning inference and showing the results.

## What we built

We built a working desktop app in a single Python file, `emotion_detection.py`, about 660 lines long. It has two modes, picked with one button each.

| Feature | What it does |
| --- | --- |
| Live Camera mode | Opens the webcam in its own window. It draws a colored box around each face, that face's emotion name above it, and seven probability bars beside it. Press Q to go back. |
| Upload Image mode | Opens a file picker for `.jpg`, `.jpeg`, `.png`, `.bmp` or `.webp`. It analyzes the photo and shows the marked-up image in the preview panel. Every face gets its own emotion. |
| Results panel | Shows the dominant emotion with its confidence, its Arabic name, the number of faces found, and a bar for each of the 7 emotions. With several faces, it shows the largest one. |
| Color coding | Each emotion has its own color, used on the face box, the label and the bars (happy green, sad blue, angry red, surprise yellow, fear purple, disgust orange, neutral gray). |
| Bilingual interface | Titles, buttons and emotion names are shown in English and Arabic. |
| Status feedback | A badge shows Ready, Analyzing, Camera Running, Analysis Complete or Error. A bottom bar explains the current state. |
| Responsive UI | The camera and the image analysis run in background threads, so the window never freezes. |
| One-click launcher | `run.bat` starts the app with the project's virtual environment. |
| Unicode file paths | Photos saved under Arabic or other non-English folder names still open correctly. |

## Technology stack

The app is written in Python 3.11 and uses six main libraries. The versions below are the ones installed in the project's working environment.

| Technology | Version | Role in the project |
| --- | --- | --- |
| Python | 3.11 | Programming language for the whole app |
| OpenCV (`opencv-python`) | 4.10.0.84 | Reads webcam frames and image files, converts colors, finds faces with the Haar Cascade, draws boxes and labels |
| Haar Cascade (`haarcascade_frontalface_default.xml`) | ships with OpenCV | Pre-trained classifier that finds front-facing faces |
| DeepFace | 0.0.104 | Face analysis library. It finds, aligns and crops the face, then runs the emotion CNN |
| TensorFlow | 2.21.0 | Deep-learning engine that runs the CNN |
| tf-keras | 2.21.0 | Keras layer API that DeepFace uses to build the CNN |
| NumPy | latest | Holds images as number arrays and reads files with Unicode paths |
| Pillow (PIL) | latest | Converts and resizes the result image so Tkinter can show it |
| Tkinter | built into Python | Desktop window, buttons, panels and probability bars |
| `threading` | built into Python | Runs the camera and the analysis without freezing the window |

The emotion model weights (`facial_expression_model_weights.h5`, about 6 MB) are downloaded once on the first run into `C:\Users\<name>\.deepface\weights\`.

## System architecture

The app has three layers: a Tkinter window, one background thread for each mode, and a shared detection core. The core is the Haar Cascade plus the DeepFace CNN.

```mermaid
flowchart TB
    GUI["Tkinter window<br/>buttons, preview and results; never does slow work"]
    LIVE["Live Camera thread · run_live_camera()<br/>Haar on every frame, DeepFace every 5th"]
    UP["Upload Image thread · _process_image()<br/>reads one photo, analyzes it, draws boxes"]
    subgraph CORE["Shared detection core"]
        HAAR["Haar Cascade (OpenCV)<br/>where are the faces? boxes (x, y, w, h)"]
        CNN["DeepFace emotion CNN<br/>what do they show? 7 percentages"]
    end
    CAMWIN["OpenCV camera window<br/>boxes, labels and bars; press Q to close"]
    PANEL["Results panel<br/>marked-up image and 7 colored bars"]
    GUI -- "Live Camera button" --> LIVE
    GUI -- "Upload Image button" --> UP
    LIVE -- "every frame" --> CORE
    UP -- "the photo, once" --> CORE
    CORE -- "marked-up frame" --> CAMWIN
    CORE -- "image + 7 scores" --> PANEL
```

The window never does slow work itself. Each button starts a daemon thread, so the window stays responsive while the CNN runs. The camera thread shows its frames in a separate OpenCV window. The image thread sends its results back with `root.after(0, ...)`, because only the main thread may change Tkinter widgets. While the camera runs, both buttons are disabled so the two modes never use the webcam or the model at the same time.

## Image processing pipeline

Every photo goes through 6 stages, from a color image of any size to a 48 × 48 grayscale face, then to 7 emotion percentages. The steps below follow the Upload Image mode in `_process_image()`. They also look inside `DeepFace.analyze()`, checked against the DeepFace 0.0.104 source code.

```mermaid
flowchart LR
    L["1 · Load<br/>H × W × 3<br/>BGR, 0–255"]
    G["2 · Grayscale<br/>H × W × 1"]
    H["3 · Haar Cascade<br/>(x, y, w, h)<br/>where the faces are"]
    P["4 · Prepare face<br/>1 × 48 × 48 × 1<br/>align, crop, ÷ 255, resize"]
    C["5 · CNN + softmax<br/>7 percentages<br/>what each face shows"]
    A["6 · Annotate<br/>image + 7 bars<br/>shown in the app"]
    L -- "Path A: gray copy" --> G --> H --> A
    L -- "Path B: full color image" --> P --> C --> A
```

The photo splits into two paths. The gray copy goes to the Haar Cascade, which only says where the faces are. The full color image goes to DeepFace, which says what emotion each face shows. Both results meet in stage 6, where each face box is matched to its own emotion and drawn.

### Stage 1 — Load the image

1. The file is read as raw bytes with `np.fromfile()`, then decoded with `cv2.imdecode(..., cv2.IMREAD_COLOR)`. This two-step read works with Arabic and other Unicode folder names, where plain `cv2.imread()` fails on Windows.
2. The result is a NumPy array of shape height × width × 3. Each pixel holds three 0–255 numbers in **BGR** order (blue, green, red), which is OpenCV's default.
3. If decoding fails, the app shows an "Analysis Error" message and the status badge turns red.

### Stage 2 — Convert to grayscale

The app makes a grayscale copy with `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`. Face detection needs only light and dark patterns, not color, so this makes the image 3 times smaller and faster to scan. OpenCV mixes the channels with fixed weights that match how bright the human eye sees each color:

```math
Y = 0.299\,R + 0.587\,G + 0.114\,B
```

### Stage 3 — Find faces with the Haar Cascade

`face_cascade.detectMultiScale()` scans the grayscale image and returns a box `(x, y, w, h)` for every face it finds.

- **Haar features** are small black-and-white rectangle patterns. They measure light-versus-dark contrasts that every face has. For example, the eye area is darker than the cheeks, and the nose bridge is lighter than the eyes.
- **Integral image:** OpenCV first builds a running-sum table of the image. Any rectangle's brightness can then be added up with 4 lookups, so thousands of features are checked very fast.
- **Cascade of stages:** each window passes through a chain of classifiers. Early stages are simple and throw away most non-face windows at once. Only windows that pass every stage count as a face.
- **Sliding window and image pyramid:** a fixed-size window slides across the image. The image is then shrunk and scanned again, so faces of any size are found.

The app sets three parameters:

| Parameter | Upload Image | Live Camera | Meaning |
| --- | --- | --- | --- |
| `scaleFactor` | 1.1 | 1.1 | Each pyramid level is 10% smaller than the one before. Smaller steps find more faces but run slower. |
| `minNeighbors` | 5 | 5 | A box is kept only if at least 5 overlapping detections agree. Higher values mean fewer false faces. |
| `minSize` | 40 × 40 px | 60 × 60 px | Faces smaller than this are ignored. The camera uses a larger value to skip small background noise. |

### Stage 4 — Prepare the face inside DeepFace

The app calls `DeepFace.analyze(img, actions=['emotion'], enforce_detection=False, silent=True)` on the **full color image**. DeepFace then prepares each face itself:

1. **Detect again:** DeepFace's default detector is also OpenCV. It finds the face boxes and the eye positions.
2. **Align:** the face is rotated so both eyes are level. A tilted head then looks the same to the model as an upright one.
3. **Crop:** only the face region is kept, so the background cannot affect the result.
4. **Fallback:** with `enforce_detection=False`, a photo with no visible face does not crash the app. DeepFace uses the whole image as the face and sets its face confidence to 0.
5. **Normalize:** pixel values are divided by 255, so they lie between 0 and 1. Neural networks train and predict more steadily on small, even input values.
6. **Fit to 224 × 224:** the crop is scaled to fit a 224 × 224 square without stretching it. Black padding fills the empty sides.
7. **Emotion-model format:** the face is turned to grayscale again and shrunk to **48 × 48 pixels**. A channel axis is added, giving a tensor of shape 1 × 48 × 48 × 1. This is the same format as the FER-2013 photos the model learned from.

### Stage 5 — Run the CNN and turn its output into percentages

The 48 × 48 face goes through the convolutional neural network described in [Model and training details](#model-and-training-details). Its last layer is a softmax, which gives 7 probabilities that add up to 1:

```math
p_i = \frac{e^{z_i}}{\sum_{j=1}^{7} e^{z_j}}
```

Here z is the raw score the network gives each emotion. DeepFace scales each probability to a percentage, and the emotion with the highest score becomes the dominant emotion:

```math
\text{score}_i = 100 \cdot \frac{p_i}{\sum_{j} p_j} \qquad \text{dominant} = \arg\max_i \; p_i
```

The model's output order is angry, disgust, fear, happy, sad, surprise, neutral. DeepFace returns a list with one result per face. Each result holds `emotion` (the 7 percentages), `dominant_emotion`, `region` (the face box) and `face_confidence`.

### Stage 5b — Give every face its own result

DeepFace analyzes the whole photo once and returns one result per face it finds. The app pairs each result with a Haar face box, so every face in a group photo gets its own emotion.

1. **Match by overlap:** each Haar box is paired with the DeepFace face it overlaps most. Overlap is measured as intersection over union (IoU); pairs under 0.3 are ignored.
2. **Fill the gaps:** a Haar face that DeepFace missed is cut out and analyzed on its own with `detector_backend='skip'`. This happens because DeepFace's own detector is stricter: it needs 10 agreeing detections, where the app's Haar call needs 5.
3. **Keep extras:** a face that DeepFace found but Haar missed is labeled too.
4. **Main face:** the results panel shows the largest face, and the face count says when there are more.

In Live Camera mode, each face's result from the last analysis is carried to the following frames by overlap (IoU of 0.1 or more), because faces move a little between analyses. A new face shows "..." until the next analysis. The code is in `analyze_faces()` and `_match_boxes()`.

### Stage 6 — Draw the results and show them

1. **Annotate a copy:** every face gets its own 3-pixel rectangle in the color of its own emotion. A filled label above it, such as "HAPPY (92.3%)", shows that face's emotion and confidence in white text. Faces that only DeepFace found are drawn from DeepFace's `region` box.
2. **BGR to RGB:** Tkinter and Pillow expect red-green-blue order, so the colors are swapped with `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)`.
3. **Resize for the screen:** Pillow's `thumbnail()` shrinks the image to fit the preview panel (at least 480 × 380) and keeps its shape. It uses LANCZOS resampling, which keeps edges sharp.
4. **Show it:** the image becomes an `ImageTk.PhotoImage`. The app keeps a reference to it so Python does not delete it from memory.
5. **Fill the panel:** the dominant emotion, its Arabic name and the face count are shown. Each of the 7 bars is drawn `score / 100 × 120` pixels wide in its emotion's color.

All of this runs on a background thread. The finished results are passed back to the window with `root.after(0, ...)`, because only the main thread may change Tkinter widgets.

### How Live Camera mode differs

The camera uses the same stages, with four changes for speed:

- Frames come from `cv2.VideoCapture(0)`, the default webcam, in a loop.
- Grayscale conversion and Haar detection run on **every** frame, so the face boxes follow the faces smoothly.
- DeepFace runs only on **every 5th frame**, and only when Haar has found a face. The CNN is the slow step, so each face's last result is reused for the frames in between.
- The app draws a see-through header bar (`cv2.addWeighted`, 65% dark overlay) showing the emotion, confidence and face count. It also draws the 7 probability bars beside each face. `cv2.waitKey(1)` refreshes the window and checks for the Q key.

## Model and training details

The emotion model is a small CNN with about 1.49 million parameters. It was trained on the FER-2013 dataset. We did not train it ourselves: DeepFace downloads its ready-trained weights, and the app uses them as they are. This is called using a **pre-trained model**, and it avoids days of training on a large GPU.

**Dataset — FER-2013.** The dataset was released for a Kaggle challenge at the ICML 2013 conference. It holds about 35,900 grayscale face photos, each 48 × 48 pixels, labeled with the same 7 emotions. About 28,700 are for training and about 3,600 each for the two test sets. The photos vary a lot in age, pose, lighting and image quality. Some classes are much smaller than others; "disgust" has only around 550 photos. Human accuracy on FER-2013 is roughly 65% (approximate), which shows how hard the task is.

**Architecture.** DeepFace builds the network in `deepface/models/demography/tf/Emotion.py`. The table follows one face through it. Output sizes are worked out from the layer settings.

| # | Layer | Settings | Output shape | Parameters |
| --- | --- | --- | --- | --- |
| 0 | Input | grayscale face | 48 × 48 × 1 | 0 |
| 1 | Conv2D + ReLU | 64 filters, 5 × 5 | 44 × 44 × 64 | 1,664 |
| 2 | MaxPooling2D | 5 × 5, stride 2 | 20 × 20 × 64 | 0 |
| 3 | Conv2D + ReLU | 64 filters, 3 × 3 | 18 × 18 × 64 | 36,928 |
| 4 | Conv2D + ReLU | 64 filters, 3 × 3 | 16 × 16 × 64 | 36,928 |
| 5 | AveragePooling2D | 3 × 3, stride 2 | 7 × 7 × 64 | 0 |
| 6 | Conv2D + ReLU | 128 filters, 3 × 3 | 5 × 5 × 128 | 73,856 |
| 7 | Conv2D + ReLU | 128 filters, 3 × 3 | 3 × 3 × 128 | 147,584 |
| 8 | AveragePooling2D | 3 × 3, stride 2 | 1 × 1 × 128 | 0 |
| 9 | Flatten | — | 128 | 0 |
| 10 | Dense + ReLU, Dropout 0.2 | 1,024 units | 1,024 | 132,096 |
| 11 | Dense + ReLU, Dropout 0.2 | 1,024 units | 1,024 | 1,049,600 |
| 12 | Dense + Softmax | 7 units | 7 | 7,175 |
|  | **Total** |  |  | **1,485,831** |

**What each part does:**

- **Convolution layers** slide small filters over the face. Early filters react to edges and corners. Deeper filters combine them into parts such as a raised eyebrow, an open mouth or a wrinkled nose.
- **ReLU** keeps positive signals and sets negative ones to zero. This lets the network learn shapes that are not simple straight-line patterns.
- **Pooling layers** shrink the feature maps. This keeps the important signal, cuts computing work, and makes the model less sensitive to small shifts of the face.
- **Dense layers** combine all the facial features to decide which emotion they show.
- **Dropout 0.2** switched off 20% of the neurons at random during training. This stopped the network from memorizing the training photos. It does nothing when the app is predicting.
- **Softmax** turns the 7 final scores into probabilities that add up to 100%.

The weights file is about 6 MB, which matches 1.49 million 32-bit numbers. The model is loaded once and then kept in memory, so only the first analysis is slow.

## Project structure and how to run it

The whole app is one Python file plus a launcher and the face-detector file.

| File | Purpose |
| --- | --- |
| `emotion_detection.py` | The full app: Haar loading, color and Arabic name tables, per-face matching, Live Camera loop, Tkinter window, Upload Image analysis |
| `haarcascade_frontalface_default.xml` | Backup copy of the face detector. It is used only if OpenCV's built-in copy is missing |
| `requirements.txt` | Python packages to install |
| `run.bat` | Double-click launcher. It starts the app with the `.venv` Python and pauses if there is an error |
| `README.md` | Setup guide and troubleshooting |
| `docs/` | This documentation and the presentation |
| `.venv/` | Virtual environment, created on each computer and not shared |

**Main parts of `emotion_detection.py`:**

- `emotion_bgr`, `emotion_hex`, `emotion_arabic`: the color and Arabic name for each emotion.
- `analyze_faces()`, `_match_boxes()`, `main_face()`: give each face its own DeepFace result and pick the largest face for the panel.
- `draw_face_label()`, `draw_emotion_bar()` and `draw_info_panel()`: draw the face boxes, the bars and the header on images and camera frames.
- `run_live_camera()`: the webcam loop.
- `EmotionDetectionApp`: the Tkinter window. Its main methods are `_build_ui()`, `start_camera_mode()`, `upload_image_mode()`, `_process_image()` and `_display_results()`.
- `main()`: creates the window and starts the Tkinter event loop.

**Requirements:** Windows 10 or 11, Python 3.9 to 3.11, a webcam for Live Camera mode, and internet on the first run only.

**Setup and run** (in PowerShell, inside the project folder):

1. Create the virtual environment: `python -m venv .venv`
2. Install the packages: `.venv\Scripts\pip install -r requirements.txt`. TensorFlow is about 350 MB, so this can take a while.
3. Start the app by double-clicking `run.bat`, or run `.venv\Scripts\python emotion_detection.py`.
4. On the first analysis, DeepFace downloads the model weights (about 6 MB). Later runs use the saved copy.

## Limitations and future work

The app works well on clear, front-facing faces in good light. The points below come from reading the code and from known limits of the model.

**Current limitations:**

- **Faces are found twice.** Haar finds faces for the boxes, and DeepFace finds them again for the model. This doubles the work, and the two boxes can differ a little.
- **Haar needs a frontal face.** Side views, strong shadows, masks or tilted heads are often missed.
- **Small, hard training data.** The model sees only 48 × 48 grayscale faces from FER-2013. Subtle or mixed expressions are often confused, for example fear with surprise, or sad with neutral.
- **Camera pauses.** In Live Camera mode the CNN runs inside the camera loop. The video can stutter briefly every 5th frame on slower computers.
- **Only one face in the panel.** Every face is labeled in the image, but the results panel shows the bars for the largest face only.
- **Expression is not feeling.** The app reads what a face shows, not what a person truly feels. Results should not be used for decisions about people without their consent.

**Future improvements:**

1. Switch to a stronger face detector such as RetinaFace or MTCNN, which DeepFace already supports through `detector_backend`.
2. Smooth the live result over the last few frames, so the label does not flicker.
3. Run DeepFace on its own thread so the video always stays smooth.
4. Let the user click a face to show its bars in the results panel.
5. Save results to a CSV file, and add video-file input.
6. Fine-tune or replace the model with one trained on a larger, more varied dataset such as AffectNet.
