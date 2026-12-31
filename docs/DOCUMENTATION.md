# Emotion detection — project documentation

December 14, 2026 · Slides: [presentation.html](presentation/presentation.html) (open in a browser) or [presentation.pdf](presentation/presentation.pdf) · Arabic version: [DOCUMENTATION_AR.md](DOCUMENTATION_AR.md)

## Contents

- [Overview](#overview)
- [What we built](#what-we-built)
- [Technology stack](#technology-stack)
- [System architecture](#system-architecture)
- [Image processing pipeline](#image-processing-pipeline)
- [Model and training details](#model-and-training-details)
- [Project structure and how to run it](#project-structure-and-how-to-run-it)
- [Link to the course lectures](#link-to-the-course-lectures)
- [Small details in the code](#small-details-in-the-code)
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
| NumPy | 2.4.6 | Holds images as number arrays and reads files with Unicode paths |
| Pillow (PIL) | 13.0.0 | Converts and resizes the result image so Tkinter can show it |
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

**Requirements:** Windows 10 or 11, Python 3.11 (64-bit), a webcam for Live Camera mode, and internet on the first run only.

**Setup and run** (in PowerShell, inside the project folder):

1. Create the virtual environment: `python -m venv .venv`
2. Install the packages: `.venv\Scripts\pip install -r requirements.txt`. TensorFlow is about 350 MB, so this can take a while.
3. Remove the second OpenCV copy that DeepFace installs, because it cannot open windows and can break Live Camera: `.venv\Scripts\python -m pip uninstall -y opencv-contrib-python-headless`, then `.venv\Scripts\python -m pip install --force-reinstall --no-deps opencv-python==4.10.0.84`
4. Start the app by double-clicking `run.bat`, or run `.venv\Scripts\python emotion_detection.py`.
5. On the first analysis, DeepFace downloads the model weights (about 6 MB). Later runs use the saved copy.

## Link to the course lectures

This section connects the project to the Image Processing and Analysis course. **T** means a theory lecture (`DIP-Lecture`), **P** means a practical lecture (`L1`–`L5`), and the page is the PDF page. The DeepFace steps were checked in the DeepFace 0.0.104 source code.

### Where the project fits in Lecture 1

T1 p.6 splits the field into three levels. The project uses all three:

| Level | Input → output | In our project |
| --- | --- | --- |
| Low level | image → image | Color conversion, resizing, rotating and cropping the face |
| Mid level | image → attributes | Face detection: from an image to boxes `(x, y, w, h)` |
| High level | attributes → understanding | The CNN decides which emotion the face shows |

T1 p.14–23 shows the key stages of digital image processing. These are the ones we use:

| Key stage | In our project |
| --- | --- |
| Image acquisition | `cv2.VideoCapture(0)` reads the webcam, or the user picks a photo |
| Colour image processing | BGR → grayscale and BGR → RGB |
| Image compression | Used only when a compressed file, such as JPG, is decoded |
| Object recognition | Haar Cascade finds the faces, and the CNN classifies the emotion |

We do not use image enhancement, image restoration, morphological processing or pixel-level segmentation. A face box is a rectangle around the face, not an exact outline of it.

### Lecture ideas used directly in our code

| Idea | Lecture | In our code | How it works and why we need it |
| --- | --- | --- | --- |
| Digital image as a matrix | T2 p.21–23, P2 p.4–5 | `img.shape[:2]` | An image is an array of pixels with M rows (height) and N columns (width). `shape` gives height first, then width, then channels. |
| Image sensor | T2 p.24–30 | `cv2.VideoCapture(0)` | The webcam sensor turns light into numbers (sampling and quantization). `0` means the first camera. |
| Video frames | T3 p.17 | `cap.read()` in a loop | A video is a series of images. Each one is a frame, and we process them one by one. |
| Image formats and compression | T3 p.21, 27–31 | `cv2.imdecode()` | JPG is lossy and PNG is lossless. Decoding turns the compressed file back into a pixel array. |
| Reading an image as BGR | P1 p.11 | `cv2.imdecode(stream, cv2.IMREAD_COLOR)` | Gives the same array as `cv2.imread()`, but also works with Arabic paths on Windows. |
| Showing an image | P1 p.12 | `cv2.imshow()`, `cv2.waitKey(1)`, `cv2.destroyAllWindows()` | The lecture uses `waitKey(0)`, which waits forever. We use `waitKey(1)`, which waits 1 ms, so the video keeps moving. |
| BGR to RGB | P1 p.14 | `cv2.cvtColor(..., COLOR_BGR2RGB)` | OpenCV stores blue first, but Pillow expects red first. Without this step, red and blue would be swapped. |
| RGB to grayscale | T3 p.33–35, P2 p.10–11 | `cv2.cvtColor(..., COLOR_BGR2GRAY)` | Haar needs only light and dark. One channel instead of three also means less data. |
| Cropping | P3 p.14 | `img[y:y + h, x:x + w]` | Cuts out one face. **Rows (y) come first, then columns (x).** |
| Scaling and interpolation | T2 p.36, P3 p.10–11 | `pil_img.thumbnail(..., LANCZOS)` | Shrinks the photo to fit the window. Interpolation estimates the new pixel values. |
| Blending two images | T4 p.16 | `cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)` | Weighted addition of two images. It makes the see-through bar at the top of the camera window. |
| Face detection | T1 p.7, P1 p.7 | `face_cascade.detectMultiScale()` | Finds where the faces are. |
| Tracking across frames | P1 p.5 | `_match_boxes()` with `TRACK_IOU` | Follows each face from one frame to the next by how much its boxes overlap. |

### Lecture ideas used inside the libraries

We did not write these steps ourselves. They run when we call DeepFace or the Haar Cascade.

| Idea | Lecture | Where it happens |
| --- | --- | --- |
| Rotation | P3 p.8–9 | DeepFace finds the angle between the eyes, then calls `cv2.getRotationMatrix2D()` and `cv2.warpAffine()`, the same two functions as in the lecture. If it cannot find two eyes, it does not rotate the face. |
| Bicubic interpolation | T2 p.36, P3 p.11 | The rotation uses `INTER_CUBIC`, which reads the 16 nearest pixels. |
| Bilinear interpolation | T2 p.36, P3 p.11 | `cv2.resize()` to 224 × 224 and then to 48 × 48 uses the default, `INTER_LINEAR`, which reads the 4 nearest pixels. |
| Padding with black pixels | T6–7 p.4 | DeepFace adds a black border around the photo, so a face near the edge is not lost when it is rotated. It also pads the face to a 224 × 224 square. In the lecture, padding is used for filtering at the borders. |
| Dividing by a constant | T4 p.18, P3 p.18 | Every pixel is divided by 255, which changes the range from 0–255 to 0–1. In the lecture, division lowers contrast. Here it prepares the numbers for the CNN. |
| Scaling at many sizes | P3 p.10 | Haar searches at many scales. `scaleFactor=1.1` is the step between two scales. |
| Linear filtering with a kernel | T6–7 p.2–3 | Each Conv2D layer slides a kernel over the image, multiplies and sums. In the lecture we choose the kernel values. In a CNN, training finds them. |
| Averaging filter | T6–7 p.4–5 | Average pooling takes the mean of a 3 × 3 window. It moves 2 pixels each time, so the result is also smaller. |
| Max filter | T6–7 p.6 | Max pooling takes the largest value in a 5 × 5 window, also moving 2 pixels each time. |

### Lecture topics we did not use, and why

| Topic | Lecture | Why it is not in the project |
| --- | --- | --- |
| Negative, log and gamma | T4 p.20–27, P4 p.8–13 | They change brightness or contrast for viewing. The app works on the original photo. |
| Thresholding and Otsu | T4 p.21, P5 p.13–14 | They make a black-and-white image, which would remove the details of the face. |
| Histogram, equalization and CLAHE | T5, P5 | Not needed for normal light. CLAHE before face detection could help with dark photos, but we have not tested it. |
| Median filter | T6–7 p.6 | It removes salt-and-pepper noise, which is not common in webcam images. |
| Sobel and Laplacian | T6–7 p.8–13 | The CNN learns its own filters, so we do not need fixed edge filters. |
| Fourier transform | T8 | All our work is in the spatial domain, directly on the pixels. |
| Shift, reflection and brightness | P3 p.4–7, 15–17 | The app does not need to move, mirror or brighten the photo. |

### Worked examples

**Grayscale.** A pixel with R = 200, G = 100, B = 50:

```math
Y = 0.299 \times 200 + 0.587 \times 100 + 0.114 \times 50 = 124.2 \approx 124
```

**Image size** (T2 p.40–41). The size in bits is M × N × K, where K is the number of bits per pixel. For a 640 × 480 frame:

- Color (24 bits): 480 × 640 × 24 / 8 = 921,600 bytes
- Grayscale (8 bits): 480 × 640 × 8 / 8 = 307,200 bytes, which is 3 times smaller

**Blending.** The dark bar has value 20 and the camera pixel under it has value 200:

```math
0.65 \times 20 + 0.35 \times 200 = 83
```

The pixel becomes darker, but the picture behind the bar is still visible.

**Overlap (IoU).** Box A is `(100, 100, 100, 100)` and box B is `(120, 110, 100, 100)`:

- Shared width = 200 − 120 = 80, and shared height = 200 − 110 = 90
- Intersection = 80 × 90 = 7,200
- Union = 10,000 + 10,000 − 7,200 = 12,800
- IoU = 7,200 / 12,800 = 0.56, which is above 0.3, so both boxes are the same face

**First convolution layer.** The input is 48 × 48 and the kernel is 5 × 5, with no padding:

- Output size = 48 − 5 + 1 = 44, so each result is 44 × 44
- Parameters = (5 × 5 × 1 weights + 1 bias) × 64 filters = 1,664

## Small details in the code

Short answers to "why is this here?" questions.

**Images and drawing**

| Code | Why it is there |
| --- | --- |
| `np.uint8` | Reads the file as bytes from 0 to 255. |
| `if img is None` | OpenCV returns `None` for a file it cannot decode. It does not raise an error, so we check it ourselves. |
| `img.copy()` | We draw on a copy, so the original photo stays unchanged. |
| `emotion_bgr` and `emotion_hex` | The colors are stored twice because OpenCV uses BGR numbers and Tkinter uses hex text. For example, blue is `(219, 152, 52)` in BGR and `#3498db` in hex. |
| `cv2.rectangle(..., -1)` | A thickness of `-1` fills the rectangle. A positive number draws only its border. |
| `cv2.getTextSize()` | Measures the text first, so the colored label behind it has the right size. |
| English text on the camera | `cv2.putText()` cannot draw Arabic letters. The Arabic name is shown only in the Tkinter window. |
| `int((score / 100) * bar_width)` | Turns a percentage into a bar length. Pixels must be whole numbers. |

**Finding and matching faces**

| Code | Why it is there |
| --- | --- |
| `max(0, ...)` in `_iou()` | If two boxes do not touch, the overlap would be negative. This makes it 0. |
| `if union > 0` | Avoids dividing by zero. |
| `sorted(..., reverse=True)` | Matches the pairs with the best overlap first. |
| `used_b` | Makes sure one result is not given to two faces. |
| `MATCH_IOU = 0.3` and `TRACK_IOU = 0.1` | Matching happens in the same image, so it is stricter. Tracking is looser, because the face may move between frames. |
| `_region_box(r) != (0, 0, img_w, img_h)` | When DeepFace finds no face, it returns the whole image as the face. This check removes that false face. |
| `fallback=True` | Marks a result that came from the whole image, so the app reports 0 faces. |
| `detector_backend='skip'` | The crop is already a face, so DeepFace does not search again. |
| `max(..., key=w * h)` in `main_face()` | The face with the largest area is the main face. |

**Camera**

| Code | Why it is there |
| --- | --- |
| `ANALYZE_EVERY = 5` | The CNN is slow, so it runs on 1 frame out of 5. |
| `ret` in `ret, frame = cap.read()` | It is `False` when the camera gives no frame, and the loop then stops. |
| `cv2.waitKey(1) & 0xFF` | Keeps only the last 8 bits of the key code, so it can be compared with `ord('q')`. |
| `cv2.getWindowProperty(...) < 1` | Notices when the user closes the window with the X button. |
| `finally: cap.release()` | Always frees the camera, even after an error, so other apps can use it. |

**Window and threads**

| Code | Why it is there |
| --- | --- |
| `threading.Thread(...)` | Runs the slow work in the background, so the window does not freeze. |
| `daemon=True` | The thread stops when the program closes. |
| `root.after(0, ...)` | Sends the update to the main thread, which is the one that should change the window. |
| `self.image_label.image = tk_img` | Keeps a reference to the photo. Without it, Python deletes the photo and the label becomes empty. |
| `update_idletasks()` | Makes Tkinter finish the layout first, so the measured width and height are correct. |
| `pack_propagate(False)` | Keeps the results panel at 360 pixels wide, whatever is inside it. |
| `if __name__ == '__main__'` | Starts the app only when the file is run, not when it is imported. |

## Limitations and future work

The app works well on clear, front-facing faces in good light. The points below come from reading the code and from known limits of the model.

**Current limitations:**

- **Faces are found twice.** Haar finds faces for the boxes, and DeepFace finds them again for the model. This doubles the work, and the two boxes can differ a little.
- **Haar can see a face that is not there.** In our test it marked part of a flower as a face, and the CNN then answered "happy, 85.9%". The CNN always picks one of the 7 emotions, because it has no "not a face" answer. A higher `minNeighbors` reduces these mistakes but may miss some real faces.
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
