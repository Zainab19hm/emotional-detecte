# 🎭 Facial Emotion Recognition System
### نظام التعرف على المشاعر بالذكاء الاصطناعي

A Windows desktop app that finds faces in a **live webcam feed** or a **saved photo** and recognizes the emotion each face shows. It gives a percentage for each of 7 emotions, in a dark English and Arabic interface.

It is written in Python with **OpenCV** (face detection), **DeepFace** (a pre-trained neural network) and **Tkinter** (the window).

## Contents

1. [What is in this folder](#1-what-is-in-this-folder)
2. [Requirements](#2-requirements)
3. [Install and run](#3-install-and-run)
4. [How to use the app](#4-how-to-use-the-app)
5. [How it works](#5-how-it-works)
6. [The model and the dataset](#6-the-model-and-the-dataset)
7. [The code](#7-the-code)
8. [Troubleshooting](#8-troubleshooting)
9. [Limitations](#9-limitations)

---

## 1. What is in this folder

| File | What it is |
|---|---|
| `README.md` | This guide |
| `emotion_detection.py` | The whole application |
| `emotion_detection.ipynb` | The same code as a Jupyter notebook, explained in 12 steps |
| `requirements.txt` | The Python packages to install |
| `run.bat` | Double-click launcher, for use after the installation |
| `haarcascade_frontalface_default.xml` | Backup copy of OpenCV's face detector |
| [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) | Full technical documentation |
| [docs/presentation/presentation.pdf](docs/presentation/presentation.pdf) | The project slides as a PDF |
| [docs/presentation/presentation.html](docs/presentation/presentation.html) | The same slides for a web browser |

Two things are **not included**, to keep the project small. Both are downloaded during setup:

- **The Python packages** (TensorFlow, OpenCV and others), installed in step 3 below.
- **The emotion model weights** (about 6 MB), downloaded by DeepFace the first time you analyze a face.

---

## 2. Requirements

| Requirement | Details |
|---|---|
| Operating system | Windows 10 or 11 |
| Python | **3.11, 64-bit** (the version the project was built with). Get it from [python.org](https://www.python.org/downloads/) and tick **"Add python.exe to PATH"** in the installer |
| Free disk space | About 3 GB for the Python packages |
| Internet | For the installation and the first analysis. After that the app works offline |
| Webcam | Only for Live Camera mode |

---

## 3. Install and run

**Step 1. Extract the zip.** Do not run the app from inside the zip file.

**Step 2. Open a terminal in the project folder.** Open the folder that contains `emotion_detection.py`, right-click an empty area and choose **Open in Terminal**.

**Step 3. Create a virtual environment and install the packages** (once only):

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

TensorFlow is a large download (about 350 MB), so this can take several minutes. If the connection drops, run the same command again.

**Step 4. Fix OpenCV** (once only). DeepFace also installs a second copy of OpenCV that cannot open windows, which can break Live Camera. These two commands remove it and restore the right one:

```powershell
.venv\Scripts\python -m pip uninstall -y opencv-contrib-python-headless
```

```powershell
.venv\Scripts\python -m pip install --force-reinstall --no-deps opencv-python==4.10.0.84
```

pip may warn that DeepFace requires `opencv-contrib-python-headless`. You can ignore this warning.

**Step 5. Start the app.** There are two ways. Both open the same window.

**Option A: Desktop app.** Double-click `run.bat`, or run:

```powershell
.venv\Scripts\python emotion_detection.py
```

**Option B: Jupyter notebook.** Install Jupyter (once only):

```powershell
.venv\Scripts\python -m pip install notebook
```

Then open the notebook:

```powershell
.venv\Scripts\python -m notebook emotion_detection.ipynb
```

Run all the cells from top to bottom. The last cell opens the app window. If you do not see it, look behind the browser.

You can also open `emotion_detection.ipynb` in VS Code with the Python and Jupyter extensions. Choose the `.venv` kernel, then click **Run All**.

The window can take a little while to appear, because TensorFlow has to load first. The first analysis is also slower, because DeepFace downloads the model weights to `C:\Users\<YourName>\.deepface\weights\`. This happens only once.

---

## 4. How to use the app

### 📁 Upload Image

1. Click **Upload Image** and choose a `.jpg`, `.jpeg`, `.png`, `.bmp` or `.webp` photo.
2. The photo appears on the left. Every face has a colored box with its emotion and confidence.
3. The panel on the right shows the main emotion in English and Arabic, the number of faces, and a bar for each of the 7 emotions. If there are several faces, the panel shows the largest one.

### 📷 Live Camera

1. Click **Live Camera**. The webcam opens in its own window.
2. Each face gets a box, its emotion and 7 probability bars. A new face shows `...` until it has been analyzed.
3. Press **Q** in the camera window to return to the app.

### The 7 emotions

| Emotion | Arabic | Color |
|---|---|---|
| Happy | سعيد | Green |
| Sad | حزين | Blue |
| Angry | غاضب | Red |
| Surprise | مندهش | Yellow |
| Fear | خائف | Purple |
| Disgust | اشمئزاز | Orange |
| Neutral | محايد | Gray |

---

## 5. How it works

Each photo goes through 6 stages:

| Stage | What happens |
|---|---|
| 1. Load | The photo is read as a color image. Arabic file and folder names work |
| 2. Grayscale | A gray copy is made, because face detection needs only light and dark patterns |
| 3. Find faces | OpenCV's **Haar Cascade** returns a box around each face |
| 4. Prepare the face | **DeepFace** aligns and crops the face, then shrinks it to 48 × 48 gray pixels |
| 5. Recognize the emotion | A **convolutional neural network (CNN)** gives 7 percentages. The highest is the main emotion |
| 6. Show the result | Each face box is matched to its own emotion, then drawn on the image |

Live Camera uses the same stages. To stay fast, it finds faces in every frame but runs the neural network only on every 5th frame.

Both modes run in background threads, so the main window does not freeze. The [full documentation](docs/DOCUMENTATION.md) explains every stage in detail, with diagrams and formulas.

---

## 6. The model and the dataset

- **Model:** DeepFace's ready-made emotion CNN, with 5 convolution layers and about 1.49 million parameters.
- **Dataset:** the model was trained on **FER-2013**, which has about 35,900 grayscale face photos of 48 × 48 pixels, labeled with the 7 emotions above.
- **We did not train the model ourselves.** The project uses DeepFace's pre-trained weights, so the dataset is not included and is not needed to run the app.

---

## 7. The code

Everything is in `emotion_detection.py`. The notebook `emotion_detection.ipynb` has the same code, split into steps:

| Part | What it does |
|---|---|
| `emotion_bgr`, `emotion_hex`, `emotion_arabic` | The colors and Arabic name of each emotion |
| `analyze_faces()` | Runs DeepFace and gives every face its own result |
| `_match_boxes()`, `_iou()` | Match face boxes by how much they overlap |
| `main_face()` | Picks the largest face for the results panel |
| `draw_face_label()`, `draw_emotion_bar()`, `draw_info_panel()` | Draw the boxes, bars and header |
| `run_live_camera()` | The webcam loop |
| `EmotionDetectionApp` | The Tkinter window, its buttons and the photo analysis |
| `main()` | Starts the app |

**Package versions** (set in `requirements.txt`):

| Package | Version | Used for |
|---|---|---|
| `opencv-python` | 4.10.0.84 | Camera, images, face detection, drawing |
| `deepface` | 0.0.104 | Face preparation and the emotion model |
| `tensorflow` | 2.21.0 | Runs the neural network |
| `tf-keras` | 2.21.0 | Keras layers used by DeepFace |
| `numpy` | 2.4.6 | Images as number arrays |
| `pillow` | 13.0.0 | Shows images in the window |

---

## 8. Troubleshooting

| Problem | Solution |
|---|---|
| `python` is not recognized | Install Python 3.11, tick **"Add python.exe to PATH"**, then open a new terminal |
| `run.bat` says it cannot find the path | The virtual environment is missing. Do step 3 of the installation first |
| `ModuleNotFoundError` | Run `.venv\Scripts\python -m pip install -r requirements.txt` again |
| The installation stops or times out | Run the same command again |
| Live Camera fails with "The function is not implemented" | Do step 4 of the installation (Fix OpenCV) |
| "Could not open webcam" | Close other apps that use the camera (Teams, Zoom), and allow camera access in Windows privacy settings |
| "Failed to analyze image" the first time | Check the internet connection. The model weights have to download once |
| A face is not found | Use a clear, front-facing photo in good light |

---

## 9. Limitations

- It works best on clear, front-facing faces. Side views, masks and strong shadows are often missed.
- Similar expressions can be confused, such as fear with surprise, or sad with neutral.
- Live video can stutter on slower computers while the neural network runs.
- The app reads the **expression on a face**, not what a person truly feels. It should not be used to make decisions about people.

Ideas for future work are at the end of the [full documentation](docs/DOCUMENTATION.md#limitations-and-future-work).

---

## License

This project was developed for academic and educational purposes.
