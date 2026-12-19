# Live mode: try boxdraft on your webcam

`boxdraft live` opens your camera (or a video file), sends frames to LocateAnything-3B
through locate-anything.cpp, and draws the boxes it finds for the classes you type.
Press `s` to keep a frame with its boxes; the frames you keep form a run folder that
`boxdraft review` and `boxdraft export` read like any other.

![The live window, with boxes and the status bar](live.jpg)

<sub>The live window running on a video of a COCO image, with detections that
LocateAnything-3B produced for it (recorded by locate-anything.cpp), not a live camera.</sub>

**It is not real time.** LocateAnything-3B is a 3B-parameter vision-language model, so one
frame takes seconds, not milliseconds (see [How fast is it](#how-fast-is-it)). The camera
picture keeps moving while the model works on the newest frame in the background, and
the boxes update each time a result comes back. The status bar says how old they are.

You need four things, set up once:

1. [locate-anything.cpp built as a shared library](#1-build-locate-anythingcpp)
2. [a LocateAnything GGUF model](#2-download-a-model)
3. [boxdraft with OpenCV](#3-install-boxdraft)
4. [a test on a photo, then the camera](#4-run-it)

## 1. Build locate-anything.cpp

You need git, CMake 3.18 or newer and a C++17 compiler.

### macOS (Apple Silicon)

```sh
xcode-select --install          # compiler, once
brew install cmake              # or download CMake from cmake.org
git clone --recursive https://github.com/mudler/locate-anything.cpp
cd locate-anything.cpp
cmake -B build -DLA_SHARED=ON -DLA_GGML_METAL=ON
cmake --build build -j
ls build/liblocate_anything.dylib build/examples/cli/locate-anything-cli
```

`-DLA_GGML_METAL=ON` runs the model on the Mac's GPU. On an Intel Mac leave it out.

### Linux with an NVIDIA GPU

Install the CUDA toolkit first (`nvcc --version` should work), then:

```sh
git clone --recursive https://github.com/mudler/locate-anything.cpp
cd locate-anything.cpp
cmake -B build -DLA_SHARED=ON -DLA_GGML_CUDA=ON
cmake --build build -j
ls build/liblocate_anything.so build/examples/cli/locate-anything-cli
```

Without a GPU, drop `-DLA_GGML_CUDA=ON`. The engine moves the **whole** model to the GPU;
if it runs out of video memory, run on the CPU with `LA_DEVICE=cpu` in front of the command.

### Windows

locate-anything.cpp does not document Windows builds, so this is a best effort. From the
"x64 Native Tools Command Prompt for VS 2022" (Visual Studio with "Desktop development
with C++"), add `-DLA_GGML_CUDA=ON` if the CUDA toolkit is installed:

```bat
git clone --recursive https://github.com/mudler/locate-anything.cpp
cd locate-anything.cpp
cmake -B build -DLA_SHARED=ON -DCMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON
cmake --build build --config Release -j
dir build\Release\locate_anything.dll build\examples\cli\Release\locate-anything-cli.exe
```

`CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS` is needed because the library does not mark its
functions for export on Windows. If the DLL does not build or load but the `.exe` does,
use `--backend cli --cli-bin path\to\locate-anything-cli.exe` instead of `--lib` below.
That works, but reloads the model for every frame, so each frame takes several seconds
longer.

## 2. Download a model

Prebuilt GGUFs are at
[mudler/locate-anything.cpp-gguf](https://huggingface.co/mudler/locate-anything.cpp-gguf).
They are derived from NVIDIA's LocateAnything-3B and come under **NVIDIA's model
license**, not boxdraft's MIT license: read it on the
[model card](https://huggingface.co/nvidia/LocateAnything-3B) before you use them.

| file | size | pick it when |
| --- | --- | --- |
| `locate-anything-q8_0.gguf` | 6.3 GB | you have 16 GB of RAM or more (recommended, same boxes as full precision) |
| `locate-anything-q4_k.gguf` | 4.7 GB | 8 GB of RAM, or a GPU with 6 GB of video memory |

```sh
mkdir -p models
curl -L -o models/locate-anything-q8_0.gguf \
  https://huggingface.co/mudler/locate-anything.cpp-gguf/resolve/main/locate-anything-q8_0.gguf
```

(Or download it from the page in your browser.)

## 3. Install boxdraft

You need Python 3.10 or newer (`python3 --version`; on a Mac, `brew install python` if it
is older).

```sh
git clone https://github.com/victorbarrera1/boxdraft
cd boxdraft
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e '.[live]'             # boxdraft + OpenCV
```

## 4. Run it

The examples assume `locate-anything.cpp` and `boxdraft` sit side by side. Set the paths
once so the commands stay short (Windows: `set NAME=value` instead of `export`):

```sh
export LOCATE_ANYTHING_LIB=../locate-anything.cpp/build/liblocate_anything.dylib   # .so on Linux, .dll on Windows
export LOCATE_ANYTHING_MODEL=../locate-anything.cpp/models/locate-anything-q8_0.gguf
```

**First, one photo** (checks the build and the model before the camera is involved):

```sh
boxdraft label path/to/photo.jpg --out photo-run --backend capi --mode slow --classes "person, cup"
boxdraft review photo-run          # open photo-run/review.html
```

**Then the camera:**

```sh
boxdraft live --classes "person, cup, phone=cell phone|phone"
```

| key | what it does |
| --- | --- |
| `s` | save the frame the boxes belong to, with its boxes |
| space | pause or resume detection (the picture keeps moving) |
| `q` or Esc | quit |

Saved frames go to `boxdraft-live/images/` and their boxes to `boxdraft-live/labels.json`.
Turn them into a dataset:

```sh
boxdraft review boxdraft-live                 # check the boxes in your browser
boxdraft export boxdraft-live --format yolo   # or coco / voc
```

A later `boxdraft live` with the same `--out` and classes adds to the same folder.

Useful options:

| option | |
| --- | --- |
| `--camera 1` | another camera (on a Mac, 0 can be an iPhone via Continuity Camera) |
| `--size 384` | send a smaller copy of each frame to the model: faster, misses small objects (default 512, `0` = full frame) |
| `--auto-save` | save every frame the model finishes, hands free |
| `--video clip.mp4 --stride 15` | use a video file instead of the camera, one frame in 15 |
| `--prompt-mode per-class` | one prompt per class: slower, but the label comes from your class list |
| `--no-window` | print the detections instead of showing a window |

## How fast is it

These numbers come from the locate-anything.cpp README, not from a run of boxdraft, so
take them as a rough guide:

- On a 16-core Ryzen 9 9950X3D, CPU only, `q8_0` in `slow` mode takes about **4.9 s** for
  a 448×448 image.
- A 6-core CPU such as a Ryzen 5 5600 should take roughly two to three times longer:
  expect **10 to 15 s per frame**.
- On a GPU it is faster (the upstream benchmark uses an NVIDIA GB10). A GTX 1660 Super has
  6 GB of video memory, so `q8_0` does not fit; try `q4_k`, and fall back to
  `LA_DEVICE=cpu` if CUDA runs out of memory.
- On Apple Silicon with Metal, speed depends on the chip; it has not been measured here.

What makes it faster: `--mode slow` (the default for `live`; on CPU it beats `hybrid` and
`fast` in the upstream benchmark), a smaller `--size`, fewer classes, and fewer objects
in view (the model writes one box at a time).

## When something goes wrong

- **"could not open camera 0"**: close other apps using the camera. On macOS, allow
  camera access for your terminal app in System Settings > Privacy & Security > Camera,
  then open a new terminal. Try `--camera 1`.
- **"live mode needs OpenCV"**: `pip install -e '.[live]'` inside the virtual environment.
- **"could not load model"**: check the path in `LOCATE_ANYTHING_MODEL` and that the
  download finished (the file size should match the table above).
- **The window shows the camera but no boxes for a long time**: that is the model's first
  frame. Watch the status bar; on a CPU the first result can take 15 s or more.
- **Boxes trail behind moving objects**: they belong to the frame the model last finished.
  Hold still, or press `s` and check the saved frame, which always matches its boxes.
