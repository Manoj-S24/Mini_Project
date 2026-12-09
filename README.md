# Universal Gesture Pointer

A Windows desktop application that uses a webcam to control the mouse pointer and trigger selected Windows shortcuts with hand gestures. Hand tracking is provided by MediaPipe Tasks; cursor movement is smoothed by a native C engine when available, with a Python fallback.

## Features

- Move the pointer with the index finger.
- Left-click, double-click, right-click, drag and drop, and vertical or horizontal scrolling.
- Use the other hand to trigger a small, predefined set of Windows shortcuts.
- Select either the PyAutoGUI or native `SendInput` mouse backend.
- Run with the C cursor engine or the built-in Python implementation.
- View live diagnostics and record CSV traces when investigating input or gesture issues.
- Release held mouse buttons when tracking is lost, the application is paused, or the frame loop stalls.

## Requirements

- Windows 10 or Windows 11, 64-bit.
- 64-bit Python 3.10–3.14.
- A webcam.
- A working display session; this application sends input to the active Windows desktop.
- A C compiler is optional and is only needed to build the native cursor engine.

The project uses the MediaPipe Tasks API. Refer to the [MediaPipe Python setup guide](https://developers.google.com/edge/mediapipe/solutions/setup_python) for current platform and Python compatibility information.

## Installation

Clone the repository and open the project directory:

```powershell
git clone https://github.com/Manoj-S24/Mini_Project.git
cd Mini_Project
```

Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the application dependencies:

```powershell
python -m pip install -r requirements.txt
```

The MediaPipe model is included in the repository at `models/hand_landmarker.task`. No separate model download is required for a normal clone. If that file is missing from your copy, download the official Hand Landmarker model:

```powershell
curl.exe -L "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -o models\hand_landmarker.task
```

See the [MediaPipe Hand Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) for details about the model and landmark output.

## Build the native cursor engine (optional)

The application can run without compiling the C engine. When `python/cursor_engine.dll` is unavailable or incompatible, the program uses the Python implementation automatically.

To build the DLL with MinGW-w64 GCC from the repository root:

```powershell
gcc -O2 -shared -o python\cursor_engine.dll python\cursor_engine.c
```

Or, from an x64 Native Tools Command Prompt for Visual Studio:

```bat
cl /LD /O2 python\cursor_engine.c /Fe:python\cursor_engine.dll
```

Use a 64-bit compiler to match the 64-bit Python installation. Rebuild the DLL after modifying `python/cursor_engine.c`. The DLL is a build output and is not stored in the repository.

At startup, the application reports whether it loaded the C library or selected the Python fallback.

## Run

Start the application using the default camera and mouse backend:

```powershell
python python\main.py
```

Select a camera by index:

```powershell
python python\main.py --camera 1
```

Use the native Windows `SendInput` mouse backend:

```powershell
python python\main.py --backend sendinput
```

Show all available command-line options:

```powershell
python python\main.py --help
```

The default backend is `pyautogui`. It is best-effort: it does not report whether Windows accepted or rejected an individual mouse event. The `sendinput` backend reports the number of input events accepted by Windows and maps coordinates across the virtual desktop, including monitors positioned to the left of or above the primary display. An accepted event does not guarantee that the target application acted on it; Windows security restrictions can still block input to elevated applications.

## Mouse gestures

Use the physical right hand for pointer control. The default hand-label mode is `swap`; the application prints the detected hand mapping at startup.

| Gesture                                                       | Action                                               |
| ------------------------------------------------------------- | ---------------------------------------------------- |
| Index finger extended                                         | Move the pointer                                     |
| Quick thumb–index pinch and release                           | Left-click                                           |
| Two quick thumb–index pinches                                 | Double-click                                         |
| Thumb–index pinch held for 0.25 seconds                       | Start dragging; open the pinch to drop               |
| Thumb–middle pinch and release                                | Right-click                                          |
| Index and middle fingers extended, with ring and pinky folded | Scroll vertically or horizontally by moving the hand |

A left click is paired into a double-click when the second pinch occurs within 0.40 seconds and lands within 30 pixels of the first click. This pairing is controlled by the application; it does not use the Windows double-click time or distance settings.

The cursor is held at the intended click position during a pinch. Right-click is sent when the thumb–middle pinch opens. A right pinch held longer than the default 1-second timeout is treated as a resting hand and does not click.

The pointer controller prevents left- and right-pinch actions from starting at the same time. After tracking loss or a mode change, the hand may need to open before another pinch can begin. Short tracking gaps are tolerated, and cursor movement resumes with a brief glide instead of an immediate jump.

## Left-hand shortcuts

The physical left hand is used for shortcuts. Finger states are read in this order: **thumb, index, middle, ring, pinky**. In the patterns below, `1` means extended and `0` means folded.

| Hand pattern | Action                                                                            |
| ------------ | --------------------------------------------------------------------------------- |
| `01111`      | Task View (`Win` + `Tab`)                                                         |
| `01000`      | Minimize the foreground application window                                        |
| `01100`      | Restore and maximize the most recently used eligible minimized application window |
| `01110`      | File Explorer (`Win` + `E`)                                                       |
| `11000`      | Snipping Tool (`Win` + `Shift` + `S`)                                             |
| `00000`      | Request workstation lock (`Win` + `L`)                                            |

Show an open palm (`11111`) to arm shortcut recognition. The open palm must be stable for at least 0.28 seconds and 3 frames. Each shortcut is triggered once; show the open palm again before triggering another one. Normal shortcut poses require 0.36 seconds and 4 frames, Task View requires 0.55 seconds and 6 frames, and Lock Screen requires 1 second and 8 frames.

The minimize action targets the foreground application window. The maximize action restores and maximizes the most recently used eligible minimized application window; it does not maximize an arbitrary window that is already open in its normal state. The camera preview is excluded from both window operations.

Task View, File Explorer, Snipping Tool, and Lock Screen are sent as keyboard chords. A `SENT` result means Windows accepted the input events; it does not confirm that the requested screen or application state changed. The minimize and maximize operations use native window calls and check the resulting window state.

## Configuration

The main gesture settings can be changed from the command line.

| Option                   | Default              | Description                                                                                          |
| ------------------------ | -------------------- | ---------------------------------------------------------------------------------------------------- |
| `--camera N`             | First working camera | Use camera index `N`.                                                                                |
| `--backend`              | `pyautogui`          | Select `pyautogui` or `sendinput`.                                                                   |
| `--hand-labels`          | `swap`               | Select `swap` or `as-is` if MediaPipe's labels do not match the physical hands shown in the preview. |
| `--pinch-threshold`      | `0.33`               | Thumb–index ratio required to start a left pinch.                                                    |
| `--release-threshold`    | `0.47`               | Ratio required to release a left pinch. Must be greater than the start threshold.                    |
| `--hold-threshold`       | `0.25` seconds       | Pinch duration required to begin dragging.                                                           |
| `--right-pinch-timeout`  | `1.0` second         | Maximum thumb–middle hold duration that can produce a right-click.                                   |
| `--pinch-confirm-frames` | `1`                  | Consecutive frames required to confirm a pinch.                                                      |
| `--min-hand-score`       | `0` (disabled)       | Optional MediaPipe handedness-confidence threshold for the pointer hand.                             |
| `--watchdog-seconds`     | `1.0` second         | Release a held mouse button if no frame is processed for this period.                                |
| `--no-watchdog`          | Off                  | Disable the mouse-button watchdog.                                                                   |

For example, to make the left pinch easier to detect while keeping a higher release threshold:

```powershell
python python\main.py --pinch-threshold 0.40 --release-threshold 0.54
```

The application validates the pinch thresholds before opening the camera. The release threshold must be greater than the pinch threshold.

## Diagnostics and trace files

Press **D** in the camera window to show or hide the diagnostics overlay. It displays the current gesture state, pinch information, frame rate, capture-to-input latency, cursor engine, and relevant input warnings.

To record pointer recognition and mouse events:

```powershell
python python\main.py --trace trace.csv
```

To record left-hand shortcut recognition and execution details:

```powershell
python python\main.py --shortcut-trace shortcut-trace.csv
```

The pointer trace records per-frame gesture state, cursor position, mouse events, backend responses, and processing time. The shortcut trace records hand routing, finger observations, recognizer state, commands, and execution results. Use these files to inspect the frames surrounding a missed action. Trace files can contain information about hand movement and desktop input; keep them local and review them before sharing.

## Keyboard controls

| Key                          | Action                          |
| ---------------------------- | ------------------------------- |
| `D` in the camera window     | Toggle the diagnostics overlay  |
| `Q` in the camera window     | Quit                            |
| `Ctrl` + `Alt` + `P`         | Pause or resume pointer control |
| `Ctrl` + `Alt` + `Q`         | Quit from another window        |
| `Ctrl` + `C` in the terminal | Stop the application            |

Pausing releases any held mouse button. The application also attempts to release held input during shutdown. With the default PyAutoGUI backend, moving the physical mouse to the top-left corner triggers PyAutoGUI's fail-safe.

## Troubleshooting

**The camera does not open**

Close other applications that may be using the webcam, then try another camera index with `--camera N`. The program searches for a working camera when no index is supplied.

**The pointer or shortcut hand is reversed**

Check the hand labels shown in the camera preview and try `--hand-labels as-is`. The default is `--hand-labels swap`.

**A pinch is not detected**

Press **D** to inspect the diagnostics overlay. For left-click tuning, press **D** and use the pinch information to check the minimum ratio reached. Adjust `--pinch-threshold` and `--release-threshold` together; the release threshold must remain higher. Increase `--pinch-confirm-frames` only when one-frame false pinches are a problem, since each additional frame adds recognition delay.

**Input does not reach an elevated application**

Windows may block input sent from a non-elevated process to an application running as Administrator. Run this application with the same integrity level as the target application when elevated input is required.

**The C cursor engine is not loaded**

Read the startup message. If the DLL is missing, built for a different architecture, or out of date, the application uses the Python engine. Rebuild `python/cursor_engine.dll` with a 64-bit compiler if you want to use the native implementation.

## Tests

Install the development dependencies and run the test suite:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest tests
```

## Project structure

```text
.
├── models/
│   └── hand_landmarker.task
├── python/
│   ├── main.py
│   ├── camera.py
│   ├── hand_tracker.py
│   ├── gesture_recognizer.py
│   ├── pointer_controller.py
│   ├── cursor_filter.py
│   ├── cursor_engine.c
│   ├── win_input.py
│   ├── shortcut_finger_detector.py
│   ├── shortcut_recognizer.py
│   ├── shortcut_controller.py
│   ├── window_cycler.py
│   ├── diagnostics.py
│   ├── trace_log.py
│   ├── shortcut_trace.py
│   └── watchdog.py
├── tests/
├── requirements.txt
└── requirements-dev.txt
```

## How it works

```text
Webcam
  └─ OpenCV camera capture
       └─ MediaPipe Hand Landmarker (up to two hands, 21 landmarks each)
            ├─ Right hand -> gesture recognizer -> pointer controller
            │                                └─ C or Python cursor filter
            │                                     └─ PyAutoGUI or SendInput
            └─ Left hand  -> finger detector -> shortcut recognizer
                                             └─ Windows shortcut controller
```

The pointer path uses the index fingertip for cursor positioning. The cursor filter smooths the mapped screen coordinates using a One Euro filter. The shortcut path independently classifies the left-hand finger pose, confirms it over time, and dispatches only the commands listed above.

## Windows input notes

- The application is designed for Windows and does not provide Linux or macOS input support.
- The `pyautogui` backend cannot confirm whether Windows accepted a mouse event. Use `--backend sendinput` when input acknowledgement or multi-monitor virtual-desktop coordinates are needed.
- Windows integrity-level restrictions can prevent input from reaching elevated applications.
- The shortcut recognizer sends a fixed allowlist of Windows actions; it does not execute arbitrary commands or user-defined key combinations.
