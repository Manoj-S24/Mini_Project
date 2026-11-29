# Camera-Based Universal Gesture Pointing System (Windows)

Control the Windows mouse with your hand through a normal webcam.
MediaPipe finds the hand, a C engine smooths the cursor, pyautogui or
SendInput sends the input.

## Setup (Windows 10/11, 64-bit)
1. Install 64-bit Python 3.10 or newer. Current MediaPipe 1.x publishes one
   universal Windows wheel (`py3-none-win_amd64`), so 3.13 works. Older 0.10.x
   wheels are tied to specific Python versions; if pip cannot find one, upgrade
   MediaPipe or use Python 3.12.
2. `pip install -r requirements.txt`
3. Download the model: `curl -L -o models/hand_landmarker.task <hand_landmarker URL from the MediaPipe docs>`

## Build the C cursor engine (optional, recommended)
Build 64-bit to match Python:
- MinGW-w64: `gcc -O2 -shared -o python/cursor_engine.dll python/cursor_engine.c`
- MSVC (x64 Native Tools): `cl /LD /O2 python/cursor_engine.c /Fe:python/cursor_engine.dll`

`cursor_filter.load_engine()` loads the DLL only if it exports the current
interface (`set_smoothing_params`, i.e. the One Euro build). A missing, broken
or stale DLL is rejected with a rebuild hint and the identical Python filter
takes over, so smoothing settings always take effect. Binaries are gitignored;
rebuild after changing `cursor_engine.c`.

## Run
`python python/main.py` (`--camera N` to pick another camera)

`--backend pyautogui` (default) or `--backend sendinput`. SendInput maps 0..65535
across the whole virtual desktop, so one gesture reaches monitors left of or
above the primary; use it on multi-monitor setups.

## Gestures
| Gesture | Action |
|---|---|
| Index finger up | Move cursor |
| Quick thumb-index pinch | Left click |
| Two quick thumb-index pinches (within 0.4 s) | Double click, both clicks at the first click's locked position |
| Pinch and hold (0.25 s) | Drag; release to drop |
| Thumb-middle pinch | Right click, one click when the pinch opens |
| Index + middle up (scroll pose) | Scroll up / down / left / right (joystick style) |

Right click uses its own 0.28 start / 0.40 release ratio and is ignored while a
left click, drag, scroll mode or fist is active. A short pinch is one left
click; two short pinches inside `PointerConfig.double_click_window` become one
double click (set it to 0 to disable pairing).

## Tuning the left click (when a pinch is missed)

Press **D**, then pinch as tightly as you normally do. The overlay line
`pinch ratio=… min=… state=… fist=…` shows the live ratio, the lowest ratio
seen this run, whether the controller is pinching/dragging, and whether the
hand was classified as a fist.

If `min` never gets below the start threshold (0.33), raise the start slightly
and keep the release above it:

```bash
python python/main.py --pinch-threshold 0.40 --release-threshold 0.54
```

- `--pinch-threshold` (default 0.33): lower it for an easier pinch, raise it if
  closed hands click by accident.
- `--release-threshold` (default 0.47): must be above the start; raise it if a
  click turns into a drag because the hand does not open far enough.
- `--hold-threshold` (default 0.25 s): how long a pinch is held before it drags.
- `--fist-override` (default 0 = off): set it to about 0.18 if the overlay says
  `fist=yes` while you pinch — a pinch tighter than this then clicks even when
  the fist classifier disagrees.

The startup line prints the values in use, and invalid combinations are
rejected before the camera or mouse is opened.

## Hotkeys (work from any window)
- **Ctrl+Alt+Q** quit
- **Ctrl+Alt+P** pause / resume (releases any held button)
- **D** in the camera window: show / hide the diagnostics overlay
- **Q** in the camera window, Ctrl+C in the terminal, or the pyautogui
  fail-safe (real mouse pushed into the top-left corner) also stop it.

## Diagnostics overlay
Press **D**: raw gesture beside the debounced one, pinch ratio, FPS,
capture-to-mouse-event latency (p50 / p95 over the last 120 frames), the active
cursor engine (`dll` or `python`) and the paused state. When the foreground
window belongs to a higher-integrity process the overlay also says
"Target window is elevated: run as Administrator", because Windows silently
drops input sent to it.

## Windows notes
- Windows blocks input into elevated (Administrator) windows unless this app is
  also run as Administrator (UIPI). The overlay warns when that is the case.
- Keep one monitor scale per run; the app turns on DPI awareness at start.
- Multi-monitor: prefer `--backend sendinput`.

## Tests
`pip install -r requirements-dev.txt` then `python -m pytest tests`

The tests use fake camera / mouse / hand objects, so they run without a webcam
or a desktop. On Windows three tests skip by design: two need `gcc` on a POSIX
machine to build `cursor_engine.c`, and one asserts the non-Windows error path.

## Manual smoke test on a real Windows PC
1. `python python/main.py`, confirm `Cursor engine: C library` after building
   the DLL (or the fallback message and Python engine when it is stale).
2. Move with the index finger; pinch quickly for one left click; pinch and hold
   for drag; release to drop.
3. Thumb-middle pinch: exactly one right click on release, none during a drag.
4. Two quick pinches open a folder (double click), not two separate clicks.
5. Index + middle scroll pose scrolls; entering it during a drag releases the
   button.
6. Press D: overlay shows raw/stable gesture, ratio, FPS, latency, engine.
7. Ctrl+Alt+P pauses (button released), Ctrl+Alt+Q quits from another window.
8. Focus an elevated window: overlay shows the elevation warning.
