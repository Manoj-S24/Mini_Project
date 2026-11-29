# Camera-Based Universal Gesture Pointing System (Windows)

Control the Windows mouse with your hand through a normal webcam.
MediaPipe finds the hand, a C engine smooths the cursor, pyautogui sends the input.

## Setup (Windows 10/11, 64-bit)
1. Install 64-bit Python 3.10 or newer. Current MediaPipe 1.x publishes one universal Windows wheel (`py3-none-win_amd64`), so 3.13 works. Older 0.10.x wheels are tied to specific Python versions; if pip cannot find one, upgrade MediaPipe or use Python 3.12.
2. `pip install -r requirements.txt`
3. Download the model: `curl -L -o models/hand_landmarker.task <hand_landmarker URL from the MediaPipe docs>`
4. (Optional but recommended) build the C engine, 64-bit to match Python:
   - MinGW-w64: `gcc -O2 -shared -o python/cursor_engine.dll python/cursor_engine.c`
   - MSVC (x64 Native Tools): `cl /LD /O2 python/cursor_engine.c /Fe:python/cursor_engine.dll`
   If the DLL is missing, fails to load, or is older than `cursor_engine.c` (the DLL committed on the `test` branch is), the app prints why and uses an identical Python filter instead, so smoothing settings always take effect. Rebuild the DLL to use the C engine.

## Run
`python python/main.py` (`--camera N` to pick another camera)

## Gestures
| Gesture | Action |
|---|---|
| Index finger up | Move cursor |
| Quick thumb-index pinch | Left click |
| Pinch and hold (0.25 s) | Drag; release to drop |
| Scroll pose | Scroll up / down / left / right |

## Hotkeys (work from any window)
- **Ctrl+Alt+Q** quit
- **Ctrl+Alt+P** pause / resume (releases any held button)
- Emergency stop: move the real mouse to the top-left screen corner (pyautogui fail-safe).

## Windows notes
- Windows blocks input into elevated (Administrator) windows unless this app is also run as Administrator.
- Keep one monitor scale per run; the app turns on DPI awareness at start.

## Tests
`pip install -r requirements-dev.txt` then `python -m pytest tests`
The tests use fake camera/mouse objects, so they run without a webcam; the
Windows-only calls (real mouse, hotkeys) still need a quick manual check on a PC.
