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

The default pyautogui backend is **best-effort**: it cannot report a click or
button release that Windows refused, so the program cannot tell and the trace
marks its results `unknown`. `--backend sendinput` acknowledges every event
(and the program says so at start-up when it is not in use). Neither was run on
real Windows hardware while this was written; see the smoke test below.

## Gestures

| Gesture                                      | Action                                                         |
| -------------------------------------------- | -------------------------------------------------------------- |
| Index finger up                              | Move cursor                                                    |
| Quick thumb-index pinch                      | Left click                                                     |
| Two quick thumb-index pinches (within 0.4 s) | Double click, both clicks at the first click's locked position |
| Pinch and hold (0.25 s)                      | Drag; release to drop                                          |
| Thumb-middle pinch                           | Right click, one click when the pinch opens                    |
| Index + middle up (scroll pose)              | Scroll up / down / left / right (joystick style)               |

Right click uses its own 0.28 start / 0.40 release ratio and is ignored while a
left click, drag, scroll mode or fist is active. A short pinch is one left
click; two short pinches inside `PointerConfig.double_click_window` become one
double click (set it to 0 to disable pairing).

Like a mouse, the cursor does not move while the right click is pressed. When
the thumb-middle pinch starts, the cursor parks at where you were aiming about
200 ms earlier (the same lookback as the left click), the click is sent there
when the pinch opens, and the cursor then stays put for
`PointerConfig.right_click_settle` (0.20 s; 0 turns it off) so the opening
fingers cannot drag it away as the menu appears. Fingers resting together for
longer than `PointerConfig.right_pinch_timeout` (1.0 s) are treated as "not a
click": the cursor is released and nothing fires when they open.

One gesture owns the hand at a time: while a thumb-middle pinch is held, a
thumb-index pinch cannot start (and the other way round); if both close in the
same frame the left pinch wins. The pinch that owned the hand when a frame
began keeps it for that whole frame: the other pinch cannot start on the very
frame the owner releases, it has to open once and close again. A second quick pinch is snapped onto the first
click only when it lands within `PointerConfig.double_click_snap_px` (30 px) of
it; aimed at another spot it clicks there. `pinch_confirm_frames` (default 1)
can require several consecutive frames before a pinch counts. Scrolling uses
`scroll_speed` (vertical, 200) and `hscroll_speed` (horizontal, 240) wheel units
per tick, and one delayed frame can add at most `scroll_max_dt` (0.10 s) of
scrolling. The hand is rejected only when its landmarks are unusable; MediaPipe's
left/right confidence is ignored unless you pass `--min-hand-score 0.6`.

The cursor never jumps when it starts following the finger again after a click,
a drop, the right-click hold, scrolling or a tracking loss: the gap is faded out
over `PointerConfig.release_glide_seconds` (0.20 s; 0 = jump at once). A pinch
that lost to the other pinch must open before it can start, and a right click
between two left clicks ends the pending double-click pair. The double-click
pairing is the app's own approximation (0.40 s, 30 px), not Windows' configured
double-click time and rectangle. `--pinch-confirm-frames N` (default 1) rejects
one-frame glitches at the cost of about one frame of delay per extra frame.

A pinch that is still closed when you leave scroll mode must be opened once
before it can click, so leaving the scroll pose never fires a click. A hand that
drops out for a moment (up to `lost_grace`, 0.20 s) and comes back elsewhere is
glided to, not jumped to; a drag in progress survives such a gap.

If Windows refuses to release a mouse button, the app does not forget it: the
release is retried every frame, no new press starts until it is accepted, and
the overlay shows "Mouse button release was rejected: retrying". The SendInput
backend also remembers a refused release (`buttons_held()`) and retries it on
its next move. Vertical scroll units are raw Windows wheel units in both
backends (pyautogui's Windows `_scroll` passes them to `mouse_event` unscaled).
Hands whose landmarks are malformed are dropped before anything draws them.

With `--backend sendinput`, input that Windows refuses (elevated window, locked
desktop) is counted and the overlay shows a warning.

## Finding out why a click failed

`python python/main.py --trace trace.csv` writes one row per loop pass and a
`trace.csv.meta.json` naming the backend and every setting. Columns:
`kind` (`frame`, or `no_frame` for a pass without a camera frame), `hand`,
`handedness_score` (MediaPipe's left/right confidence, not landmark quality),
`raw` and `stable` gesture (stable is what the controller acts on), `label`,
`fist`, both pinch ratios, pinch/drag state, the two wait-for-open flags,
`release_pending`, `held` (buttons the adapter could not release), cursor
position, `events` (button calls with position), `results` (what the backend
answered: `ok`, `REFUSED`, `unknown`, `ERR:...`) and `proc_ms`.
Do about ten failing right clicks and read the rows around them. Do not commit
trace files (they are in `.gitignore`).

## Right click: the gates a real trace showed

In one 50-attempt session, 36 right pinches clicked. Of the 14 that did not:
7 were held longer than `right_pinch_timeout` (1.0 s; those count as a resting
hand, not a click) - raise it with `--right-pinch-timeout 2.0` if you click
slowly; 5 opened while the hand was classified as a fist and the old release
test threw the click away (now only the *start* of a pinch is fist-tested;
`--right-release-fist-guard` restores the old rule); 2 were scroll mode or a
left-to-right handoff. Whether a given miss was intent is not something the
trace can prove, which is why the timeout default is unchanged.

## Safety: refused releases and stalled frames

* A refused button release is retried every frame; while one is unresolved
  (`release_pending`, or `buttons_held()` on the SendInput adapter) nothing
  presses: no left click, drag or right click. The SendInput adapter also stops
  moving the pointer until the release is accepted. The same retry applies when
  scroll mode interrupts a drag.
* A watchdog thread releases a held button or pinch when no frame was
  processed for `--watchdog-seconds` (default 1.0; `--no-watchdog` turns it
  off). After it fires, the hand must open once before anything starts. It
  needs the stalled code to let other Python threads run; whether MediaPipe's
  blocking call does was not established.
* `lost_grace`, `scroll_ticks_per_sec`, `scroll_speed` and `hscroll_speed` are
  validated: finite numbers, whole wheel units (non-zero, at most 12000).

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
9. With `--trace`, do 20 right clicks and 20 left clicks: no right click may
   directly follow a left click, and `results` should never say `REFUSED`.
