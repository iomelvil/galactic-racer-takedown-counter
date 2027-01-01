# Galactic Racer Takedown Counter

<img width="2559" height="1439" alt="image" src="https://github.com/user-attachments/assets/f897ce52-f4e2-4689-b65b-598da20a3cf9" />


Counts your takedowns in *Star Wars: Galactic Racer* by listening for the takedown sound, and shows the count on top of the game. Windows 10/11.

It only listens to your PC's audio and draws its own window. It does not touch the game's files or memory.

This is an unofficial fan project, not affiliated with the game's makers.

## Download

Get `TakedownCounter.exe` from the **Releases** section of this page. You don't need Python.

The .exe is not signed, so Windows may show "Windows protected your PC". If you'd rather not run it, read the code here and [run it with Python](#run-it-with-python) instead.

## How to use it

1. In the game's display settings, choose **Borderless** or **Windowed**. Exclusive Fullscreen can hide the counter.
2. Connect your headset or speakers, then start the counter.
3. A console window opens. Keep it open, and switch to the game: `TAKEDOWNS 0` appears at the top left of your main screen. The counter hides when you switch to another window.
4. When the game makes sound, the console says `Hearing sound on: ...`.
5. Race. The number flashes red and goes up with each takedown.
6. To quit, close the console window.

| Key | Action |
|---|---|
| F6 | Subtract 1 |
| F7 | Add 1 |
| F8 (tap) | Reset the race count (the total is kept) |
| F8 (hold 2 seconds) | Reset the race count and the total |
| F9 | Save the last 30 seconds of audio to `captures` |

The total is saved in `takedowns.json`, next to the program.

**Playing online:** it hasn't been confirmed whether online races use anti-cheat. Check before using this online.

## Options

Add these after the program name in a terminal, for example `.\TakedownCounter.exe --x 1500 --size 24`

| Option | What it does |
|---|---|
| `--x 40 --y 40` | Position of the counter, in pixels |
| `--size 32` | Text size |
| `--device headset` | Only listen to outputs with "headset" in the name |
| `--threshold 0.30` | Lower it if takedowns are missed, raise it if it counts too many |
| `--always-show` | Show the counter even when the game isn't the active window |
| `--record` | Save the whole session's audio to `captures` |
| `--test file.wav` | Check a recording instead of listening live |

## Troubleshooting

- **NO SOUND HEARD:** nothing is playing, or your headset was connected after the counter started. Restart the counter.
- **Counter not visible:** it only shows while the game is the active window, so click into the game. If it's still missing, switch the game to Borderless or Windowed, or try `--always-show`.
- **Listening to the wrong output:** use `--device` with part of your headset's name.
- **Stopped counting after a game update:** the sound may have changed. See [Teaching it a new sound](#teaching-it-a-new-sound).

## How it works

The game plays the same takedown recording every time. The program keeps only the 4-12 kHz part of the audio, above most of the engine noise, and slides a 0.32-second copy of that recording along it (a matched filter). A score of 0.30 or more counts as a takedown.

The copy was made by lining up 8 recorded takedowns to the exact sample and averaging them, so the music and engine noise mostly cancelled out.

In the one 4-minute race recording it was checked against, the two takedowns scored 0.62 and 0.83, and nothing else scored above 0.11.

Screenshot of the sound extraction process
<img width="2497" height="1088" alt="image" src="https://github.com/user-attachments/assets/c147855f-bfd9-41b1-8ba5-ac53d349bcd6" />


## Run it with Python

```
python -m pip install numpy PyAudioWPatch
python takedown_counter.py
```

To build the .exe yourself, double-click `build_exe.bat`. The result is `dist\TakedownCounter.exe`.

## Teaching it a new sound

1. Run `python takedown_counter.py --record`, get several takedowns, then close it.
2. In Audacity, cut 5 to 10 different takedowns out of the recording in `captures`, about half a second to a second each. Export each as a 16-bit WAV into a folder named `templates`, next to the script.
3. Run `python takedown_counter.py --save-sound`
