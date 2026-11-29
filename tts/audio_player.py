import os
import shutil
import subprocess
import sys

STINGER_MAP = (
    ("Task started", "whistle.wav"),
    ("Turn aborted", "whistle.wav"),
    ("Command finished (exit 0)", "cheer.wav"),
    ("Approval needed", "var_beep.wav"),
)


def detect_player():
    """Return the first available audio playback command for the current platform."""
    if sys.platform == "darwin" and shutil.which("afplay"):
        return ["afplay"]
    for cmd in ("paplay", "aplay", "afplay"):
        if shutil.which(cmd):
            return [cmd]
    return None


def select_stinger(event_text, stinger_dir="./sfx"):
    """Return path to a matching WAV stinger if it exists on disk, else None."""
    for prefix, filename in STINGER_MAP:
        if event_text.startswith(prefix):
            path = os.path.join(stinger_dir, filename)
            if os.path.isfile(path):
                return path
    return None


def play_audio(wav_path, player_cmd=None):
    """Play a WAV file using the detected system player or sounddevice fallback."""
    cmd = player_cmd if player_cmd is not None else detect_player()
    if cmd:
        subprocess.run(cmd + [wav_path], check=False)
        return True
    try:
        import scipy.io.wavfile
        import sounddevice as sd

        rate, data = scipy.io.wavfile.read(wav_path)
        sd.play(data, rate)
        sd.wait()
        return True
    except ImportError:
        return False


def play_with_stinger(event_text, tts_wav_path, stinger_dir="./sfx"):
    """Play an optional stadium stinger before the TTS audio."""
    stinger = select_stinger(event_text, stinger_dir=stinger_dir)
    if stinger:
        play_audio(stinger)
    return play_audio(tts_wav_path)
