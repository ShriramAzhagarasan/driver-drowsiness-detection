"""Audible alarm and optional e-mail alert, both non-blocking."""
import logging
import os
import platform
import shutil
import smtplib
import subprocess
import tempfile
import threading
import time
import wave
from email.mime.text import MIMEText
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def _make_beep(path: Path, freq=880, seconds=0.6, rate=22050):
    t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
    tone = (np.sin(2 * np.pi * freq * t) * (t * 40 % 1 < 0.6))  # pulsed tone
    pcm = (tone * 0.6 * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


class Alarm:
    """Plays a short beep using the OS player; never overlaps itself."""

    def __init__(self, sound_file=None, enabled=True):
        self.enabled = enabled
        self._proc = None
        if sound_file is None:
            sound_file = Path(tempfile.gettempdir()) / "drowsiness_beep.wav"
            if not sound_file.exists():
                _make_beep(sound_file)
        self.sound_file = str(sound_file)
        system = platform.system()
        if system == "Darwin":
            self._cmd = ["afplay", self.sound_file]
        elif system == "Linux":
            player = shutil.which("paplay") or shutil.which("aplay")
            self._cmd = [player, self.sound_file] if player else None
        else:
            self._cmd = None  # Windows uses winsound below

    def stop(self):
        """Cut the sound off immediately (driver has opened their eyes)."""
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
        elif self._cmd is None and platform.system() == "Windows":
            import winsound
            winsound.PlaySound(None, winsound.SND_PURGE)

    def trigger(self):
        if not self.enabled or (self._proc is not None and self._proc.poll() is None):
            return
        if self._cmd:
            self._proc = subprocess.Popen(self._cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif platform.system() == "Windows":
            import winsound
            winsound.PlaySound(self.sound_file, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NOSTOP)


class EmailAlert:
    """Sends one e-mail per drowsy episode, at most every `cooldown_s` seconds.

    Configured purely through environment variables so no credentials live in
    the code: SMTP_HOST, SMTP_PORT (587), SMTP_USER, SMTP_PASSWORD (use an app
    password), ALERT_FROM (defaults to SMTP_USER), ALERT_TO.
    """

    def __init__(self, cooldown_s=120.0):
        self.cooldown_s = cooldown_s
        self._last_sent = -float("inf")
        self.cfg = {k: os.environ.get(k) for k in
                    ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD", "ALERT_FROM", "ALERT_TO")}
        missing = [k for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "ALERT_TO") if not self.cfg[k]]
        if missing:
            raise ValueError(f"E-mail alerts need these environment variables: {', '.join(missing)}")

    def trigger(self, details: str):
        now = time.monotonic()
        if now - self._last_sent < self.cooldown_s:
            return
        self._last_sent = now
        threading.Thread(target=self._send, args=(details,), daemon=True).start()

    def _send(self, details: str):
        c = self.cfg
        msg = MIMEText(f"The driver appears to be drowsy.\n\n{details}\n"
                       f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        msg["Subject"] = "Drowsiness Alert!"
        msg["From"] = c["ALERT_FROM"] or c["SMTP_USER"]
        msg["To"] = c["ALERT_TO"]
        try:
            with smtplib.SMTP(c["SMTP_HOST"], int(c["SMTP_PORT"] or 587), timeout=15) as s:
                s.starttls()
                s.login(c["SMTP_USER"], c["SMTP_PASSWORD"])
                s.send_message(msg)
            log.info("Drowsiness e-mail sent to %s", c["ALERT_TO"])
        except Exception as e:  # never crash the video loop over e-mail
            log.warning("Could not send alert e-mail: %s", e)
