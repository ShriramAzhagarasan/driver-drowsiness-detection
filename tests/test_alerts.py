import time

import pytest

from drowsiness import alerts
from drowsiness.alerts import EmailAlert

ENV = {"SMTP_HOST": "smtp.test", "SMTP_PORT": "2525", "SMTP_USER": "bot@test",
       "SMTP_PASSWORD": "secret", "ALERT_TO": "family@test"}


class FakeSMTP:
    sent = []

    def __init__(self, host, port, timeout):
        self.host, self.port = host, port

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self):
        pass

    def login(self, user, password):
        assert (user, password) == ("bot@test", "secret")

    def send_message(self, msg):
        FakeSMTP.sent.append((self.host, self.port, msg))


@pytest.fixture
def env(monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    FakeSMTP.sent = []
    monkeypatch.setattr(alerts.smtplib, "SMTP", FakeSMTP)


def wait_for(n, timeout=2.0):
    end = time.time() + timeout
    while len(FakeSMTP.sent) < n and time.time() < end:
        time.sleep(0.01)


def test_requires_configuration(monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(ValueError, match="SMTP_HOST"):
        EmailAlert()


def test_sends_email_with_details(env):
    EmailAlert().trigger("Eyes closed for 2.0s")
    wait_for(1)
    host, port, msg = FakeSMTP.sent[0]
    assert (host, port) == ("smtp.test", 2525)
    assert msg["To"] == "family@test" and msg["From"] == "bot@test"
    assert "Eyes closed for 2.0s" in msg.get_payload()


def test_rate_limited(env):
    mailer = EmailAlert(cooldown_s=60)
    for _ in range(5):
        mailer.trigger("again")
    wait_for(2, timeout=0.3)
    assert len(FakeSMTP.sent) == 1


def test_smtp_failure_does_not_raise(env, monkeypatch):
    def boom(*a, **k):
        raise OSError("network down")
    monkeypatch.setattr(alerts.smtplib, "SMTP", boom)
    EmailAlert()._send("x")  # logs a warning instead of crashing the video loop
