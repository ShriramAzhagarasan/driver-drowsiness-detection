from drowsiness.monitor import DrowsinessMonitor, State


def run(monitor, timeline, fps=30):
    """timeline: list of (seconds, p_closed or None). Returns readings per frame."""
    out, t = [], 0.0
    for seconds, p in timeline:
        for _ in range(int(round(seconds * fps))):
            out.append((t, monitor.update(t, p)))
            t += 1.0 / fps
    return out


def states(readings):
    return [r.state for _, r in readings]


def test_alert_driver_is_awake():
    rs = run(DrowsinessMonitor(), [(20, 0.05)])
    assert states(rs)[-1] is State.AWAKE
    assert not any(r.alarm for _, r in rs)


def test_warms_up_before_judging():
    rs = run(DrowsinessMonitor(min_window_s=2.0), [(1.0, 0.05)])
    assert set(states(rs)) == {State.WARMING_UP}


def test_normal_blinks_never_alarm():
    # 300 ms blink every 4 s for a minute -> ~7.5% PERCLOS, below the drowsy line
    rs = run(DrowsinessMonitor(), [(3.7, 0.05), (0.3, 0.95)] * 15)
    assert not any(r.alarm for _, r in rs)
    assert states(rs)[-1] is State.AWAKE


def test_long_closure_fires_alarm_after_threshold():
    rs = run(DrowsinessMonitor(alarm_after_s=1.5), [(5, 0.05), (3, 0.95)])
    first_alarm = next(t for t, r in rs if r.alarm)
    assert 6.45 <= first_alarm <= 6.6          # 5 s awake + 1.5 s closed
    assert states(rs)[-1] is State.SLEEPING


def test_frequent_long_blinks_mark_drowsy_without_alarm():
    # 0.8 s closures every 4 s -> 20% PERCLOS: drowsy, but no single closure hits 1.5 s
    rs = run(DrowsinessMonitor(), [(3.2, 0.05), (0.8, 0.95)] * 8)
    late = rs[len(rs) // 2:]
    assert State.DROWSY in states(late)
    assert not any(r.alarm for _, r in late)


def test_high_perclos_means_sleeping():
    # eyes closed 1.2 s of every 2 s -> 60% PERCLOS
    rs = run(DrowsinessMonitor(), [(0.8, 0.05), (1.2, 0.95)] * 10)
    assert states(rs)[-1] is State.SLEEPING
    assert rs[-1][1].alarm


def test_recovers_when_eyes_open_again():
    rs = run(DrowsinessMonitor(window_s=10), [(5, 0.05), (3, 0.95), (15, 0.05)])
    assert states(rs)[-1] is State.AWAKE
    assert not rs[-1][1].alarm


def test_no_face_reported_after_grace_period():
    rs = run(DrowsinessMonitor(no_face_grace_s=1.0), [(5, 0.05), (0.5, None)])
    assert states(rs)[-1] is State.AWAKE        # short dropout: keep state
    rs = run(DrowsinessMonitor(no_face_grace_s=1.0), [(5, 0.05), (2, None)])
    assert states(rs)[-1] is State.NO_FACE


def test_no_face_does_not_count_as_closed_eyes():
    rs = run(DrowsinessMonitor(), [(5, 0.05), (10, None), (1, 0.05)])
    assert not any(r.alarm for _, r in rs)


def test_frame_rate_independent():
    timeline = [(5, 0.05), (0.8, 0.95), (3, 0.05), (2.0, 0.95)]
    slow, fast = run(DrowsinessMonitor(), timeline, fps=10), run(DrowsinessMonitor(), timeline, fps=60)
    first = lambda rs: next(t for t, r in rs if r.alarm)
    assert abs(first(slow) - first(fast)) < 0.11
    assert states(slow)[-1] == states(fast)[-1] == State.SLEEPING


# ---- regressions from live testing -------------------------------------------------
import random  # noqa: E402


def noisy(seconds, p, error_rate, fps=30, seed=0):
    """Frames whose classification is wrong `error_rate` of the time."""
    rng = random.Random(seed)
    return [(1 / fps, (1 - p) if rng.random() < error_rate else p) for _ in range(int(seconds * fps))]


def test_sleep_detected_despite_misread_frames():
    # Reported: eyes closed 6 s, no alarm. One misread "open" frame used to reset
    # the closure timer, so with ~10% per-frame errors 1.5 s was never reached.
    rs = run(DrowsinessMonitor(), [(6, 0.05)] + noisy(6, 0.95, error_rate=0.10))
    first = next(t for t, r in rs if r.alarm)
    assert 7.4 <= first <= 7.8          # 6 s awake + 1.5 s, not delayed by the glitches


def test_head_drop_keeps_counting_as_closure():
    # Eyes close, then the head drops forward and the face detector loses it.
    rs = run(DrowsinessMonitor(), [(6, 0.05), (0.5, 0.95), (4, None)])
    assert any(r.alarm for _, r in rs)
    assert rs[-1][1].alarm and rs[-1][1].state is State.SLEEPING


def test_looking_away_with_open_eyes_never_alarms():
    rs = run(DrowsinessMonitor(), [(6, 0.05), (5, None), (2, 0.05)])
    assert not any(r.alarm for _, r in rs)
    assert State.NO_FACE in states(rs)


def test_alarm_stops_promptly_after_waking():
    # Reported: alarm kept ringing ~2 s after the eyes opened, because PERCLOS
    # stayed above the sleeping band. Now it stops within open_reset_s.
    rs = run(DrowsinessMonitor(open_reset_s=0.3), [(6, 0.05), (6, 0.95), (4, 0.05)])
    woke = 12.0
    last_alarm = max(t for t, r in rs if r.alarm)
    assert last_alarm - woke <= 0.35
    assert states(rs)[-1] is State.DROWSY    # still warned (silently) while PERCLOS is high


def test_glitch_tolerance_does_not_merge_real_blinks():
    # Blinks separated by >= 0.3 s of open eyes stay separate episodes.
    rs = run(DrowsinessMonitor(), [(5, 0.05)] + [(0.3, 0.95), (0.5, 0.05)] * 10)
    assert max(r.closed_for for _, r in rs) < 0.5
    assert not any(r.alarm for _, r in rs)


def test_short_closure_then_opening_does_not_alarm():
    # 1.3 s closure: below 1.5 s. The 0.3 s open-confirmation must not tip it over.
    rs = run(DrowsinessMonitor(), [(6, 0.05), (1.3, 0.95), (3, 0.05)])
    assert not any(r.alarm for _, r in rs)


def test_head_drop_right_after_a_misread_frame_still_counts():
    rs = run(DrowsinessMonitor(), [(6, 0.05), (0.6, 0.95), (1 / 30, 0.05), (3, None)])
    assert rs[-1][1].alarm


def test_alarm_does_not_flicker_on_single_glitch_frames():
    rs = run(DrowsinessMonitor(), [(6, 0.05)] + noisy(6, 0.95, error_rate=0.15, seed=3))
    flags = [r.alarm for _, r in rs]
    start = flags.index(True)
    assert all(flags[start:])             # once ringing, it stays on while eyes stay shut
