import pytest

from drowsiness.cameras import choose_camera

# The real ordering seen on a MacBook with an iPhone nearby: OpenCV sorts by
# unique ID, so the Continuity Camera comes first.
MAC_WITH_IPHONE = [(0, "iPhone Camera"), (1, "FaceTime HD Camera")]


def test_default_prefers_builtin_over_iphone():
    assert choose_camera(MAC_WITH_IPHONE) == (1, "FaceTime HD Camera")


def test_default_skips_phone_cameras_when_no_builtin_name():
    cams = [(0, "iPhone Desk View Camera"), (1, "iPad Camera"), (2, "Logitech C920")]
    assert choose_camera(cams) == (2, "Logitech C920")


def test_falls_back_to_phone_if_it_is_the_only_camera():
    assert choose_camera([(0, "iPhone Camera")]) == (0, "iPhone Camera")


def test_no_cameras_listed_uses_index_0():
    assert choose_camera([]) == (0, "default camera")


def test_select_by_name_case_insensitive():
    assert choose_camera(MAC_WITH_IPHONE, "IPHONE") == (0, "iPhone Camera")
    assert choose_camera(MAC_WITH_IPHONE, "facetime") == (1, "FaceTime HD Camera")


def test_unknown_name_lists_available_cameras():
    with pytest.raises(SystemExit, match="FaceTime HD Camera"):
        choose_camera(MAC_WITH_IPHONE, "logitech")
