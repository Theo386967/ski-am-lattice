import numpy as np
from models.stl_export import rounded_half_width, tip_kick, build_mesh, mesh_volume


def test_rounded_ends_are_narrow():
    x = np.array([0.0, 850.0, 1700.0])
    h = rounded_half_width(x, 1700, double=True)
    assert h[0] < 5 and h[2] < 5 and h[1] > 30


def test_single_vs_double_tail():
    x = np.array([1650.0])
    assert rounded_half_width(x, 1700, double=False)[0] > rounded_half_width(x, 1700, double=True)[0]


def test_tail_kick_only_for_double():
    x = np.array([1700.0])
    assert tip_kick(x, 1700, double=False)[0] == 0 and tip_kick(x, 1700, double=True)[0] > 0


def test_mesh_closed_both_modes():
    for d in (False, True):
        assert mesh_volume(build_mesh(1000, 10, 100, 70, 90, nx=40, ny=6, double=d)) > 0
