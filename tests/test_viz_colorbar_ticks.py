"""Colorbar tick and layout helpers must not auto-thin official steps."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from auto_qmri.viz import _grid_figure_height, _sequential_ticks


def test_t1_ticks_use_half_second_steps_through_four() -> None:
    ticks = _sequential_ticks("T1 [s]", 0.0, 3.6)
    assert 0.5 in ticks
    assert 4.0 in ticks
    assert len(ticks) == 9


def test_mtr_ticks_include_thirty_five() -> None:
    ticks = _sequential_ticks("MTR [%]", 1.0, 34.2)
    assert ticks[-1] == 35.0
    assert ticks[1] == 5.0


def test_mtsat_ticks_include_top_window() -> None:
    ticks = _sequential_ticks("MTsat [%]", 0.2, 1.75)
    assert ticks[-1] == 1.75
    assert 0.25 in ticks


def test_figure_height_grows_with_legend_and_caption() -> None:
    base = _grid_figure_height(6, legend=False, caption=False)
    with_both = _grid_figure_height(6, legend=True, caption=True)
    assert with_both > base
    assert with_both == base + 0.48 + 0.52