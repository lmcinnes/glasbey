import pytest
import numpy as np

from colorspacious import cspace_convert
from matplotlib.colors import to_rgb
try:
    from matplotlib.cm import get_cmap
except ImportError:
    from matplotlib.pyplot import get_cmap
from glasbey._glasbey import (
    create_palette,
    create_theme_palette,
    create_block_palette,
    extend_palette,
)
from glasbey._converters import palette_to_sRGB1

from typing import *


@pytest.mark.parametrize("grid_size", [32, 64, (32, 32, 128)])
@pytest.mark.parametrize("grid_space", ["RGB", "JCh"])
def test_create_palette_distances(grid_size, grid_space: Literal["RGB", "JCh"]):
    palette = create_palette(10, grid_size=grid_size, grid_space=grid_space, optimize_palette=False)

    rgb_palette = np.asarray(
        [(1.0, 1.0, 1.0), (0.0, 0.0, 0.0)] + [to_rgb(color) for color in palette]
    )
    cam_palette = cspace_convert(rgb_palette, "sRGB1", "CAM02-UCS")

    for i in range(2, 10):
        prev_min_dist = np.min(np.linalg.norm(cam_palette[:i] - cam_palette[i], axis=1))
        current_min_dist = np.min(
            np.linalg.norm(cam_palette[: i + 1] - cam_palette[i + 1], axis=1)
        )

        assert prev_min_dist >= current_min_dist


@pytest.mark.parametrize("grid_size", [32, 64, (32, 32, 128)])
@pytest.mark.parametrize("grid_space", ["RGB", "JCh"])
@pytest.mark.parametrize("palette_to_extend", ["tab10", "Accent", "Set1", "#3264c8"])
def test_extend_palette_distances(
    grid_size, grid_space: Literal["RGB", "JCh"], palette_to_extend: str
):
    initial_palette = palette_to_sRGB1(palette_to_extend)
    palette = extend_palette(
        initial_palette, 12, grid_size=grid_size, grid_space=grid_space, optimize_palette=False
    )

    rgb_palette = np.asarray([to_rgb(color) for color in palette])
    cam_palette = cspace_convert(rgb_palette, "sRGB1", "CAM02-UCS")

    for i in range(len(initial_palette) + 1, 11):
        prev_min_dist = np.min(np.linalg.norm(cam_palette[:i] - cam_palette[i], axis=1))
        current_min_dist = np.min(
            np.linalg.norm(cam_palette[: i + 1] - cam_palette[i + 1], axis=1)
        )

        assert prev_min_dist >= current_min_dist


@pytest.mark.parametrize("grid_size", [32, 64, (32, 32, 128)])
@pytest.mark.parametrize("grid_space", ["RGB"])
@pytest.mark.parametrize("palette_to_extend", ["tab10", "Accent", "Set1"])
def test_extend_palette_inferred_bounds(
    grid_size, grid_space: Literal["RGB", "JCh"], palette_to_extend: str
):
    palette = get_cmap(palette_to_extend, 8).colors
    palette = extend_palette(
        palette, 12, grid_size=grid_size, grid_space=grid_space, as_hex=False
    )
    jch_palette = cspace_convert(palette, "sRGB1", "JCh")

    assert np.all(jch_palette[8:, 0] >= np.min(jch_palette[:8, 0]))
    assert np.all(jch_palette[8:, 0] <= np.max(jch_palette[:8, 0]))
    assert np.all(jch_palette[8:, 1] >= np.min(jch_palette[:8, 1]))
    assert np.all(jch_palette[8:, 1] <= np.max(jch_palette[:8, 1]))
    assert np.all(jch_palette[8:, 2] >= np.min(jch_palette[:8, 2]))
    assert np.all(jch_palette[8:, 2] <= np.max(jch_palette[:8, 2]))


@pytest.mark.parametrize("palette_size", [1, 5, 10])
@pytest.mark.parametrize("colorblind_safe", [False, True])
@pytest.mark.parametrize("optimize_palette", [False, True])
def test_extend_palette_not_larger_than_input(
    palette_size, colorblind_safe, optimize_palette
):
    initial_palette = palette_to_sRGB1("tab10")
    palette = extend_palette(
        "tab10",
        palette_size,
        colorblind_safe=colorblind_safe,
        optimize_palette=optimize_palette,
        as_hex=False,
    )

    assert len(palette) == palette_size
    np.testing.assert_allclose(
        palette, np.asarray(initial_palette)[:palette_size], atol=1e-3
    )


def test_theme_palette_distances_small():
    base_color = np.clip(np.random.random(3), 0.4, 0.6)
    palette = create_theme_palette(base_color)

    rgb_palette = np.asarray([to_rgb(color) for color in palette])
    cam_palette = cspace_convert(rgb_palette, "sRGB1", "CAM02-UCS")

    for i in range(4):
        assert 0.0 < np.linalg.norm(cam_palette[i] - cam_palette[i + 1]) <= 45.0


def test_theme_palette_bounds():
    base_color = np.clip(np.random.random(3), 0.2, 0.8)
    palette = create_theme_palette(base_color)

    rgb_palette = np.asarray([to_rgb(color) for color in palette])
    jch_palette = cspace_convert(rgb_palette, "sRGB1", "JCh")

    # The arc method spaces colours 10 apart (CAM02-UCS) by default, so a
    # 5-colour theme spans at least 60% of (n - 1) * step in lightness.
    step, n = 10.0, len(palette)
    assert np.abs(jch_palette[0, 0] - jch_palette[-1, 0]) >= 0.6 * (n - 1) * step
    assert np.all((jch_palette[:, 0] >= 10 - 0.5) & (jch_palette[:, 0] <= 90 + 0.5))
    assert np.all((jch_palette[:, 1] >= 10 - 0.5) & (jch_palette[:, 1] <= 90 + 0.5))


@pytest.mark.parametrize(
    "block_sizes", [[5, 5, 3, 2, 2, 1], [1, 5, 3, 4, 2], [9, 9, 12, 16]]
)
@pytest.mark.parametrize("grid_space", ["RGB", "JCh"])
def test_block_palette_sizing(block_sizes, grid_space):
    pal = create_block_palette(
        block_sizes, grid_space=grid_space
    )
    assert len(pal) == sum(block_sizes)

    for start, end in zip(
        np.hstack([[0], np.cumsum(block_sizes)]), np.cumsum(block_sizes)
    ):
        rgb_palette = np.asarray([to_rgb(color) for color in pal[start:end]])
        cam_palette = cspace_convert(rgb_palette, "sRGB1", "CAM02-UCS")

        for i in range(end - start - 1):
            assert 2.0 < np.linalg.norm(cam_palette[i] - cam_palette[i + 1]) <= 42.0


def test_bad_params():
    with pytest.raises(ValueError):
        create_palette(8, grid_space="fish")

    with pytest.raises(ValueError):
        extend_palette("tab10", 8, grid_space="fish")

    with pytest.raises(ValueError):
        extend_palette("fish", 8)

    with pytest.raises(ValueError):
        create_block_palette([3, 3, 3], grid_space="fish")


def test_create_palette_colorblind_safe():
    pal = create_palette(6, colorblind_safe=True, cvd_severity=100.0, as_hex=False)
    jch_pal = cspace_convert(pal, "sRGB1", "JCh")

    # Assert we haven't created any troublesome colors
    assert np.all((jch_pal[:, 2] < 90) | (jch_pal[:, 2] > 240))


@pytest.mark.parametrize("palette_to_extend", ["tab10", "Set1", "Pastel1"])
def test_extend_palette_colorblind_safe(palette_to_extend):
    orig_palette = palette_to_sRGB1(palette_to_extend)
    pal = extend_palette(
        palette_to_extend,
        len(orig_palette) + 4,
        colorblind_safe=True,
        cvd_severity=100.0,
        as_hex=False,
    )
    jch_pal = cspace_convert(pal, "sRGB1", "JCh")

    # Assert we haven't created any troublesome colors (tighter since we've already got a palette)
    assert np.all(
        (jch_pal[len(orig_palette) :, 2] < 140)
        | (jch_pal[len(orig_palette) :, 2] > 180)
    )


def test_find_best_replacement_empty_neighbors():
    from sklearn.neighbors import NearestNeighbors
    from glasbey._optimizers import find_best_replacement

    cam_grid = np.array([[50.0, 0.0, 0.0], [60.0, 10.0, 10.0]])
    index = NearestNeighbors().fit(cam_grid)
    palette = np.array([[0.0, 0.0, 0.0], [60.0, 10.0, 10.0]])
    best_dist, true_col, perc_col, idx = find_best_replacement(
        0, palette, palette, cam_grid, cam_grid, index, search_radius=5.0
    )
    assert best_dist == -np.inf
    assert np.array_equal(true_col, palette[0])
    assert np.array_equal(perc_col, palette[0])
    assert idx == 0


@pytest.mark.parametrize("cvd_severity", [50.0, 100.0])
def test_block_palette_colorblind(cvd_severity):
    # Under simulated colour vision deficiency, blocks must stay at least as far
    # apart as the 0.4.0 algorithm managed (lightness-discounted CAM02-UCS distance).
    import warnings

    from glasbey._theme import discounted_distance

    sizes = [4, 4, 4, 4]
    cvd_space = {"name": "sRGB1+CVD", "cvd_type": "deuteranomaly", "severity": cvd_severity}

    def separation(palette):
        simulated = cspace_convert(np.clip(cspace_convert(palette, cvd_space, "sRGB1"), 0, 1),
                                   "sRGB1", "CAM02-UCS")
        blocks = np.split(simulated, np.cumsum(sizes)[:-1])
        return min(discounted_distance(blocks[i], blocks[j]).min()
                   for i in range(len(blocks)) for j in range(i + 1, len(blocks)))

    pal = create_block_palette(sizes, colorblind_safe=True, cvd_severity=cvd_severity, as_hex=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        legacy = create_block_palette(sizes, colorblind_safe=True, cvd_severity=cvd_severity,
                                      as_hex=False, theme_method="legacy")
    assert separation(np.asarray(pal)) >= separation(np.asarray(legacy))


def test_palette_to_sRGB1_mixed_int_float_channels():
    # A float triple that happens to contain integer channels is still 0-1 scaled
    result = palette_to_sRGB1([(1.0, 0.5, 0), (0, 0.4, 0.8)])
    np.testing.assert_allclose(result, [(1.0, 0.5, 0.0), (0.0, 0.4, 0.8)], atol=1e-6)

    # All-integer triples and values above 1 are still read as 0-255
    result = palette_to_sRGB1([(255, 128, 0), (0.0, 102.0, 204.0)])
    np.testing.assert_allclose(
        result, [(1.0, 128 / 255, 0.0), (0.0, 0.4, 0.8)], atol=1e-6
    )
    
    
def test_public_names_in_all():
    import glasbey

    assert sorted(glasbey.__all__) == sorted(set(glasbey.__all__))
    for name in glasbey.__all__:
        assert callable(getattr(glasbey, name))
    assert "extend_block_palette" in glasbey.__all__
