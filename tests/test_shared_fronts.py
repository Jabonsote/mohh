"""Contrato de los frentes compartidos por GE y LLaMEA."""
import numpy as np
import pytest

from mohh.core.utilities.algorithm.MO import sign
from mohh.core.utilities.algorithm.MO import (
    compute_hypervolume,
    non_dominated_sorting_vectorized,
)
from mohh.shared.fronts import (
    NADIR_FACTOR,
    _nondominated,
    build_hv_frame,
    clip_to_reference_box,
    comprobate_frame,
    hv_frame_bounds,
    normalize_front,
    normalize_hv_front,
    normalized_hypervolume,
    normalized_front_and_hypervolume,
)


def _nondominated_referencia(points):
    """Filtro O(n^2) de referencia (matriz de dominancia)."""
    array = np.asarray(points, dtype=float)
    if len(array) <= 1:
        return array
    adjusted = array * sign
    dominates = (
        np.all(adjusted[:, None, :] >= adjusted[None, :, :], axis=2)
        & np.any(adjusted[:, None, :] > adjusted[None, :, :], axis=2)
    )
    np.fill_diagonal(dominates, False)
    return array[~dominates.any(axis=0)]


def test_normalize_formula():
    front = np.array([[1.0, 4.0], [3.0, 0.0]])
    bounds = (np.array([1.0, 0.0]), np.array([5.0, 8.0]))
    expected = np.array([[0.0, 0.5], [0.5, 0.0]])
    np.testing.assert_allclose(normalize_front(front, bounds), expected)
    assert NADIR_FACTOR == pytest.approx(1.1)


def test_normalized_hv_keeps_negative_values_without_clipping():
    front = np.array([[-0.1, 0.5]])
    bounds = (np.array([0.0, 0.0]), np.array([1.0, 1.0]))

    hv = normalized_hypervolume(front, bounds, np.array([1.1, 1.1]))

    assert hv == pytest.approx(0.72)


def test_normalized_hv_rejects_reference_that_does_not_dominate():
    front = np.array([[1.2, 0.5]])
    bounds = (np.array([0.0, 0.0]), np.array([1.0, 1.0]))

    normalized = (front - bounds[0]) / (bounds[1] - bounds[0])
    expected = compute_hypervolume(np.array([1.1, 1.1]), normalized)
    assert normalized_hypervolume(
        front, bounds, np.array([1.1, 1.1])) == expected


def _original_comprobate(front, consolidated):
    while len(front) <= 2 and len(consolidated) > len(front):
        for point in front:
            consolidated.remove(point)
        front = non_dominated_sorting_vectorized(consolidated)[0]
    return front


def test_build_hv_frame_matches_original_comprobate_and_mutates_set():
    points = {(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (2.0, 2.0)}
    original_consolidated = set(points)
    original_front = non_dominated_sorting_vectorized(original_consolidated)[0]
    expected = _original_comprobate(original_front, original_consolidated)

    actual_consolidated = set(points)
    actual = build_hv_frame(actual_consolidated)

    np.testing.assert_array_equal(actual, np.asarray(expected))
    assert actual_consolidated == original_consolidated


@pytest.mark.parametrize(
    "points",
    [
        [[0.0, 1.0], [1.0, 0.0]],
        [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
        [
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
        ],
    ],
)
def test_normalized_hv_matches_original_for_k_objectives(points):
    consolidated = {tuple(point) for point in points}
    front = build_hv_frame(consolidated)
    bounds = hv_frame_bounds(front)
    source_front = np.asarray(points, dtype=float)
    expected_normalized = (source_front - bounds[0]) / (bounds[1] - bounds[0])
    expected_reference = np.full(len(bounds[0]), 1.1)
    expected_hv = compute_hypervolume(expected_reference, expected_normalized)

    normalized, hv = normalized_front_and_hypervolume(source_front, bounds)

    np.testing.assert_array_equal(normalized, expected_normalized)
    assert hv == expected_hv


def test_normalized_hv_keeps_negative_and_out_of_reference_behavior():
    bounds = (np.array([0.0, 0.0]), np.array([1.0, 1.0]))
    negative = np.array([[-0.25, 0.667]])
    out_of_reference = np.array([[1.2, 0.5]])
    reference = np.array([1.1, 1.1])

    assert normalized_hypervolume(
        negative, bounds, reference) == pytest.approx((1.1 + 0.25) * (1.1 - 0.667))
    expected = compute_hypervolume(
        reference, normalize_hv_front(out_of_reference, bounds))
    assert normalized_hypervolume(out_of_reference, bounds, reference) == expected


@pytest.mark.parametrize(
    ("front", "bounds"),
    [
        (
            np.array([[0.0, 1.0], [1.0, 0.0]]),
            (np.array([1.0, 1.0]), np.array([1.0, 1.0])),
        ),
        (
            np.array([[np.nan, 1.0], [1.0, 0.0]]),
            (np.array([0.0, 0.0]), np.array([1.0, 1.0])),
        ),
    ],
)
def test_special_numeric_cases_follow_original_numpy_and_pymoo(front, bounds):
    with np.errstate(divide="ignore", invalid="ignore"):
        expected_normalized = (front - bounds[0]) / (bounds[1] - bounds[0])
    expected_hv = compute_hypervolume(
        np.full(len(bounds[0]), 1.1), expected_normalized)

    with np.errstate(divide="ignore", invalid="ignore"):
        normalized, hv = normalized_front_and_hypervolume(front, bounds)

    np.testing.assert_equal(normalized, expected_normalized)
    assert hv == expected_hv


def test_clip_bounds():
    front = np.array([[-2.0, 0.5], [0.4, 3.0]])
    expected = np.array([[0.0, 0.5], [0.4, 1.1]])
    np.testing.assert_allclose(clip_to_reference_box(front), expected)


def test_comprobate_peels_small_fronts():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    np.testing.assert_allclose(comprobate_frame(points), [[2.0, 2.0]])
    assert comprobate_frame(None) is None


@pytest.mark.parametrize("seed,n,k", [(0, 40, 2), (1, 80, 3), (2, 120, 4)])
def test_nondominated_contra_referencia_aleatoria(seed, n, k):
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(n, k))
    np.testing.assert_array_equal(
        _nondominated(points), _nondominated_referencia(points)
    )


def test_llamea_fitness_reexporta_fronts():
    from mohh.llamea import fitness
    from mohh.shared import fronts

    names = ("normalize_front", "clip_to_reference_box", "_consolidated_frame",
             "_nondominated", "comprobate_frame", "NADIR_FACTOR")
    for name in names:
        assert getattr(fitness, name) is getattr(fronts, name)
