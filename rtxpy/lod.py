"""Level-of-detail utilities for terrain and instanced geometry.

Provides LOD level computation, mesh simplification via quadric
decimation, and LOD chain generation for multi-resolution rendering.
"""

import numpy as np


def compute_lod_level(distance, lod_distances):
    """Return the LOD level for a given distance.

    Parameters
    ----------
    distance : float
        Distance from camera to object or tile center.
    lod_distances : list of float
        Ascending distance thresholds defining LOD transitions.
        For *N* thresholds, LOD levels range from 0 to *N*.
        Level 0 is the highest detail (closest to camera).

    Returns
    -------
    int
        LOD level (0 = highest detail).

    Examples
    --------
    >>> compute_lod_level(100, [500, 1000, 2000])
    0
    >>> compute_lod_level(750, [500, 1000, 2000])
    1
    >>> compute_lod_level(3000, [500, 1000, 2000])
    3
    """
    for i, threshold in enumerate(lod_distances):
        if distance < threshold:
            return i
    return len(lod_distances)


def compute_lod_level_with_hysteresis(distance, lod_distances, prev_lod,
                                      hysteresis=0.2):
    """Return the LOD level with hysteresis to prevent popping.

    Uses wider thresholds for downgrading (increasing LOD level) than
    upgrading (decreasing LOD level), creating a dead zone around each
    transition boundary.

    Parameters
    ----------
    distance : float
        Distance from camera to object or tile center.
    lod_distances : list of float
        Ascending distance thresholds defining LOD transitions.
    prev_lod : int
        Previous LOD level for this tile (-1 if never assigned).
    hysteresis : float
        Fractional band width.  A tile must move ``hysteresis`` past the
        threshold before switching.  E.g. 0.2 means 20% beyond.

    Returns
    -------
    int
        LOD level (0 = highest detail).
    """
    if prev_lod < 0:
        return compute_lod_level(distance, lod_distances)

    # Upgrade (reduce LOD number = more detail): require distance to be
    # clearly inside the better band (threshold * (1 - hysteresis)).
    # Downgrade (increase LOD number = less detail): require distance to
    # exceed threshold * (1 + hysteresis).
    new_lod = compute_lod_level(distance, lod_distances)
    if new_lod < prev_lod:
        # Upgrading — use tighter threshold
        lod_tight = compute_lod_level(
            distance / (1.0 - hysteresis), lod_distances)
        if lod_tight < prev_lod:
            return new_lod
        return prev_lod
    elif new_lod > prev_lod:
        # Downgrading — use looser threshold
        lod_loose = compute_lod_level(
            distance / (1.0 + hysteresis), lod_distances)
        if lod_loose > prev_lod:
            return new_lod
        return prev_lod
    return prev_lod


def compute_lod_distances(tile_diagonal, factor=3.0, max_lod=3):
    """Compute LOD distance thresholds from tile geometry.

    Each LOD transition occurs at ``tile_diagonal * factor * 2^level``.

    Parameters
    ----------
    tile_diagonal : float
        Diagonal size of a terrain tile in world units.
    factor : float
        Base multiplier for the first threshold.
    max_lod : int
        Number of LOD transitions (max LOD level = max_lod).

    Returns
    -------
    list of float
        Distance thresholds for LOD 0 → 1, 1 → 2, etc.
    """
    return [tile_diagonal * factor * (2 ** i) for i in range(max_lod)]


def compute_tile_roughness(tile_2d):
    """Compute terrain roughness as std deviation from bilinear fit.

    Fits a bilinear surface through the tile's four corners and
    measures how much the actual terrain deviates.  Flat or planar
    tiles score near zero; jagged ridgelines score high.

    Parameters
    ----------
    tile_2d : np.ndarray
        2D elevation array, shape ``(H, W)``.  May contain NaN.

    Returns
    -------
    float
        Standard deviation of elevation residuals (world-space units).
        Returns 0.0 for degenerate tiles (all NaN or < 2×2).
    """
    h, w = tile_2d.shape
    if h < 2 or w < 2:
        return 0.0

    # Corner elevations — fall back to tile nanmean if a corner is NaN
    corners = np.array([tile_2d[0, 0], tile_2d[0, -1],
                        tile_2d[-1, 0], tile_2d[-1, -1]])
    valid = ~np.isnan(corners)
    if not np.any(valid):
        return 0.0
    fill = float(np.mean(corners[valid]))
    c00 = corners[0] if valid[0] else fill
    c01 = corners[1] if valid[1] else fill
    c10 = corners[2] if valid[2] else fill
    c11 = corners[3] if valid[3] else fill

    # Bilinear interpolation between corners
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32).reshape(h, 1)
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32).reshape(1, w)
    bilinear = (c00 * (1 - xs) * (1 - ys) + c01 * xs * (1 - ys)
                + c10 * (1 - xs) * ys + c11 * xs * ys)

    residuals = tile_2d - bilinear
    return float(np.nanstd(residuals))


class LODBudgetController:
    """Adjust ``lod_distance_factor`` to hold a target frame time.

    Closes the loop between measured render cost and LOD thresholds.
    Each frame the measured frame time is folded into an exponential
    moving average (EMA).  When the EMA is slower than the target by
    more than ``dead_band`` the factor shrinks, pulling LOD transitions
    closer to the camera (fewer triangles); when it is faster by more
    than ``dead_band`` the factor grows (more detail).  Inside the dead
    band the factor is left alone so it does not oscillate.

    The step is proportional to the relative error, clamped to
    ``max_step`` of the current factor per frame, and the factor is
    kept within ``[min_factor, max_factor]``.

    Parameters
    ----------
    target_fps : float
        Frame rate to aim for.  The target frame time is
        ``1000 / target_fps`` milliseconds.
    min_factor, max_factor : float
        Bounds on the returned ``lod_distance_factor``.
    alpha : float
        EMA smoothing weight for the newest sample, in ``(0, 1]``.
    dead_band : float
        Fractional tolerance around the target, in ``[0, 1)``.  E.g.
        0.1 leaves the factor unchanged while the EMA is within 10%.
    step_scale : float
        Fractional factor change per unit of relative error.
    max_step : float
        Largest fractional change applied in a single frame.
    initial_factor : float
        Starting factor, clamped into ``[min_factor, max_factor]``.
        Defaults to 3.0, the ``TerrainLODManager`` default.

    Examples
    --------
    >>> ctrl = LODBudgetController(target_fps=30, initial_factor=3.0)
    >>> ctrl.update(66.0) < 3.0      # twice the 33 ms budget: less detail
    True
    """

    def __init__(self, target_fps=30, min_factor=1.0, max_factor=10.0,
                 alpha=0.1, dead_band=0.1, step_scale=0.02, max_step=0.05,
                 initial_factor=3.0):
        if not target_fps > 0:
            raise ValueError(f"target_fps must be positive, got {target_fps!r}")
        if not 0 < min_factor <= max_factor:
            raise ValueError(
                "require 0 < min_factor <= max_factor, got "
                f"min_factor={min_factor!r}, max_factor={max_factor!r}")
        if not 0 < alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
        if not 0 <= dead_band < 1:
            raise ValueError(f"dead_band must be in [0, 1), got {dead_band!r}")
        if not step_scale >= 0:
            raise ValueError(f"step_scale must be >= 0, got {step_scale!r}")
        if not 0 <= max_step < 1:
            raise ValueError(f"max_step must be in [0, 1), got {max_step!r}")

        self._target_ms = 1000.0 / float(target_fps)
        self._min_factor = float(min_factor)
        self._max_factor = float(max_factor)
        self._alpha = float(alpha)
        self._dead_band = float(dead_band)
        self._step_scale = float(step_scale)
        self._max_step = float(max_step)
        self._factor = min(max(float(initial_factor), self._min_factor),
                           self._max_factor)
        self._ema = None
        self._direction = 0
        self.enabled = True

    @property
    def current_factor(self):
        """The ``lod_distance_factor`` to apply to LOD managers."""
        return self._factor

    @property
    def ema_frame_time(self):
        """Smoothed frame time in milliseconds (None before any sample)."""
        return self._ema

    @property
    def target_frame_time(self):
        """Target frame time in milliseconds."""
        return self._target_ms

    @property
    def direction(self):
        """Last adjustment: +1 more detail, -1 less detail, 0 stable."""
        return self._direction

    def update(self, frame_time_ms):
        """Record one frame's render time and return the adjusted factor.

        Call once per frame.  Non-finite or non-positive samples are
        ignored.  While :attr:`enabled` is False the EMA keeps tracking
        frame time but the factor stays at its last value.

        Parameters
        ----------
        frame_time_ms : float
            Measured render time of the last frame, in milliseconds.

        Returns
        -------
        float
            The (possibly unchanged) ``lod_distance_factor``.
        """
        ft = float(frame_time_ms)
        if not np.isfinite(ft) or ft <= 0.0:
            self._direction = 0
            return self._factor

        if self._ema is None:
            self._ema = ft
        else:
            self._ema = self._alpha * ft + (1.0 - self._alpha) * self._ema

        if not self.enabled:
            self._direction = 0
            return self._factor

        rel_err = (self._ema - self._target_ms) / self._target_ms
        if abs(rel_err) <= self._dead_band:
            self._direction = 0
            return self._factor

        step = min(self._step_scale * abs(rel_err), self._max_step)
        if rel_err > 0:
            new_factor = self._factor * (1.0 - step)
        else:
            new_factor = self._factor * (1.0 + step)
        new_factor = min(max(new_factor, self._min_factor), self._max_factor)

        if new_factor > self._factor:
            self._direction = 1
        elif new_factor < self._factor:
            self._direction = -1
        else:
            self._direction = 0
        self._factor = new_factor
        return self._factor


def simplify_mesh(vertices, indices, ratio):
    """Simplify a triangle mesh using quadric decimation.

    Requires ``trimesh`` with ``simplify_quadric_decimation`` support.
    Falls back to returning the original mesh if trimesh is unavailable
    or simplification fails.

    Parameters
    ----------
    vertices : np.ndarray
        Flat float32 vertex buffer, shape ``(N*3,)``.
    indices : np.ndarray
        Flat int32 index buffer, shape ``(M*3,)``.
    ratio : float
        Fraction of triangles to keep (0.0 to 1.0).

    Returns
    -------
    simplified_vertices : np.ndarray
        Flat float32 vertex buffer.
    simplified_indices : np.ndarray
        Flat int32 index buffer.
    """
    if ratio >= 1.0:
        return vertices, indices

    try:
        import trimesh
    except ImportError:
        return vertices, indices

    verts_2d = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    faces_2d = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
    num_target = max(4, int(len(faces_2d) * ratio))

    try:
        mesh = trimesh.Trimesh(vertices=verts_2d, faces=faces_2d,
                               process=False)
        simplified = mesh.simplify_quadric_decimation(num_target)
        return (simplified.vertices.astype(np.float32).flatten(),
                simplified.faces.astype(np.int32).flatten())
    except Exception:
        return vertices, indices


def build_lod_chain(vertices, indices, ratios=(1.0, 0.5, 0.25, 0.1)):
    """Build a chain of progressively simplified meshes.

    Parameters
    ----------
    vertices : np.ndarray
        Full-detail flat float32 vertex buffer.
    indices : np.ndarray
        Full-detail flat int32 index buffer.
    ratios : tuple of float
        Triangle retention ratios per LOD level.  The first entry
        should be 1.0 (original mesh).

    Returns
    -------
    list of (np.ndarray, np.ndarray)
        ``(vertices, indices)`` tuples, one per LOD level.
    """
    chain = [(vertices.copy(), indices.copy())]
    for ratio in ratios[1:]:
        v, i = simplify_mesh(vertices, indices, ratio)
        chain.append((v, i))
    return chain
