"""Putting ezmsg streams onto phosphor plots.

:mod:`.describe` is the pure half -- given dims, axes and attrs, work out what
is being plotted -- and imports neither Qt nor phosphor, so it is usable from a
topic subscriber, a shared-memory mirror, or a test with neither.
:mod:`.shmem_sweep` is the Qt widget built on it, and needs the ``viewer`` or
``sigmon`` extra.

``ShmemSweepWidget`` and :mod:`.layout` are resolved lazily so that importing this package, or
anything under it, does not pull in Qt. Eagerly importing it here would make
``from ezmsg.tools.plot.describe import ...`` fail without phosphor installed,
since importing a submodule runs its parent's ``__init__`` first -- which would
put a GPU stack behind a module that deliberately has no rendering dependency
at all.
"""

import typing

from .describe import (
    METRIC_KINDS,
    SWEEP_RENDERABLE_METRICS,
    MetricSpec,
    SpectralShape,
    StreamShape,
    UnsupportedMetricError,
    describe_axisarray,
    describe_mirror,
    describe_spectral_mirror,
    flatten_for_plot,
    metric_axis,
    require_sweep_renderable,
    reshape_spectral_frames,
)

if typing.TYPE_CHECKING:  # pragma: no cover - import for type checkers only
    from .layout import ChannelLayoutCache, channel_layout
    from .shmem_spectrum import ShmemSpectralWidget
    from .shmem_sweep import ShmemSweepWidget

__all__ = [
    "METRIC_KINDS",
    "SWEEP_RENDERABLE_METRICS",
    "MetricSpec",
    "ShmemSpectralWidget",
    "ShmemSweepWidget",
    "SpectralShape",
    "StreamShape",
    "ChannelLayoutCache",
    "UnsupportedMetricError",
    "channel_layout",
    "describe_axisarray",
    "describe_mirror",
    "describe_spectral_mirror",
    "flatten_for_plot",
    "metric_axis",
    "require_sweep_renderable",
    "reshape_spectral_frames",
]


def __getattr__(name: str) -> typing.Any:
    """Resolve the phosphor-backed names on first use (PEP 562)."""
    if name == "ShmemSweepWidget":
        from .shmem_sweep import ShmemSweepWidget

        return ShmemSweepWidget
    if name == "ShmemSpectralWidget":
        from .shmem_spectrum import ShmemSpectralWidget

        return ShmemSpectralWidget
    if name in ("channel_layout", "ChannelLayoutCache"):
        from . import layout

        return getattr(layout, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
