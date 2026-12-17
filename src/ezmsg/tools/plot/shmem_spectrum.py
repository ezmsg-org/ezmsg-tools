"""A live spectrum / spectrogram plot fed from a shared-memory ring.

Counterpart to :mod:`.shmem_sweep` for ``(time, freq, ch)`` streams produced by
``ezmsg.sigproc.Spectrogram``. Supports switching live between multichannel
spectrum (:class:`phosphor.SpectrumWidget`) and single-channel sweeping
spectrogram (:class:`phosphor.SpectrogramWidget`) without reconnecting shmem.
"""

from __future__ import annotations

import logging
import typing

from phosphor import (
    ChannelPlotControlsWidget,
    SpectrogramConfig,
    SpectrogramWidget,
    SpectrumConfig,
    SpectrumWidget,
)
from PySide6 import QtCore, QtWidgets

from ..shmem.shmem_mirror import EZShmMirror
from .describe import SpectralShape, describe_spectral_mirror, reshape_spectral_frames

logger = logging.getLogger(__name__)

__all__ = ["ShmemSpectralWidget"]

SpectralMode = typing.Literal["spectrum", "spectrogram"]
DEFAULT_SPECTRAL_POLL_HZ: float = 30.0


class ShmemSpectralWidget(QtWidgets.QWidget):
    """Mirrors a spectral shmem ring and renders either a multichannel spectrum or a single-channel spectrogram."""

    def __init__(
        self,
        shmem_name: str,
        *,
        mode: SpectralMode = "spectrum",
        n_visible: int | None = None,
        poll_hz: float | None = None,
        max_fps: float | None = None,
        n_columns: int | None = None,
        label_fields: typing.Sequence[str] = ("label",),
        show_controls: bool = True,
        placeholder_text: str = "Waiting for spectral data…",
        # Shared frequency view state
        display_freq_max: float | None = None,
        log_freq: bool = False,
        channel_offset: int = 0,
        # Spectrum-specific scale
        amplitude_scale: float = 1.0,
        autoscale: bool = True,
        y_range: float | None = None,
        center_rows: bool = True,
        # Spectrogram-specific scale
        spectrogram_dur: float = 10.0,
        spectrogram_autoscale: bool = True,
        spectrogram_vmin: float | None = None,
        spectrogram_vmax: float | None = None,
        cmap: str = "viridis",
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if mode not in ("spectrum", "spectrogram"):
            raise ValueError(f"mode must be 'spectrum' or 'spectrogram', got {mode!r}")
        self._mode: SpectralMode = mode
        self._n_visible = n_visible
        self._max_fps = max_fps
        self._n_columns = n_columns
        self._label_fields = tuple(label_fields)
        self._show_controls = show_controls
        self._cmap = cmap

        self._freq_state: dict[str, typing.Any] = dict(
            display_freq_max=display_freq_max,
            log_freq=bool(log_freq),
            channel_offset=max(0, int(channel_offset)),
        )
        self._spectrum_scale: dict[str, typing.Any] = dict(
            amplitude_scale=amplitude_scale,
            autoscale=autoscale,
            y_range=y_range,
            center_rows=center_rows,
        )
        self._spectrogram_scale: dict[str, typing.Any] = dict(
            display_dur=spectrogram_dur,
            autoscale=spectrogram_autoscale,
            vmin=spectrogram_vmin,
            vmax=spectrogram_vmax,
        )

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._layout = layout

        self._placeholder: QtWidgets.QLabel | None = QtWidgets.QLabel(placeholder_text)
        self._placeholder.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._placeholder)

        self._plot: SpectrumWidget | SpectrogramWidget | None = None
        self._controls: ChannelPlotControlsWidget | None = None
        self._shape: SpectralShape | None = None

        self._shmem_name = shmem_name
        self._mirror = EZShmMirror(shmem_name)

        eff_poll = self._effective_poll_hz(poll_hz, max_fps)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(max(1, int(1000.0 / eff_poll)))
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

        self._idle_ticks = 0
        self._idle_log_every = max(1, int(3.0 * eff_poll))

    # ---- Public API ----------------------------------------------------

    @property
    def mode(self) -> SpectralMode:
        return self._mode

    @property
    def plot(self) -> SpectrumWidget | SpectrogramWidget | None:
        return self._plot

    @property
    def spectral_shape(self) -> SpectralShape | None:
        return self._shape

    @property
    def freq_state(self) -> dict[str, typing.Any]:
        """Current shared frequency & channel selection state (display_freq_max, log_freq, channel_offset)."""
        if self._plot is None:
            return dict(self._freq_state)
        buf = self._plot._buffer
        return dict(
            display_freq_max=float(self._plot.display_freq_max),
            log_freq=bool(self._plot.log_freq),
            channel_offset=int(buf.channel_offset) if buf is not None else self._freq_state["channel_offset"],
        )

    @property
    def spectrum_scale(self) -> dict[str, typing.Any]:
        if isinstance(self._plot, SpectrumWidget):
            buf = self._plot.spectrum_buffer
            autoscale = bool(buf.autoscale)
            return dict(
                amplitude_scale=float(buf.amplitude_scale),
                autoscale=autoscale,
                y_range=None if autoscale else float(buf.y_range),
                center_rows=bool(buf.center_rows),
            )
        return dict(self._spectrum_scale)

    @property
    def spectrogram_scale(self) -> dict[str, typing.Any]:
        if isinstance(self._plot, SpectrogramWidget):
            buf = self._plot.spectrogram_buffer
            autoscale = bool(buf.autoscale)
            return dict(
                display_dur=float(buf.display_dur),
                autoscale=autoscale,
                vmin=None if autoscale else float(buf.vmin),
                vmax=None if autoscale else float(buf.vmax),
            )
        return dict(self._spectrogram_scale)

    def set_mode(self, mode: SpectralMode) -> None:
        """Switch between ``'spectrum'`` and ``'spectrogram'`` in place."""
        if mode not in ("spectrum", "spectrogram"):
            raise ValueError(f"mode must be 'spectrum' or 'spectrogram', got {mode!r}")
        if mode == self._mode:
            return
        self._capture_live_state()
        self._mode = mode
        if self._shape is not None:
            self._build(self._shape)

    def shutdown(self) -> None:
        self._timer.stop()
        self._mirror.disconnect()
        self._close_plot()

    # ---- Subclass hooks -------------------------------------------------

    def on_plot_built(self) -> None:
        """Called after the inner spectrum or spectrogram widget is created/rebuilt."""

    def on_frame(self, shape: SpectralShape) -> None:
        """Called once per poll tick after any new frames are pushed."""

    # ---- Internals -----------------------------------------------------

    @staticmethod
    def _effective_poll_hz(poll_hz: float | None, max_fps: float | None) -> float:
        if poll_hz is not None and poll_hz > 0:
            return float(poll_hz)
        if max_fps is not None and max_fps > 0:
            return float(max_fps)
        return DEFAULT_SPECTRAL_POLL_HZ

    @staticmethod
    def _needs_rebuild(previous: SpectralShape | None, shape: SpectralShape) -> bool:
        if previous is None:
            return True
        return (
            previous.n_bins != shape.n_bins
            or previous.freq_step != shape.freq_step
            or previous.freq_min != shape.freq_min
            or previous.step_rate != shape.step_rate
        )

    def _capture_live_state(self) -> None:
        if self._plot is None:
            return
        self._freq_state = self.freq_state
        if isinstance(self._plot, SpectrumWidget):
            self._spectrum_scale = self.spectrum_scale
        elif isinstance(self._plot, SpectrogramWidget):
            self._spectrogram_scale = self.spectrogram_scale

    def _close_plot(self) -> None:
        if self._plot is None:
            return
        try:
            self._plot.hide()
        except Exception:
            logger.debug("hiding spectral plot before teardown raised; continuing", exc_info=True)
        figure = getattr(self._plot, "_figure", None)
        if figure is not None:
            try:
                figure.close()
            except Exception:
                logger.exception("closing spectral figure raised; continuing teardown")

    def _labels_for(self, shape: SpectralShape) -> list[str]:
        labels = shape.channel_labels
        if labels is not None and len(labels) >= shape.n_channels:
            return list(labels[: shape.n_channels])
        return [f"ch{i}" for i in range(shape.n_channels)]

    def _spectrum_config_for(self, shape: SpectralShape) -> SpectrumConfig:
        kwargs: dict[str, typing.Any] = {}
        if self._n_columns is not None:
            kwargs["n_columns"] = self._n_columns
        if self._max_fps is not None:
            kwargs["max_fps"] = self._max_fps
        freq = self.freq_state
        scale = self.spectrum_scale
        return SpectrumConfig(
            n_channels=shape.n_channels,
            srate=shape.srate,
            n_bins=shape.n_bins,
            freq_min=shape.freq_min,
            freq_step=shape.freq_step,
            display_freq_max=freq["display_freq_max"],
            log_freq=freq["log_freq"],
            n_visible=self._n_visible if self._n_visible is not None else shape.n_channels,
            channel_labels=self._labels_for(shape),
            **scale,
            **kwargs,
        )

    def _spectrogram_config_for(self, shape: SpectralShape) -> SpectrogramConfig:
        freq = self.freq_state
        scale = self.spectrogram_scale
        ch_idx = max(0, min(freq["channel_offset"], shape.n_channels - 1))
        return SpectrogramConfig(
            n_channels=shape.n_channels,
            srate=shape.srate,
            n_bins=shape.n_bins,
            step_rate=shape.step_rate if shape.step_rate > 0 else 4.0,
            freq_min=shape.freq_min,
            freq_step=shape.freq_step,
            display_freq_max=freq["display_freq_max"],
            log_freq=freq["log_freq"],
            channel_index=ch_idx,
            channel_labels=self._labels_for(shape),
            cmap=self._cmap,
            value_unit=shape.unit or "",
            **scale,
        )

    def _on_tick(self) -> None:
        raw_frames, _times, _overflow = self._mirror.timed_view()
        shape = describe_spectral_mirror(self._mirror, label_fields=self._label_fields)
        if shape is None:
            self._idle_ticks += 1
            if self._idle_ticks % self._idle_log_every == 0:
                logger.info("Waiting for spectral data on shmem %r — nothing published yet.", self._shmem_name)
            return
        if self._idle_ticks:
            logger.info("Connected to spectral shmem %r; data is flowing.", self._shmem_name)
            self._idle_ticks = 0

        self._apply_shape(shape)

        if raw_frames is not None and raw_frames.size and self._plot is not None:
            frames = reshape_spectral_frames(raw_frames, shape)
            if isinstance(self._plot, SpectrumWidget):
                self._plot.push_data(frames[-1])
            else:
                self._plot.push_data(frames)

        self.on_frame(shape)

    def _apply_shape(self, shape: SpectralShape) -> None:
        previous, self._shape = self._shape, shape
        if self._plot is None:
            self._build(shape)
            return
        if previous == shape:
            return
        if self._needs_rebuild(previous, shape):
            self._build(shape)
        else:
            if isinstance(self._plot, SpectrumWidget):
                self._plot.update_config(self._spectrum_config_for(shape))
                self._plot.set_channel_labels(self._labels_for(shape))
            else:
                self._plot.update_config(self._spectrogram_config_for(shape))
                self._plot.set_channel_labels(self._labels_for(shape))
                self._plot.set_value_unit(shape.unit)
            if self._controls is not None:
                self._controls.set_amplitude_unit(shape.unit)

    def _build(self, shape: SpectralShape) -> None:
        logger.info(
            "Building %s: %d channels, %d freq bins (df=%.3g Hz) @ %.2f Hz",
            self._mode,
            shape.n_channels,
            shape.n_bins,
            shape.freq_step,
            shape.step_rate,
        )
        self._capture_live_state()
        if self._plot is not None:
            self._close_plot()
            self._layout.removeWidget(self._plot)
            self._plot.deleteLater()
            self._plot = None
        if self._controls is not None:
            self._layout.removeWidget(self._controls)
            self._controls.deleteLater()
            self._controls = None
        if self._placeholder is not None:
            self._layout.removeWidget(self._placeholder)
            self._placeholder.deleteLater()
            self._placeholder = None

        if self._mode == "spectrum":
            self._plot = SpectrumWidget(self._spectrum_config_for(shape), parent=self)
            self._plot.set_channel_labels_visible(True)
            # Restore scrolled channel offset when switching back from spectrogram.
            self._plot.spectrum_buffer.set_channel_offset(self._freq_state["channel_offset"])
        else:
            self._plot = SpectrogramWidget(self._spectrogram_config_for(shape), parent=self)

        self._layout.addWidget(self._plot)
        if self._show_controls:
            self._controls = ChannelPlotControlsWidget(self._plot, parent=self)
            self._controls.set_amplitude_unit(shape.unit)
            self._layout.addWidget(self._controls)
        self.on_plot_built()
