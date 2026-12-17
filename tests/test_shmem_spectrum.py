"""Tests for spectral stream description, low-rate single-frame shmem mirror, and ShmemSpectralWidget."""

from __future__ import annotations

import asyncio
import os
import uuid

import numpy as np
import pytest
from ezmsg.util.messages.axisarray import AxisArray

from ezmsg.tools.plot.describe import SpectralShape, describe_spectral_mirror, reshape_spectral_frames
from ezmsg.tools.shmem.shmem import ShMemCircBuff, ShMemCircBuffSettings
from ezmsg.tools.shmem.shmem_mirror import EZShmMirror


def test_single_frame_low_rate_spectral_shmem_roundtrip():
    """ShMemCircBuff + EZShmMirror transport a single 3D (time, freq, ch) spectral frame immediately."""

    async def _run():
        name = f"test-spectral-{uuid.uuid4().hex[:8]}"
        unit = ShMemCircBuff(ShMemCircBuffSettings(shmem_name=name, buf_dur=1.0, axis="time"))
        unit._instantiate_state()
        await unit.initialize()
        mirror = EZShmMirror(name)
        try:
            ch_dtype = np.dtype([("label", "U8")])
            ch_data = np.array([("A-1",), ("A-2",), ("A-3",)], dtype=ch_dtype)
            frame = np.arange(1 * 17 * 3, dtype=np.float32).reshape(1, 17, 3)
            msg = AxisArray(
                data=frame,
                dims=["time", "freq", "ch"],
                axes={
                    "time": AxisArray.LinearAxis(unit="s", gain=2.0, offset=10.0),
                    "freq": AxisArray.LinearAxis(unit="Hz", gain=1.0, offset=0.0),
                    "ch": AxisArray.CoordinateAxis(data=ch_data, dims=["ch"]),
                },
                attrs={"unit": "dB (uV²/Hz)"},
                stream_dim="time",
            )
            await unit.on_message(msg)

            frames, times, overflow = mirror.timed_view()
            assert not overflow
            assert frames.shape == (1, 17, 3)
            assert times.shape == (1,)
            assert times[0] == pytest.approx(10.0)
            np.testing.assert_allclose(frames, frame)

            shape = describe_spectral_mirror(mirror)
            assert shape is not None
            assert shape.n_channels == 3
            assert shape.n_bins == 17
            assert shape.freq_min == 0.0
            assert shape.freq_step == pytest.approx(1.0)
            assert shape.step_rate == pytest.approx(0.5)
            assert shape.channel_labels == ["A-1", "A-2", "A-3"]
            assert shape.unit == "dB (uV²/Hz)"
            assert reshape_spectral_frames(frames, shape).shape == (1, 17, 3)
        finally:
            mirror.disconnect()
            await unit.shutdown()

    asyncio.run(_run())


def test_single_frame_polling_across_exact_ring_wraps_never_rereads():
    """Writing 1 frame at a time across exact ring boundaries must never re-read old frames."""

    async def _run():
        name = f"test-wrap-{uuid.uuid4().hex[:8]}"
        # buf_dur=2.0 at 2 Hz (gain=0.5s) -> exact 4-frame ring
        unit = ShMemCircBuff(ShMemCircBuffSettings(shmem_name=name, buf_dur=2.0, axis="time"))
        unit._instantiate_state()
        await unit.initialize()
        mirror = EZShmMirror(name)
        try:
            for i in range(16):  # 4 full ring wraps
                frame = np.full((1, 9, 2), float(i), dtype=np.float32)
                msg = AxisArray(
                    data=frame,
                    dims=["time", "freq", "ch"],
                    axes={
                        "time": AxisArray.LinearAxis(unit="s", gain=0.5, offset=i * 0.5),
                        "freq": AxisArray.LinearAxis(unit="Hz", gain=1.0, offset=0.0),
                    },
                    stream_dim="time",
                )
                await unit.on_message(msg)

                # First poll sees exactly the 1 new frame; no overflow.
                frames, times, overflow = mirror.timed_view()
                assert not overflow, f"Unexpected overflow on frame {i}"
                assert frames.shape == (1, 9, 2), f"Expected 1 frame on step {i}, got {frames.shape}"
                assert float(frames[0, 0, 0]) == float(i)
                assert times[0] == pytest.approx(i * 0.5)

                # Repeated idle polls before the next frame arrive must return 0 frames.
                for poll_i in range(5):
                    idle_frames, idle_times, idle_ovf = mirror.timed_view()
                    assert not idle_ovf, f"Spurious overflow on idle poll {poll_i} after frame {i}"
                    assert (
                        idle_frames.shape[0] == 0
                    ), f"Spurious re-read of {idle_frames.shape[0]} frames on idle poll {poll_i} after frame {i}"
                    assert idle_times.shape[0] == 0
        finally:
            mirror.disconnect()
            await unit.shutdown()

    asyncio.run(_run())


def test_reshape_spectral_frames_transposes_when_freq_is_last():
    shape = SpectralShape(
        n_channels=4,
        n_bins=9,
        freq_min=0.0,
        freq_step=2.0,
        step_rate=5.0,
        channel_labels=None,
        unit="dB",
        freq_dim_index=2,
    )
    raw = np.arange(2 * 4 * 9, dtype=np.float32).reshape(2, 4, 9)
    out = reshape_spectral_frames(raw, shape)
    assert out.shape == (2, 9, 4)
    np.testing.assert_allclose(out[0, :, 1], raw[0, 1, :])


def test_shmem_spectral_widget_rebuild_and_mode_switch():
    _mod = pytest.importorskip(
        "ezmsg.tools.plot.shmem_spectrum",
        reason="needs PySide6 + phosphor with SpectrogramWidget",
        exc_type=ImportError,
    )
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    base = SpectralShape(
        n_channels=4,
        n_bins=33,
        freq_min=0.0,
        freq_step=1.0,
        step_rate=4.0,
        channel_labels=["c0", "c1", "c2", "c3"],
        unit="dB",
    )
    assert _mod.ShmemSpectralWidget._needs_rebuild(None, base) is True
    assert _mod.ShmemSpectralWidget._needs_rebuild(base, base._replace(n_channels=2)) is False
    assert _mod.ShmemSpectralWidget._needs_rebuild(base, base._replace(n_bins=65)) is True
    assert _mod.ShmemSpectralWidget._needs_rebuild(base, base._replace(step_rate=10.0)) is True

    w = _mod.ShmemSpectralWidget(
        f"test-spec-widget-{uuid.uuid4().hex[:8]}",
        mode="spectrogram",
        spectrogram_dur=6.0,
        log_freq=True,
        channel_offset=2,
    )
    w._timer.stop()
    try:
        # Building spectrogram mode works cleanly offscreen (QPainter, no GPU needed).
        w._apply_shape(base)
        assert w.mode == "spectrogram"
        assert w.plot is not None
        assert w.plot.log_freq is True
        assert w.plot.spectrogram_buffer.channel_offset == 2
        assert w.spectrogram_scale["display_dur"] == pytest.approx(6.0)
        assert w.freq_state["channel_offset"] == 2
    finally:
        w.shutdown()
