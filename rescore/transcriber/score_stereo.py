"""Compact spectral/spatial timbre features for detected score notes."""

from __future__ import annotations

import math

import numpy as np
import soundfile as sf
import soxr


TARGET_RATE = 22050
FFT_SIZE = 4096  # 185.76 ms at TARGET_RATE
HARMONICS = 8
FEATURES_PER_FRAME = HARMONICS * 4
FEATURE_COUNT = FEATURES_PER_FRAME * 2  # mean and temporal standard deviation
_WINDOW = np.hanning(FFT_SIZE).astype(np.float32)
_EPS = 1e-12
_BATCH_SECONDS = 4.0


def _note_centers(notes, offset):
    centers = np.empty((len(notes), 3), dtype=np.float64)
    pitches = np.empty(len(notes), dtype=np.int16)
    for i, note in enumerate(notes):
        try:
            start = float(note["start"])
            end = float(note["end"])
            pitch = int(note["pitch"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Each note needs numeric start, end, and MIDI pitch") from exc
        if not np.isfinite(start) or not np.isfinite(end) or end < start:
            raise ValueError("Note times must be finite and end must not precede start")
        if not 0 <= pitch <= 127:
            raise ValueError("MIDI pitch must be in 0..127")
        centers[i] = offset + np.array([start, (start + end) / 2, end])
        pitches[i] = pitch
    return centers, pitches


def _extract_frame(audio, chunk_start, source_rate, center, channels):
    """Take a zero-padded target-rate frame from one resampled source chunk."""
    target_start = int(round(chunk_start * TARGET_RATE / source_rate))
    target_center = int(round(center * TARGET_RATE))
    local_center = target_center - target_start
    left = local_center - FFT_SIZE // 2
    right = left + FFT_SIZE
    frame = np.zeros((FFT_SIZE, channels), dtype=np.float32)
    src_left = max(0, left)
    src_right = min(len(audio), right)
    if src_right > src_left:
        dst_left = src_left - left
        frame[dst_left:dst_left + src_right - src_left] = audio[src_left:src_right]
    return frame


def _frame_partials(frame, pitch):
    """Return four 8-partial vectors from one stereo frame."""
    frame = np.nan_to_num(frame, nan=0.0, posinf=0.0, neginf=0.0).clip(-1, 1)
    if frame.shape[1] == 1:
        left = right = frame[:, 0] * _WINDOW
    else:
        left = frame[:, 0] * _WINDOW
        right = frame[:, 1] * _WINDOW
    left_mag = np.abs(np.fft.rfft(left))
    right_mag = np.abs(np.fft.rfft(right))
    mid_mag = np.abs(np.fft.rfft((left + right) * 0.5))
    side_mag = np.abs(np.fft.rfft((left - right) * 0.5))
    total_power = (left_mag**2 + right_mag**2) * 0.5

    fundamental = 440.0 * 2 ** ((int(pitch) - 69) / 12)
    bin_hz = TARGET_RATE / FFT_SIZE
    nyquist = TARGET_RATE / 2
    peaks = np.zeros(HARMONICS, dtype=np.float64)
    left_peaks = np.zeros(HARMONICS, dtype=np.float64)
    right_peaks = np.zeros(HARMONICS, dtype=np.float64)
    mid_peaks = np.zeros(HARMONICS, dtype=np.float64)
    side_peaks = np.zeros(HARMONICS, dtype=np.float64)
    for h in range(1, HARMONICS + 1):
        hz = fundamental * h
        if hz > nyquist:
            continue
        lo_hz = hz * 2 ** (-1 / 24)
        hi_hz = hz * 2 ** (1 / 24)
        lo = max(1, int(math.ceil(lo_hz / bin_hz)))
        hi = min(len(total_power) - 1, int(math.floor(hi_hz / bin_hz)))
        if lo > hi:
            nearest = int(round(hz / bin_hz))
            lo = hi = min(len(total_power) - 1, max(1, nearest))
        peak_bin = lo + int(np.argmax(total_power[lo:hi + 1]))
        peaks[h - 1] = total_power[peak_bin]
        left_peaks[h - 1] = left_mag[peak_bin]
        right_peaks[h - 1] = right_mag[peak_bin]
        mid_peaks[h - 1] = mid_mag[peak_bin]
        side_peaks[h - 1] = side_mag[peak_bin]

    shape = peaks / (peaks.sum() + _EPS)
    full = peaks / (total_power.sum() + _EPS)
    balance = (left_peaks - right_peaks) / (left_peaks + right_peaks + _EPS)
    side_fraction = side_peaks**2 / (side_peaks**2 + mid_peaks**2 + _EPS)
    return np.concatenate((shape, full, balance, side_fraction))


def spatial(path, notes, *, offset=0.0):
    """Extract finite ``float32`` note features from mono or stereo audio.

    For every explicit ``{start, end, pitch}`` note, three 4096-sample Hann
    frames are centered at onset, midpoint, and release after adding ``offset``.
    Audio is resampled to 22.05 kHz. The output columns are, in order, mean and
    standard deviation across those frames for each of: 8-partial normalized
    shape, 8 partial/full-spectrum power ratios, 8 left/right balances, and 8
    side/mid power fractions (64 columns total). Input is read in coalesced
    four-second blocks with frame overlap, avoiding one seek per note.
    """
    if not np.isfinite(offset) or offset < 0:
        raise ValueError("offset must be finite and non-negative")
    notes = list(notes)
    if not notes:
        return np.empty((0, FEATURE_COUNT), dtype=np.float32)
    centers, pitches = _note_centers(notes, float(offset))
    per_frame = np.zeros((len(notes), 3, FEATURES_PER_FRAME), dtype=np.float32)

    with sf.SoundFile(path, mode="r") as stream:
        source_rate = int(stream.samplerate)
        channels = int(stream.channels)
        frame_count = int(len(stream))
        if source_rate < 4000 or source_rate > 384000:
            raise ValueError(f"Unsupported sample rate: {source_rate}")
        if channels not in (1, 2):
            raise ValueError(f"Expected mono or stereo audio, got {channels} channels")
        if frame_count == 0:
            return np.zeros((len(notes), FEATURE_COUNT), dtype=np.float32)

        source_centers = np.rint(centers * source_rate).astype(np.int64)
        batch_frames = int(round(_BATCH_SECONDS * source_rate))
        overlap = int(math.ceil((FFT_SIZE / TARGET_RATE) * source_rate / 2))
        assignments = {}
        for note_index in range(len(notes)):
            for frame_index in range(3):
                center_frame = int(source_centers[note_index, frame_index])
                bucket = max(0, center_frame // batch_frames)
                assignments.setdefault(bucket, []).append((note_index, frame_index))

        for bucket, requests in assignments.items():
            source_lo = min(frame_count, max(0, bucket * batch_frames - overlap))
            source_hi = max(source_lo, min(frame_count, (bucket + 1) * batch_frames + overlap))
            stream.seek(source_lo)
            block = stream.read(max(0, source_hi - source_lo), dtype="float32", always_2d=True)
            if source_rate != TARGET_RATE and len(block):
                block = soxr.resample(block, source_rate, TARGET_RATE)
            for note_index, frame_index in requests:
                frame = _extract_frame(
                    block,
                    source_lo,
                    source_rate,
                    centers[note_index, frame_index],
                    channels,
                )
                frame_values = _frame_partials(frame, pitches[note_index])
                first = frame_index * FEATURES_PER_FRAME
                per_frame[note_index, frame_index] = frame_values

    result = np.concatenate((per_frame.mean(axis=1), per_frame.std(axis=1)), axis=1)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
