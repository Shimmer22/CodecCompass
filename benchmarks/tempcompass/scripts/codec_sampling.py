"""Sample real I/P pictures from an original encoded video timeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np


@dataclass
class SampledPicture:
    image: object
    picture_type: str
    timestamp_s: float
    source_index: int
    gop_index: int
    full_anchor: bool
    # Motion-vector records from every intervening P picture, including this one.
    # None denotes an I anchor or an incomplete MV chain requiring full refresh.
    p_motion_chain: tuple[np.ndarray, ...] | None


def picture_type_name(value) -> str:
    text = str(value)
    return {"1": "I", "2": "P", "3": "B"}.get(text, text.rsplit(".", 1)[-1])


def frame_timestamp_s(frame, stream) -> float:
    if frame.time is not None:
        return float(frame.time)
    if frame.pts is not None and stream.time_base is not None:
        return float(frame.pts * stream.time_base)
    raise RuntimeError("Decoded frame has neither time nor PTS/time_base")


def sample_original_ip(path: Path, min_interval_s: float = 0.5) -> list[SampledPicture]:
    """Keep every I anchor and eligible real P pictures without transcoding.

    Eligible I pictures and P pictures are separated by at least the requested
    interval. P pictures before the next sampling deadline are decoded but not sent to the
    VLM. Their motion vectors are retained in the selected P picture's motion
    chain so physical change is accumulated over the complete sampling gap.
    B-picture vectors are intentionally excluded because B pictures are not
    references for the selected forward I/P state used by this prototype.
    """

    selected: list[SampledPicture] = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.options = {"flags2": "+export_mvs"}
        have_selected_in_gop = False
        last_selected_time = 0.0
        gop_index = -1
        pending_p_vectors: list[np.ndarray | None] = []

        for source_index, frame in enumerate(container.decode(stream)):
            kind = picture_type_name(frame.pict_type)
            timestamp = frame_timestamp_s(frame, stream)
            side_data = frame.side_data.get("MOTION_VECTORS")
            vectors = None if side_data is None else side_data.to_ndarray().copy()

            if kind == "I":
                gop_index += 1
                have_selected_in_gop = False
                pending_p_vectors.clear()
                if selected and timestamp - last_selected_time + 1e-9 < min_interval_s:
                    continue
                selected.append(SampledPicture(
                    image=frame.to_image(),
                    picture_type="I",
                    timestamp_s=timestamp,
                    source_index=source_index,
                    gop_index=gop_index,
                    full_anchor=True,
                    p_motion_chain=None,
                ))
                have_selected_in_gop = True
                last_selected_time = timestamp
                continue

            if kind != "P" or gop_index < 0:
                continue

            pending_p_vectors.append(vectors)
            if timestamp - last_selected_time + 1e-9 < min_interval_s:
                continue

            full_anchor = not have_selected_in_gop
            complete_chain = None
            if not full_anchor and pending_p_vectors and all(item is not None for item in pending_p_vectors):
                complete_chain = tuple(item for item in pending_p_vectors if item is not None)
            selected.append(SampledPicture(
                image=frame.to_image(),
                picture_type="P",
                timestamp_s=timestamp,
                source_index=source_index,
                gop_index=gop_index,
                full_anchor=full_anchor,
                p_motion_chain=complete_chain,
            ))
            have_selected_in_gop = True
            last_selected_time = timestamp
            pending_p_vectors.clear()

    if len(selected) < 2:
        raise RuntimeError(f"{path} produced fewer than two sampled I/P pictures")
    return selected
