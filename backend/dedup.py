"""Near-duplicate detection for photos that arrive more than once.

WhatsApp can deliver the same picture twice a second or two apart — e.g. a standard-quality
copy plus an HD copy when the sender has HD enabled. The two copies are different files
(different bytes, slightly different match scores), so a file hash can't tell they're the
same photo. A difference hash (dHash) of the downscaled grayscale image survives
re-encoding and resizing: on real copies from the activity log the distance was 0–1 bits
of 64, versus 4+ for distinct photos.
"""
import time

import cv2
import numpy as np

# Hamming distance (of 64 bits) at or below which two photos count as the same picture.
MAX_DISTANCE = 3
# Only compare against photos matched this recently — copies arrive within seconds.
WINDOW_SECONDS = 15 * 60


def image_dhash(data: bytes) -> int | None:
    """64-bit difference hash of an encoded image, or None if it can't be decoded."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()  # is each pixel brighter than its right neighbour?
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


class RecentMatches:
    """Hashes of photos matched in the last few minutes.

    check_and_add has no awaits, so on the asyncio event loop two photos finishing
    analysis at the same moment can't both slip past each other.
    """

    def __init__(self) -> None:
        self._items: list[tuple[float, int]] = []

    def _prune(self, now: float) -> None:
        self._items = [(t, h) for t, h in self._items if now - t <= WINDOW_SECONDS]

    def check_and_add(self, h: int) -> float | None:
        """Return the age in seconds of a near-identical recent photo, or None if this is
        new (in which case it is remembered)."""
        now = time.monotonic()
        self._prune(now)
        for t, other in self._items:
            if (h ^ other).bit_count() <= MAX_DISTANCE:  # Hamming distance
                return now - t
        self._items.append((now, h))
        return None

    def forget(self, h: int) -> None:
        """Un-remember a photo, e.g. because forwarding it failed and a later copy should get a turn."""
        self._items = [(t, o) for t, o in self._items if o != h]
