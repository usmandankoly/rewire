"""Named random streams.

Every random choice in the study draws from a stream that is derived from the
one study seed and the stream's name. Adding or reordering a stage therefore
cannot change the draws of any other stage.

Specification: Experiment and Code Plan, Section 4 (Seeds) and Section 9
(Readings: random streams).
"""
from __future__ import annotations

import zlib

import numpy as np


def stream(name: str, seed: int) -> np.random.Generator:
    """Return the generator for the stream called `name`.

    The generator is PCG64 seeded from `seed` with a spawn key equal to the
    CRC-32 of the name, so the same name and seed always give the same draws.
    """
    if not name:
        raise ValueError("a stream needs a name")
    key = zlib.crc32(name.encode("utf-8"))
    sequence = np.random.SeedSequence(entropy=seed, spawn_key=(key,))
    return np.random.Generator(np.random.PCG64(sequence))
