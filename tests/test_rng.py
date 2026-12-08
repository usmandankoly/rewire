"""Named random streams are repeatable and independent of each other."""
import numpy as np
from rewire import config, rng

SEED = config.load("study")["seed"]


def test_same_name_same_draws():
    assert np.array_equal(rng.stream("a", SEED).random(5), rng.stream("a", SEED).random(5))


def test_different_names_differ():
    assert not np.array_equal(rng.stream("a", SEED).random(5), rng.stream("b", SEED).random(5))


def test_study_seed_is_the_methods_seed():
    assert SEED == 20261105


def test_draws_are_the_same_on_every_machine():
    # Fixed when the module was written (numpy 2.5.2, x86-64). The study machine is ARM:
    # the same numbers there show that a stream does not depend on the machine.
    assert rng.stream("bootstrap.channels", SEED).integers(0, 1_000_000, 4).tolist() == [319538, 219025, 220776, 985967]
