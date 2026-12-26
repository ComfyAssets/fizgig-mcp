"""Wait for an experiment the way a patient client would, also on a slow machine."""

import time

import pytest

LONGEST = 30  # seconds; only a stalled worker ever takes this long


def settled(workbench, experiment_id):
    """The finished record, once the worker has also let go of its lock.

    The worker saves its last state just before it releases the lock."""
    end = time.monotonic() + LONGEST
    while time.monotonic() < end:
        record = workbench.get_experiment(experiment_id)
        if record["state"] not in ("running", "submitted"):
            with workbench.store.lock().acquire(timeout=LONGEST):
                return record
        time.sleep(0.01)
    pytest.fail("runner stalled")
