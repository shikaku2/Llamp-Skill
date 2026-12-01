#!/usr/bin/env python3
"""The lane's protocol rules, as unit tests.

These are the batteries that used to live in `selftests/llamp-index.py`; the probe is now a thin
wrapper around them, so `llamp-index selftest` (which the sidebar reads) and
`unittest-parallel -s . -t . -p 'test_*.py'` (which you read) can never disagree about what "the
lane works" means. Each battery reports its own aggregated list, so one run names every rule that
broke rather than stopping at the first.
"""
import unittest

from tests._battery import DEFAULT_CLI, install_probe, pending_battery, verdict_probe


class TestPendingQueue(unittest.TestCase):
    """SUPERSEDE / UPDATE / DENY-tombstone / contiguous rows / ghost-approve refusal, plus the
    byte-identity rules: symlinks, duplicate copies, and copies of what the index already owns."""

    def test_queue_rules(self):
        fails = []
        pending_battery(fails, DEFAULT_CLI)
        if fails:
            self.fail("; ".join(fails))


class TestInstall(unittest.TestCase):
    """`install` links the lane and nothing else: no build junk, in-lane bins only for
    --link-bins, and a blurb swap that cannot eat the user's other sections."""

    def test_install_behaviour(self):
        fails = []
        install_probe(fails, DEFAULT_CLI)
        if fails:
            self.fail("; ".join(fails))


class TestVerdicts(unittest.TestCase):
    """A probe's exit code IS its verdict: 1 -> STALE, 2 -> NO SAMPLE, and the two words differ
    so a missing sample cannot read as drift."""

    def test_probe_exit_contract(self):
        fails = []
        verdict_probe(fails, DEFAULT_CLI)
        if fails:
            self.fail("; ".join(fails))


if __name__ == "__main__":
    unittest.main()
