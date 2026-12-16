"""A reservation short only because other work is in flight waits for it.

``reserve`` answers ``None`` for two different situations: the run's ceiling is
reached, and the pool is momentarily short because other leases hold money that
comes back when their calls return. A pool that treats the second as the first
spends an identity's attempt on a busy lane and trips the saturation counter
long before any in-flight call can return.
"""

from __future__ import annotations

import threading
import time

from iter_codex.standard_names.budget import BudgetManager


def _manager(total: float) -> BudgetManager:
    return BudgetManager(total_budget=total, run_id=None)


def test_reservation_waits_for_an_in_flight_lease_to_return():
    mgr = _manager(1.0)
    held = mgr.reserve(0.9)
    assert held is not None

    def _release() -> None:
        time.sleep(0.1)
        held.release_unused()

    releaser = threading.Thread(target=_release)
    releaser.start()
    started = time.monotonic()
    try:
        lease = mgr.reserve_wait(0.5, "generate_docs", timeout_seconds=5.0)
    finally:
        releaser.join()
    assert lease is not None, "an in-flight shortfall should be waited out"
    assert time.monotonic() - started >= 0.05
    lease.release_unused()
    assert mgr.last_refusal() is None


def test_reservation_at_the_ceiling_refuses_at_once_and_names_it():
    mgr = _manager(0.4)

    started = time.monotonic()
    assert mgr.reserve_wait(0.5, "generate_docs", timeout_seconds=5.0) is None
    assert time.monotonic() - started < 1.0, "a ceiling refusal must not wait"

    refusal = mgr.last_refusal()
    assert refusal is not None
    assert "provider ceiling" in refusal
    assert "budget_exhausted" in refusal
    assert "$0.5000" in refusal
    assert "cap $0.4000" in refusal
    assert "available $0.4000" in refusal


def test_a_phase_cap_refusal_is_not_waited_out():
    """Only money other leases hold is money that comes back."""
    mgr = BudgetManager(
        total_budget=10.0, phase_caps={"generate_docs": 0.1}, run_id=None
    )
    started = time.monotonic()
    assert mgr.reserve_wait(0.5, "generate_docs", timeout_seconds=2.0) is None
    assert time.monotonic() - started < 1.0
    assert "phase_cap_reached" in (mgr.last_refusal() or "")


def test_waiting_is_bounded_by_its_timeout():
    mgr = _manager(1.0)
    held = mgr.reserve(0.9)
    assert held is not None
    try:
        started = time.monotonic()
        assert mgr.reserve_wait(0.5, timeout_seconds=0.2) is None
        assert 0.2 <= time.monotonic() - started < 2.0
    finally:
        held.release_unused()
    assert mgr.last_refusal() is not None
    assert "in_flight_reservations" in (mgr.last_refusal() or "")


def test_the_async_reservation_does_not_block_the_event_loop():
    import asyncio

    from iter_codex.standard_names.budget import reserve_async

    mgr = _manager(1.0)
    held = mgr.reserve(0.9)
    assert held is not None

    async def _run() -> bool:
        task = asyncio.ensure_future(
            reserve_async(mgr, 0.5, phase="review_name", timeout_seconds=5.0)
        )
        await asyncio.sleep(0.05)
        released = not task.done()
        held.release_unused()
        lease = await task
        assert lease is not None
        lease.release_unused()
        return released

    assert asyncio.run(_run()), "the wait must not block the calling loop"
