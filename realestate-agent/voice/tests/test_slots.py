import threading

from revoice.slots import SlotPool


def test_acquire_until_full_then_none():
    pool = SlotPool(lambda slot_id, version: object(), 3)
    taken = [pool.acquire() for _ in range(3)]
    assert all(taken) and len({s.id for s in taken}) == 3
    assert pool.acquire() is None
    pool.release(taken[1])
    assert pool.acquire().id == taken[1].id


def test_acquire_is_atomic_under_threads():
    pool = SlotPool(lambda slot_id, version: object(), 1)
    results = []
    barrier = threading.Barrier(20)

    def grab():
        barrier.wait()
        results.append(pool.acquire())

    threads = [threading.Thread(target=grab) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len([r for r in results if r is not None]) == 1


def test_draining_refuses():
    pool = SlotPool(lambda slot_id, version: object(), 2)
    pool.draining = True
    assert pool.acquire() is None
    assert pool.status()["draining"] is True


def test_status_and_on_release():
    pool = SlotPool(lambda slot_id, version: object(), 2)
    released = []
    pool.on_release = released.append
    slot = pool.acquire()
    status = pool.status()
    assert status["limit"] == 2
    assert status["slots"][slot.id] == {"id": slot.id, "state": "in_call", "version": 1}
    pool.release(slot)
    assert released == [slot]
    assert pool.status()["slots"][slot.id]["state"] == "idle"


def test_a_slot_needing_a_rebuild_is_released_failed_until_installed():
    pool = SlotPool(lambda slot_id, version: object(), 1)
    slot = pool.acquire()
    slot.needs_rebuild = True
    pool.release(slot)
    assert pool.status()["slots"][0]["state"] == "failed" and pool.acquire() is None
    assert pool.reserve(slot)
    pool.restore(slot)   # the rebuild failed: still not reusable
    assert pool.status()["slots"][0]["state"] == "failed"
    assert pool.reserve(slot)
    pool.install(slot, object(), 2)
    assert slot.needs_rebuild is False and pool.acquire() is slot
