from __future__ import annotations

from silica_engine.early_cancel import EarlyCancels


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_a_remembered_cancel_is_taken_once() -> None:
    cancels = EarlyCancels()
    cancels.remember("a")
    assert cancels.take("a") is True
    assert cancels.take("a") is False
    assert cancels.take("never") is False


def test_a_cancel_expires() -> None:
    clock = Clock()
    cancels = EarlyCancels(ttl_s=10.0, clock=clock)
    cancels.remember("a")
    clock.now += 9.0
    cancels.remember("b")
    clock.now += 2.0
    assert cancels.take("a") is False
    assert cancels.take("b") is True
    assert len(cancels) == 0


def test_the_oldest_cancel_is_dropped_past_the_capacity() -> None:
    cancels = EarlyCancels(capacity=2)
    for request_id in ("a", "b", "c"):
        cancels.remember(request_id)
    assert len(cancels) == 2
    assert cancels.take("a") is False
    assert cancels.take("b") is True
    assert cancels.take("c") is True


def test_remembering_again_renews_the_age() -> None:
    clock = Clock()
    cancels = EarlyCancels(ttl_s=10.0, clock=clock)
    cancels.remember("a")
    clock.now += 8.0
    cancels.remember("a")
    clock.now += 8.0
    assert cancels.take("a") is True
