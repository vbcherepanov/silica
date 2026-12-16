from __future__ import annotations

from silica_engine.keepwarm import KEEP_WARM_S, TOUCH_INTERVAL_S, KeepWarm, touch_gpu


class Bench:
    def __init__(self) -> None:
        self.now = 100.0
        self.touches: list[float] = []
        self.warm = KeepWarm(lambda: self.touches.append(self.now), lambda: self.now)

    def idle(self, seconds: float, step: float = 0.1) -> None:
        for _ in range(round(seconds / step)):
            self.now += step
            self.warm.tick()


def test_an_engine_that_never_worked_is_left_alone() -> None:
    bench = Bench()
    bench.idle(5)
    assert bench.touches == []
    assert bench.warm.wait_s(1.0) == 1.0


def test_after_work_the_gpu_is_touched_at_the_interval() -> None:
    bench = Bench()
    bench.warm.used()
    bench.idle(10)
    gaps = [b - a for a, b in zip([100.0, *bench.touches], bench.touches, strict=False)]
    assert len(bench.touches) >= 16
    assert all(TOUCH_INTERVAL_S <= gap < TOUCH_INTERVAL_S + 0.11 for gap in gaps)
    assert bench.warm.wait_s(1.0) == TOUCH_INTERVAL_S
    assert bench.warm.wait_s(0.2) == 0.2


def test_touching_ends_and_starts_again_with_the_next_request() -> None:
    bench = Bench()
    bench.warm.used()
    bench.idle(KEEP_WARM_S + 1)
    last = bench.touches[-1]
    assert last < 100.0 + KEEP_WARM_S
    bench.idle(30)
    assert bench.touches[-1] == last
    assert bench.warm.wait_s(1.0) == 1.0
    bench.warm.used()
    bench.idle(1)
    assert bench.touches[-1] > last


def test_the_real_touch_runs() -> None:
    touch_gpu()
