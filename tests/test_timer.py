"""Unit tests for flexllmgen.timer module."""

import time
import pytest

from flexllmgen.timer import _Timer, Timers, Tracer, Event


class TestTimer:
    """Tests for the _Timer class."""

    def test_init(self):
        """Test timer initialization."""
        timer = _Timer("test")
        assert timer.name == "test"
        assert timer.started is False
        assert timer.start_time is None
        assert timer.start_times == []
        assert timer.stop_times == []
        assert timer.costs == []

    def test_start(self):
        """Test timer start."""
        timer = _Timer("test")
        timer.start()
        assert timer.started is True
        assert timer.start_time is not None
        assert len(timer.start_times) == 1

    def test_start_already_started_raises(self):
        """Test that starting an already started timer raises AssertionError."""
        timer = _Timer("test")
        timer.start()
        with pytest.raises(AssertionError, match="has already been started"):
            timer.start()

    def test_stop(self):
        """Test timer stop."""
        timer = _Timer("test")
        timer.start()
        time.sleep(0.01)  # Sleep for 10ms
        timer.stop()
        assert timer.started is False
        assert len(timer.stop_times) == 1
        assert len(timer.costs) == 1
        assert timer.costs[0] >= 0.01

    def test_stop_not_started_raises(self):
        """Test that stopping a non-started timer raises AssertionError."""
        timer = _Timer("test")
        with pytest.raises(AssertionError, match="is not started"):
            timer.stop()

    def test_reset(self):
        """Test timer reset."""
        timer = _Timer("test")
        timer.start()
        timer.stop()
        timer.reset()
        assert timer.started is False
        assert timer.start_time is None
        assert timer.start_times == []
        assert timer.stop_times == []
        assert timer.costs == []

    def test_elapsed_empty(self):
        """Test elapsed time with no measurements."""
        timer = _Timer("test")
        assert timer.elapsed() == 0.0
        assert timer.elapsed("sum") == 0.0

    def test_elapsed_average(self):
        """Test elapsed time in average mode."""
        timer = _Timer("test")
        timer.start()
        time.sleep(0.01)
        timer.stop()
        timer.start()
        time.sleep(0.02)
        timer.stop()
        avg = timer.elapsed("average")
        assert avg >= 0.015  # Average of ~10ms and ~20ms

    def test_elapsed_sum(self):
        """Test elapsed time in sum mode."""
        timer = _Timer("test")
        timer.start()
        time.sleep(0.01)
        timer.stop()
        timer.start()
        time.sleep(0.01)
        timer.stop()
        total = timer.elapsed("sum")
        assert total >= 0.02

    def test_elapsed_invalid_mode_raises(self):
        """Test that invalid elapsed mode raises RuntimeError."""
        timer = _Timer("test")
        timer.start()
        timer.stop()
        with pytest.raises(RuntimeError, match="Supported mode"):
            timer.elapsed("invalid")

    def test_start_with_sync_func(self):
        """Test timer start with sync function."""
        sync_called = [False]

        def sync_func():
            sync_called[0] = True

        timer = _Timer("test")
        timer.start(sync_func=sync_func)
        assert sync_called[0] is True

    def test_stop_with_sync_func(self):
        """Test timer stop with sync function."""
        sync_called = [False]

        def sync_func():
            sync_called[0] = True

        timer = _Timer("test")
        timer.start()
        timer.stop(sync_func=sync_func)
        assert sync_called[0] is True

    def test_multiple_start_stop_cycles(self):
        """Test multiple start-stop cycles."""
        timer = _Timer("test")
        for i in range(3):
            timer.start()
            timer.stop()
        assert len(timer.costs) == 3
        assert len(timer.start_times) == 3
        assert len(timer.stop_times) == 3


class TestTimers:
    """Tests for the Timers class."""

    def test_init(self):
        """Test Timers initialization."""
        timers = Timers()
        assert timers.timers == {}

    def test_call_creates_new_timer(self):
        """Test that calling Timers creates a new timer."""
        timers = Timers()
        timer = timers("test")
        assert isinstance(timer, _Timer)
        assert timer.name == "test"

    def test_call_returns_existing_timer(self):
        """Test that calling Timers returns existing timer."""
        timers = Timers()
        timer1 = timers("test")
        timer2 = timers("test")
        assert timer1 is timer2

    def test_contains(self):
        """Test __contains__ method."""
        timers = Timers()
        assert "test" not in timers
        timers("test")
        assert "test" in timers

    def test_multiple_timers(self):
        """Test multiple named timers."""
        timers = Timers()
        timer1 = timers("timer1")
        timer2 = timers("timer2")
        assert timer1 is not timer2
        assert timer1.name == "timer1"
        assert timer2.name == "timer2"


class TestTracer:
    """Tests for the Tracer class."""

    def test_init(self):
        """Test Tracer initialization."""
        tracer = Tracer()
        assert tracer.events == []

    def test_log(self):
        """Test event logging."""
        tracer = Tracer()
        tracer.log("test_event", {"key": "value"})
        assert len(tracer.events) == 1
        event = tracer.events[0]
        assert isinstance(event, Event)
        assert event.name == "test_event"
        assert event.info == {"key": "value"}
        assert event.tstamp > 0

    def test_log_multiple_events(self):
        """Test logging multiple events."""
        tracer = Tracer()
        tracer.log("event1", "info1")
        tracer.log("event2", "info2")
        tracer.log("event3", "info3")
        assert len(tracer.events) == 3
        assert [e.name for e in tracer.events] == ["event1", "event2", "event3"]

    def test_log_with_sync_func(self):
        """Test logging with sync function."""
        sync_called = [False]

        def sync_func():
            sync_called[0] = True

        tracer = Tracer()
        tracer.log("test", "info", sync_func=sync_func)
        assert sync_called[0] is True

    def test_event_timestamp_ordering(self):
        """Test that event timestamps are in order."""
        tracer = Tracer()
        tracer.log("event1", None)
        time.sleep(0.001)
        tracer.log("event2", None)
        assert tracer.events[0].tstamp < tracer.events[1].tstamp


class TestEvent:
    """Tests for the Event namedtuple."""

    def test_event_creation(self):
        """Test Event creation."""
        event = Event(tstamp=1.0, name="test", info={"data": 123})
        assert event.tstamp == 1.0
        assert event.name == "test"
        assert event.info == {"data": 123}

    def test_event_fields(self):
        """Test Event field access."""
        event = Event(1.0, "test", None)
        assert event[0] == 1.0
        assert event[1] == "test"
        assert event[2] is None
