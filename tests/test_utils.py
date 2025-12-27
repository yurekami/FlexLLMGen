"""Unit tests for flexllmgen.utils module."""

import argparse
import pytest
import numpy as np

from flexllmgen.utils import (
    KB, MB, GB, T,
    Task,
    BenchmarkResult,
    ValueHolder,
    array_1d,
    array_2d,
    array_3d,
    array_4d,
    str2bool,
    sample_from_range,
    piecewise_linear_func,
)


class TestConstants:
    """Tests for size constants."""

    def test_kb(self):
        assert KB == 1024

    def test_mb(self):
        assert MB == 1024 * 1024

    def test_gb(self):
        assert GB == 1024 * 1024 * 1024

    def test_t(self):
        assert T == 1e12


class TestTask:
    """Tests for the Task dataclass."""

    def test_task_creation(self):
        """Test Task creation with required fields."""
        inputs = np.array([[1, 2, 3]])
        task = Task(
            inputs=inputs,
            prompt_len=3,
            gen_len=10,
            cut_gen_len=None,
            do_sample=True,
            temperature=0.7,
            stop=None
        )
        assert np.array_equal(task.inputs, inputs)
        assert task.prompt_len == 3
        assert task.gen_len == 10
        assert task.cut_gen_len is None
        assert task.do_sample is True
        assert task.temperature == 0.7
        assert task.stop is None

    def test_task_with_list_inputs(self):
        """Test Task creation with list inputs."""
        inputs = [[1, 2, 3], [4, 5, 6]]
        task = Task(
            inputs=inputs,
            prompt_len=3,
            gen_len=5,
            cut_gen_len=3,
            do_sample=False,
            temperature=1.0,
            stop=50256
        )
        assert task.inputs == inputs
        assert task.cut_gen_len == 3
        assert task.stop == 50256

    def test_task_is_frozen(self):
        """Test that Task is immutable (frozen)."""
        task = Task(
            inputs=[[1]],
            prompt_len=1,
            gen_len=1,
            cut_gen_len=None,
            do_sample=True,
            temperature=0.5,
            stop=None
        )
        with pytest.raises(Exception):  # FrozenInstanceError
            task.prompt_len = 10


class TestBenchmarkResult:
    """Tests for the BenchmarkResult dataclass."""

    def test_benchmark_result_creation(self):
        """Test BenchmarkResult creation."""
        result = BenchmarkResult(
            prefill_latency=1.0,
            prefill_throughput=100.0,
            decode_latency=2.0,
            decode_throughput=50.0,
            total_latency=3.0,
            total_throughput=75.0
        )
        assert result.prefill_latency == 1.0
        assert result.prefill_throughput == 100.0
        assert result.decode_latency == 2.0
        assert result.decode_throughput == 50.0
        assert result.total_latency == 3.0
        assert result.total_throughput == 75.0


class TestValueHolder:
    """Tests for the ValueHolder class."""

    def test_init(self):
        """Test ValueHolder initialization."""
        holder = ValueHolder()
        assert holder.val is None

    def test_store(self):
        """Test storing a value."""
        holder = ValueHolder()
        holder.store(42)
        assert holder.val == 42

    def test_store_when_not_empty_raises(self):
        """Test that storing when not empty raises AssertionError."""
        holder = ValueHolder()
        holder.store(42)
        with pytest.raises(AssertionError):
            holder.store(100)

    def test_pop(self):
        """Test popping a value."""
        holder = ValueHolder()
        holder.store("test")
        result = holder.pop()
        assert result == "test"
        assert holder.val is None

    def test_pop_empty(self):
        """Test popping from empty holder."""
        holder = ValueHolder()
        result = holder.pop()
        assert result is None

    def test_clear(self):
        """Test clearing the holder."""
        holder = ValueHolder()
        holder.store([1, 2, 3])
        holder.clear()
        assert holder.val is None

    def test_store_pop_cycle(self):
        """Test multiple store-pop cycles."""
        holder = ValueHolder()
        holder.store(1)
        assert holder.pop() == 1
        holder.store(2)
        assert holder.pop() == 2
        holder.store(3)
        holder.clear()
        holder.store(4)
        assert holder.pop() == 4


class TestArrayFunctions:
    """Tests for array creation functions."""

    def test_array_1d(self):
        """Test 1D array creation."""
        arr = array_1d(3, ValueHolder)
        assert len(arr) == 3
        assert all(isinstance(x, ValueHolder) for x in arr)
        # Ensure each element is a unique instance
        assert arr[0] is not arr[1]

    def test_array_2d(self):
        """Test 2D array creation."""
        arr = array_2d(2, 3, ValueHolder)
        assert len(arr) == 2
        assert len(arr[0]) == 3
        assert len(arr[1]) == 3
        assert all(isinstance(x, ValueHolder) for row in arr for x in row)

    def test_array_3d(self):
        """Test 3D array creation."""
        arr = array_3d(2, 3, 4, ValueHolder)
        assert len(arr) == 2
        assert len(arr[0]) == 3
        assert len(arr[0][0]) == 4
        total = sum(1 for a in arr for b in a for c in b)
        assert total == 2 * 3 * 4

    def test_array_4d(self):
        """Test 4D array creation."""
        arr = array_4d(2, 2, 2, 2, ValueHolder)
        assert len(arr) == 2
        assert len(arr[0]) == 2
        assert len(arr[0][0]) == 2
        assert len(arr[0][0][0]) == 2
        total = sum(1 for a in arr for b in a for c in b for d in c)
        assert total == 2 * 2 * 2 * 2


class TestStr2Bool:
    """Tests for str2bool function."""

    def test_bool_input(self):
        """Test with boolean input."""
        assert str2bool(True) is True
        assert str2bool(False) is False

    def test_true_strings(self):
        """Test true string values."""
        for val in ['yes', 'Yes', 'YES', 'true', 'True', 'TRUE', 't', 'T', 'y', 'Y', '1']:
            assert str2bool(val) is True

    def test_false_strings(self):
        """Test false string values."""
        for val in ['no', 'No', 'NO', 'false', 'False', 'FALSE', 'f', 'F', 'n', 'N', '0']:
            assert str2bool(val) is False

    def test_invalid_string_raises(self):
        """Test that invalid string raises ArgumentTypeError."""
        with pytest.raises(argparse.ArgumentTypeError, match="Boolean value expected"):
            str2bool("invalid")
        with pytest.raises(argparse.ArgumentTypeError):
            str2bool("maybe")
        with pytest.raises(argparse.ArgumentTypeError):
            str2bool("2")


class TestSampleFromRange:
    """Tests for sample_from_range function."""

    def test_k_minus_one_powers_of_two(self):
        """Test with k=-1 returns powers of 2."""
        result = sample_from_range(16, -1)
        assert result == [1, 2, 4, 8]

    def test_k_minus_one_small_n(self):
        """Test k=-1 with small n."""
        assert sample_from_range(1, -1) == [1]
        assert sample_from_range(2, -1) == [1]
        assert sample_from_range(3, -1) == [1, 2]

    def test_k_equals_one(self):
        """Test k=1 returns [1]."""
        assert sample_from_range(10, 1) == [1]
        assert sample_from_range(100, 1) == [1]

    def test_k_greater_than_one(self):
        """Test with k > 1."""
        result = sample_from_range(10, 3)
        assert len(result) == 3
        assert result[0] == 1
        assert all(1 <= x <= 10 for x in result)

    def test_evenly_spaced_samples(self):
        """Test that samples are evenly spaced."""
        result = sample_from_range(11, 6)
        # With n=11, k=6: step = 10 // 5 = 2
        # range(1, 12, 2) = [1, 3, 5, 7, 9, 11]
        assert result == [1, 3, 5, 7, 9, 11]


class TestPiecewiseLinearFunc:
    """Tests for piecewise_linear_func function."""

    def test_simple_linear(self):
        """Test simple linear interpolation."""
        xs = [0, 10]
        ys = [0, 100]
        func = piecewise_linear_func(xs, ys)
        assert func(5) == pytest.approx(50)
        assert func(0) == pytest.approx(0)
        assert func(10) == pytest.approx(100)

    def test_piecewise(self):
        """Test piecewise linear with multiple segments."""
        xs = [0, 5, 10]
        ys = [0, 50, 100]
        func = piecewise_linear_func(xs, ys)
        assert func(2.5) == pytest.approx(25)
        assert func(7.5) == pytest.approx(75)

    def test_unordered_input(self):
        """Test that function handles unordered input."""
        xs = [10, 0, 5]
        ys = [100, 0, 50]
        func = piecewise_linear_func(xs, ys)
        assert func(5) == pytest.approx(50)

    def test_extrapolation(self):
        """Test extrapolation beyond input range."""
        xs = [0, 10]
        ys = [0, 100]
        func = piecewise_linear_func(xs, ys)
        # Due to padding, should extrapolate
        assert func(-5) == pytest.approx(-50)
        assert func(15) == pytest.approx(150)
