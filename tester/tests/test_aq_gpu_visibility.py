from __future__ import annotations

import pytest
from tester.runtime.gpu_visibility import (
    logical_to_physical,
    visible_gpu_count,
    visible_physical_gpu_ids,
)


def test_unset_uses_nvml_order(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert visible_physical_gpu_ids() is None
    assert visible_gpu_count(8) == 8
    assert logical_to_physical((0, 2)) == (0, 2)


def test_aq_visible_ids_are_logical(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    assert visible_physical_gpu_ids() == (3, 5)
    assert visible_gpu_count(8) == 2
    assert logical_to_physical((0, 1)) == (3, 5)
    assert logical_to_physical((1,)) == (5,)


def test_empty_visibility_means_no_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert visible_physical_gpu_ids() == ()
    assert visible_gpu_count(8) == 0
    assert logical_to_physical(()) == ()
    with pytest.raises(ValueError):
        logical_to_physical((0,))


def test_out_of_range_logical_id_rejected(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    with pytest.raises(ValueError, match="valid ids are"):
        logical_to_physical((2,))


def test_uuid_visibility_rejected(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1234")
    with pytest.raises(ValueError, match="UUIDs are not supported"):
        visible_physical_gpu_ids()
