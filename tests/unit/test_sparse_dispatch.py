"""Sparse CPU routing must preserve selection, ordering and probability rows."""

import pytest

from aether.runtime.routing import routed_inputs


@pytest.mark.parametrize("bank_size", [8, 16, 64])
def test_visit_only_occupied_experts_for_sparse_cpu_batches(bank_size, monkeypatch):
    torch = pytest.importorskip("torch")
    experts = list(range(bank_size))
    # Repeated experts across rows and nonmonotone choices within a row.
    selected = torch.tensor([[6, 0], [2, 6], [2, 0], [6, 2]])
    weights = torch.tensor([[0.1, 0.25], [0.6, 0.2], [0.2, 0.02], [0.2, 0.5]])
    source = torch.arange(32).view(4, 8)
    dispatches = []
    original = torch.where

    def record(test):
        dispatches.append(test)
        return original(test)

    monkeypatch.setattr(torch, "where", record)
    result = list(routed_inputs(experts, selected, weights, source, torch=torch))
    assert len(dispatches) == (3 if bank_size >= 16 else bank_size)
    assert [part[0] for part in result] == [0, 2, 6]
    for expert, inputs, scale, rows in result:
        expected, slots = original(selected == expert)
        assert torch.equal(rows, expected)
        assert torch.equal(inputs, source[expected])
        assert torch.equal(scale, weights[expected, slots, None])


@pytest.mark.parametrize("device", ["cuda", "mps", "xpu"])
def test_device_route_selection_does_not_read_ids_on_host(device):
    # Test the dispatch decision without pretending to execute a device kernel.
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    values = torch.tensor([[2, 1], [3, 0]])

    class ResidentIndices:
        def __eq__(self, index):
            return values == index

    indices = ResidentIndices()
    indices.device = SimpleNamespace(type=device)
    rows = list(
        routed_inputs(list(range(16)), indices, torch.ones(2, 2), torch.ones(2, 8), torch=torch)
    )
    assert [r[0] for r in rows] == [0, 1, 2, 3]
