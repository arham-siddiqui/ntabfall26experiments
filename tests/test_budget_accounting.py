import pytest
import torch

from src.evaluation.discovery_cost import PHASES, CostMeter, amortized_cost


def test_counts_are_attributed_to_the_active_phase():
    m = CostMeter()
    x = torch.zeros(4, 10, dtype=torch.long)
    with m.track("source_discovery"):
        m.forward(x)
        m.intervention(x)
        m.backward(x)
        m.touch("a", [1, 2, 2])
    with m.track("target_adaptation"):
        m.intervention(x)
    s = m.summary(flops_per_token=10.0)
    assert set(s) == set(PHASES)
    sd, ta, ev = s["source_discovery"], s["target_adaptation"], s["evaluation"]
    assert sd["forward_passes"] == 2 and sd["interventions"] == 1 and sd["backward_passes"] == 1
    assert sd["forward_tokens"] == 80 and sd["n_scenarios"] == 2
    assert sd["est_flops"] == 10.0 * (80 + 2 * 40)
    assert ta["interventions"] == 1 and ta["forward_passes"] == 1 and ev["forward_passes"] == 0


def test_computation_outside_a_phase_is_an_error():
    m = CostMeter()
    with pytest.raises(RuntimeError):
        m.forward(torch.zeros(1, 3))
    with pytest.raises(AssertionError):
        with m.track("free_lunch"):
            pass


def test_nested_phases_restore_outer_phase():
    m = CostMeter()
    x = torch.zeros(1, 2)
    with m.track("target_adaptation"):
        with m.track("evaluation"):
            m.forward(x)
        m.forward(x)
    assert m.c["evaluation"].forward_passes == 1 and m.c["target_adaptation"].forward_passes == 1


def test_amortized_cost():
    assert amortized_cost(100, [0, 0, 0]) == [100, 100, 100]
    assert amortized_cost(0, [5, 5]) == [5, 10]
