import math
import pytest
from cexsearch.policy_gradient import leave_one_out_advantages, sequence_policy_loss


def test_leave_one_out_uses_other_rewards_and_preserves_constant_groups():
    assert leave_one_out_advantages([1, 0, 0, 0]) == [1, -1/3, -1/3, -1/3]
    assert leave_one_out_advantages([1, 1, 0, 0]) == pytest.approx([2/3, 2/3, -2/3, -2/3])
    assert leave_one_out_advantages([0]*4) == [0]*4
    assert leave_one_out_advantages([1]*4) == [0]*4
    with pytest.raises(ValueError): leave_one_out_advantages([1])
    with pytest.raises(ValueError): leave_one_out_advantages([1, None])


def test_sequence_loss_keeps_length_and_total_batch_denominator():
    assert sequence_policy_loss(-10., 1., 8) == 1.25
    assert sequence_policy_loss(-20., 1., 8) == 2.5
    assert sequence_policy_loss(-10., -1., 8) == -1.25
    assert sequence_policy_loss(-10., 0., 8) == 0
    with pytest.raises(ValueError): sequence_policy_loss(-1., float('nan'), 4)


def test_finite_difference_bandit_gradient_increases_rewarded_action_probability():
    advantages = leave_one_out_advantages([1, 0, 0, 0])
    def loss(theta):
        probability = 1/(1+math.exp(-theta))
        logs = [math.log(probability)]+[math.log1p(-probability)]*3
        return sum(sequence_policy_loss(logp, advantage, 4) for logp, advantage in zip(logs, advantages))
    for theta in [-2., 0., 2.]:
        gradient = (loss(theta+1e-5)-loss(theta-1e-5))/(2e-5)
        assert gradient == pytest.approx(-.25, abs=1e-8)
