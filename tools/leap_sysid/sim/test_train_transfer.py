import unittest
from types import SimpleNamespace

import numpy as np
import torch

from train_transfer import TICK, TransferAction, fitted_hand, public_state, step_goal


class TransferTests(unittest.TestCase):
    def test_delayed_profile(self):
        received = []
        term = TransferAction.__new__(TransferAction)
        term._target_ids = torch.arange(2)
        term._entity = SimpleNamespace(
            data=SimpleNamespace(encoder_bias=torch.zeros(1, 2)),
            set_joint_position_target=lambda x, **kwargs: received.append(x.clone() / TICK),
        )
        term.prior = torch.zeros(1, 2)
        term.goal = torch.tensor([[7., -2.]])
        term.profile = term.prior.clone()
        term._processed_actions = term.prior.clone()
        term.delay, term.substep, term.max_move = 4, 0, 0.7
        for _ in range(10):
            term.apply_actions()
        torch.testing.assert_close(torch.stack(received[:4]), torch.zeros(4, 1, 2))
        torch.testing.assert_close(received[-1], torch.tensor([[4.2, -2.]]))

    def test_model(self):
        p = np.stack([np.linspace(a, b, 16) for a, b in ((2., 4.), (.1, .3), (.01, .05), (-.01, .02))])
        m = fitted_hand(p).compile()
        np.testing.assert_allclose(m.actuator_gainprm[:, 0], p[0])
        np.testing.assert_allclose(m.actuator_biasprm[:, 1], -p[0])
        np.testing.assert_allclose(m.dof_damping, p[1])
        np.testing.assert_allclose(m.dof_frictionloss, p[2])
        np.testing.assert_allclose(m.actuator_biasprm[:, 0], p[3])

    def test_delta_and_absolute(self):
        last = torch.tensor([[0., 10., -10., 123.]])
        raw = torch.tensor([[6., -6., 0., 3.]])
        low = torch.full_like(last, -150.)
        high = torch.full_like(last, 125.)
        home = torch.zeros_like(last)
        for delta, want in [(True, [7., 3., -10., 125.]), (False, [7., 3., -3., 125.])]:
            goal = step_goal(last, raw, home, low, high, delta)
            torch.testing.assert_close(goal, torch.tensor([want]))
            self.assertTrue(((goal - last).abs() <= 7).all())

    def test_reset_and_feedback(self):
        q = torch.tensor([[22., 10.], [-11., -21.]]) * TICK
        obj = SimpleNamespace(data=SimpleNamespace(joint_pos=q))
        term = TransferAction.__new__(TransferAction)
        term._entity, term._offset = obj, torch.zeros_like(q)
        term._raw_actions = torch.ones_like(q)
        term.low, term.high = torch.full_like(q, -20), torch.full_like(q, 20)
        term.goal, term.prior, term.profile = [torch.ones_like(q) for _ in range(3)]
        term.reset(torch.tensor([0]))
        env = SimpleNamespace(scene={"robot":obj}, action_manager=SimpleNamespace(get_term=lambda _:term))
        expected = torch.tensor([[20., 10.], [1., 1.]])
        for x in (term.goal, term.prior, term.profile):
            torch.testing.assert_close(x, expected)
        torch.testing.assert_close(public_state(env, 0)[:, 2:], expected * TICK / .6)


if __name__ == "__main__":
    unittest.main()
