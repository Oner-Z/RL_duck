"""Route control must correct drift without erasing requested turns."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from walking import TASK, RouteVelocityCommand, configure_walking_route


def controller(yaw=0., y=0., turn=0.):
    c = object.__new__(RouteVelocityCommand)
    c._env = SimpleNamespace(step_dt=.02)
    c.robot = SimpleNamespace(data=SimpleNamespace(heading_w=torch.tensor([yaw]), root_link_pos_w=torch.tensor([[0., y, 0.]])))
    c.route_ready = torch.tensor([True])
    c.route_yaw = torch.zeros(1)
    c.route_pos = torch.zeros(1, 2)
    c.nominal = torch.tensor([[.3, 0., turn]])
    c.vel_command_b = torch.zeros(1, 3)
    c.is_standing_env = torch.tensor([False])
    return c


def test_drift_feedback_has_correct_sign_and_does_not_accumulate_in_commands():
    c = controller(yaw=.2, y=.1)
    c._update_command()
    assert c.vel_command_b[0, 2] < 0
    assert c.vel_command_b[0, 1] < 0
    first = c.vel_command_b.clone()
    c._update_command()
    torch.testing.assert_close(c.vel_command_b, first)
    torch.testing.assert_close(c.nominal, torch.tensor([[.3, 0., 0.]]))


def test_turn_moves_reference_instead_of_forcing_initial_heading():
    c = controller(turn=.5)
    c._update_command()
    torch.testing.assert_close(c.route_yaw, torch.tensor([.01]))
    assert c.vel_command_b[0, 2] == .5


def test_stationary_command_stays_zero():
    c = controller(yaw=1., y=1.)
    c.is_standing_env[:] = True
    c.nominal[:] = 0
    c._update_command()
    assert not c.vel_command_b.any()


def test_configuration_keeps_observation_layout_and_other_tasks():
    from mjlab.tasks.registry import load_env_cfg
    cfg = load_env_cfg(TASK)
    observations = repr(cfg.observations)
    configure_walking_route(cfg, TASK)
    assert repr(cfg.observations) == observations
    assert 'route_heading' in cfg.rewards
    assert 'route_cross_track' in cfg.rewards
    other = load_env_cfg('Mjlab-Roulade-Flat-MicroDuck')
    before = repr(other)
    configure_walking_route(other, 'Mjlab-Roulade-Flat-MicroDuck')
    assert repr(other) == before


def test_reset_reference_uses_fresh_pose_before_first_feedback():
    c = controller(yaw=1.2, y=2.)
    c.route_ready[:] = False
    c._update_command()
    torch.testing.assert_close(c.vel_command_b, c.nominal)
    torch.testing.assert_close(c.route_yaw, torch.tensor([1.2]))
    assert c.route_pos[0, 1] > 2.
