"""Software-only regression checks: never import the hardware runner.

DQN_gliding opens serial ports at module scope. Compile its configuration,
helpers, replay buffer and decision bookkeeping from the AST so these exact
paths can be checked with NumPy alone, without torch or rig drivers.
"""

import ast
import copy
from pathlib import Path
import unittest

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "gliding_rl" / "DQN_gliding.py"
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))


def assigned_names(node):
    if not isinstance(node, ast.Assign):
        return set()
    return {n.id for target in node.targets for n in ast.walk(target)
            if isinstance(n, ast.Name)}


def load_logic(mode=None):
    selected = []
    started = False
    for original in TREE.body:
        node = copy.deepcopy(original)
        if "U_min" in assigned_names(node):
            started = True
        if isinstance(node, ast.ClassDef) and node.name == "QNetwork":
            break
        if not started or "DEVICE" in assigned_names(node):
            continue
        if mode is not None and "NB_CONTROL_ACTIONS" in assigned_names(node):
            node.value = ast.Constant(mode)
        selected.append(node)
    scope = {"np": np}
    code = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    exec(compile(code, str(SOURCE), "exec"), scope)
    return scope


def decision_bookkeeping():
    """Actual reward/replay/update path, including the pitch-limit break."""
    measurement = next(
        node for node in ast.walk(TREE)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "tcurr >= next_measurement_time"
    )
    start = next(i for i, node in enumerate(measurement.body)
                 if "s_value" in assigned_names(node))
    end = next(i for i in range(start, len(measurement.body))
               if "tcurr_prev" in assigned_names(measurement.body[i]))
    loop = ast.For(
        target=ast.Name(id="_decision", ctx=ast.Store()),
        iter=ast.Tuple(elts=[ast.Constant(0)], ctx=ast.Load()),
        body=copy.deepcopy(measurement.body[start:end + 1]),
        orelse=[],
    )
    code = ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[]))
    return compile(code, str(SOURCE), "exec")


class PitchControlTests(unittest.TestCase):
    def test_default_actions_cannot_change_fan_duty(self):
        logic = load_logic()
        self.assertEqual(logic["NB_CONTROL_ACTIONS"], 1)
        self.assertEqual(len(logic["ACTION_TABLE"]), 7)
        for duty in (40, 45, 50):
            for index, action in enumerate(logic["ACTION_TABLE"]):
                self.assertEqual(logic["decode_action"](index, duty), (*action, duty))

    def test_joint_control_can_be_restored(self):
        logic = load_logic(2)
        self.assertEqual(len(logic["ACTION_TABLE"]), 35)
        duties = {logic["decode_action"](i, 45)[2] for i in range(35)}
        self.assertEqual(duties, {40, 42, 44, 46, 48})

    def test_disturbance_boundaries_and_episode_reset(self):
        duty = load_logic()["prescribed_fan_duty"]
        times = [0, 2.999, 3, 5.999, 6, 8.999, 9, 11.999, 12, 15, 0]
        self.assertEqual([duty(t) for t in times],
                         [40, 40, 45, 45, 40, 40, 50, 50, 40, 40, 40])

    def test_fan_profile_is_bounded_and_can_be_constant(self):
        logic = load_logic()
        logic["FAN_DISTURBANCE_PROFILE"] = ((0, -100), (1, 100))
        self.assertEqual(logic["prescribed_fan_duty"](0), 40)
        self.assertEqual(logic["prescribed_fan_duty"](1), 50)
        logic["FAN_DISTURBANCE_PROFILE"] = ((0, 0),)
        self.assertEqual(logic["prescribed_fan_duty"](9), 40)

    def test_observation_keeps_applied_fan_command(self):
        logic = load_logic()
        obs = logic["make_dqn_obs"](12, 10, 45, 0, 0)
        raw = logic["unscale_obs"](obs, logic["OBS_MIN"], logic["OBS_MAX"])
        np.testing.assert_allclose(raw, [2, 45, 0, 0], atol=1e-6)

    def test_action_costs_are_symmetric_and_ignore_external_fan_changes(self):
        for mode in (1, 2):
            logic = load_logic(mode)
            cost = logic["action_change_costs"]
            self.assertEqual(cost(0, 0), (0, 0))
            self.assertEqual(cost(2, 10), cost(-2, -10))
            self.assertEqual(cost(0, 10)[1], 0 if mode == 1 else logic["DDPG_W_DU"])

    def test_replay_and_reward_alignment_in_both_modes(self):
        code = decision_bookkeeping()
        for mode in (1, 2):
            with self.subTest(mode=mode):
                logic = load_logic(mode)
                replay = logic["ReplayBuffer"](4, 1, 10)
                logic.update(
                    dqn_replay=replay, dqn_step=0, kk=0, tcurr=0,
                    theta_w_curr=0, theta_soft=np.deg2rad(12), theta_max=np.deg2rad(15),
                    L_meas_k=10, L_ref_k=10, scale_rew_error=40, Lmin=-100, Lmax=250,
                    ABORT_IF_OOB=True, episode_aborted=False, cum_rew=0, reward_prev=0,
                    obs_ddpg_prev=np.zeros(4), action_idx_prev=0,
                    delta_s_prev=0, delta_U_prev=0, s_value_prev=0,
                    U_step_ref_prev=40, U_step_ref=40,
                )
                for key in ("rew_1", "rew_2", "rew_3", "rew_4", "angle_list", "t_list", "L_list"):
                    logic[key] = []
                # First command is +5 pulses (and 40% PWM in joint mode).
                first = logic["ACTION_TABLE"].index((1, 5) if mode == 1 else (1, 5, 40))
                hold = logic["ACTION_TABLE"].index((0, 0) if mode == 1 else (0, 0, 40))
                logic.update(action_idx=first, obs_ddpg=np.array([.5, 0, .5, .5]))
                exec(code, logic)
                self.assertEqual(replay.size, 0)
                self.assertEqual(logic["delta_s_prev"], 1)

                # An external fan step must not change reward for the first action.
                logic.update(action_idx=hold, U_step_ref=45,
                             obs_ddpg=np.array([.5, .5, .5, .5]))
                exec(code, logic)
                self.assertEqual(replay.size, 1)
                self.assertEqual(int(replay.act[0, 0]), first)
                self.assertAlmostEqual(float(replay.rew[0, 0]), -logic["DDPG_W_DS"] / 4)
                self.assertEqual(logic["rew_3"][-1], 0)
                self.assertEqual(logic["U_step_ref"], 45 if mode == 1 else 40)

                # Stop at the CURRENT angle limit and store a terminal transition.
                logic.update(theta_w_curr=np.deg2rad(16),
                             obs_ddpg=np.array([.5, .5, 1.1, .5]))
                exec(code, logic)
                self.assertEqual(replay.size, 2)
                self.assertEqual(float(replay.done[1, 0]), 1)
                self.assertTrue(logic["episode_aborted"])

    def test_terminal_target_has_no_future_value(self):
        target = next(node for node in ast.walk(TREE)
                      if "target" in assigned_names(node))
        expression = compile(ast.Expression(target.value), str(SOURCE), "eval")
        result = eval(expression, dict(
            rew=np.array([[-1.], [-1.]]), done=np.array([[1.], [0.]]),
            DQN_GAMMA=.99, next_q_max=np.array([[100.], [100.]]),
        ))
        np.testing.assert_allclose(result, [[-1.], [98.]])


if __name__ == "__main__":
    unittest.main()
