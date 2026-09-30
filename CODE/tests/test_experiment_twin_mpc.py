"""Exercise the actual experiment's JAX functions without executing hardware I/O."""

import ast
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jaxopt import LBFGS, LBFGSB
import numpy as np
import pytest


EXPERIMENT = (Path(__file__).resolve().parents[1] / "EXPERIMENT" / "followLift" /
              "MPC" / "MPCJAX_online_2dof_50MultipleActions_gpt_3_gptref.py")


@pytest.fixture(scope="module")
def mpc_functions():
    """Compile selected definitions only, never the bench launcher's top level."""
    names = {"fast_interp_jax", "predict_dynamics", "update_fan_delay_jax",
             "unpack_controls", "cost_aero_jax", "mpc_cost_jax",
             "LBFGS_solve", "LBFGSB_solve"}
    tree = ast.parse(EXPERIMENT.read_text(encoding="utf-8"))
    definitions = [node for node in tree.body
                   if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in definitions} == names
    namespace = dict(
        np=np, jax=jax, jnp=jnp,
        mpc_config=SimpleNamespace(model_dt=.005, ncontrol_horizon=16,
                                   ncontrol_tick_horizon=4, w_alpha=.1, w_U=.01,
                                   w_smooth_step=.001, w_smooth_duty=.001),
        control_stride=4, fan_delay_steps=1, tau_real_jnp=jnp.array(1.6),
        delta_theta_j=jnp.array(np.deg2rad(.1125)),
        alpha_min=np.deg2rad(-15), alpha_max=np.deg2rad(15),
        fan_min=30., fan_max=50., lift_error_scaling=30.,
        L_ref_jax=lambda t: 48. + .1*t,
    )
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(EXPERIMENT), "exec"),
         namespace)
    namespace["mpc_cost_jit"] = jax.jit(namespace["mpc_cost_jax"])
    namespace["lbfgs_solver"] = LBFGS(fun=namespace["mpc_cost_jit"], maxiter=8,
                                       tol=1e-5, jit=True)
    namespace["lbfgsb_solver"] = LBFGSB(fun=namespace["mpc_cost_jit"], maxiter=8,
                                         tol=1e-5, jit=True)
    return namespace


def model_array():
    return jnp.array([42., 22., -7., 12., 4., 1.5,
                      109.44**2, 2*.029*109.44, 109.44**2, -5.12, .02])


def cost_inputs():
    return (jnp.array([.6, 42., -.4, 39., .8, 43., -.2, 41.]),
            jnp.array([.04, .2, .02]), jnp.array(0.), jnp.array(40.),
            jnp.array([40.]), jnp.array(40.), jnp.array(0.), jnp.array(0.))


def test_jitted_polar_consumes_new_coefficients_on_second_call(mpc_functions):
    evaluate = jax.jit(mpc_functions["fast_interp_jax"])
    old = model_array()
    new = old.at[:6].set(jnp.array([39., 31., -4., 15., 7., 2.]))
    theta, duty = .09, 44.
    x, z = theta/np.deg2rad(15), (duty-40.)/10.
    features = np.array([1., x, x*x, z, x*z, z*z])
    for model in (old, new):
        np.testing.assert_allclose(evaluate(duty, theta, model),
                                   features @ np.asarray(model[:6]), rtol=2e-6)
    assert not np.isclose(evaluate(duty, theta, old), evaluate(duty, theta, new))


def test_jitted_wing_consumes_all_physical_coefficients_and_trim(mpc_functions):
    step = jax.jit(mpc_functions["predict_dynamics"])
    base = model_array()
    state = jnp.array([.04, .2, .02])
    baseline = np.asarray(step(state, .8, base))
    # Change each physical parameter and trim separately after the initial JIT.
    for index, increment in [(6, 900.), (7, 3.), (8, -1800.), (9, 5.), (10, .015)]:
        model = base.at[index].add(increment)
        actual = step(state, .8, model)
        a0, a1, b0, b1 = np.asarray(model[6:10], dtype=float)
        dt = mpc_functions["mpc_config"].model_dt
        theta, rate, motor = np.asarray(state, dtype=float)
        next_motor = motor + .8*float(mpc_functions["delta_theta_j"])
        acceleration = (-a1*rate-a0*(theta-float(model[10]))
                        +b0*next_motor+b1*(next_motor-motor)/dt)
        next_rate = rate+acceleration*dt
        expected = [theta+next_rate*dt, next_rate, next_motor]
        np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=2e-7)
        assert not np.allclose(actual[:2], baseline[:2]), index


def test_jitted_cost_and_gradient_refresh_polar_wing_and_trim(mpc_functions):
    cost_and_gradient = jax.jit(jax.value_and_grad(mpc_functions["mpc_cost_jax"]))
    inputs, base = cost_inputs(), model_array()
    old_value, old_gradient = cost_and_gradient(*inputs, base)
    updates = [base.at[1].add(12.), base.at[8].multiply(.8), base.at[10].add(.025)]
    for updated in updates:
        value, gradient = cost_and_gradient(*inputs, updated)
        assert np.isfinite(value) and np.all(np.isfinite(gradient))
        assert not np.isclose(value, old_value), (value, old_value)
        assert not np.allclose(gradient, old_gradient), (gradient, old_gradient)


def test_real_jitted_bound_solver_uses_latest_twin_parameters(mpc_functions):
    solve = jax.jit(mpc_functions["LBFGSB_solve"])
    inputs, base = cost_inputs(), model_array()
    lower = jnp.array([-2., 30.]*4)
    upper = jnp.array([2., 50.]*4)
    updated = base.at[0].add(8.).at[8].multiply(.85).at[10].add(.01)
    values = []
    for model in (base, updated):
        controls, iterations, value = solve(inputs[0], (lower, upper), *inputs[1:], model)
        assert np.all(np.isfinite(controls)) and np.isfinite(value)
        assert np.all(controls >= lower) and np.all(controls <= upper)
        assert int(iterations) > 0
        expected = mpc_functions["mpc_cost_jit"](controls, *inputs[1:], model)
        np.testing.assert_allclose(value, expected, rtol=3e-6, atol=1e-7)
        values.append(float(value))
    assert not np.isclose(*values)
