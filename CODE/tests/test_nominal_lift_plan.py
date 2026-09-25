"""Full-course planner feasibility and saved-reference contracts."""
import jax.numpy as jnp
import numpy as np
from gliding_mpc_lib import (AerodynamicModel, DroneDynamics, DroneParameters,
    FanArrayDynamics, FanParameters, SimulationParameters, ObstacleCourse)
from gliding_mpc_lib.mpc_lift import GlidingLiftMPC
from nominal_lift_plan import plan_full_course


def controller(finish):
    sim = SimulationParameters(control_interval_s=.05, horizon_s=.2)
    course = ObstacleCourse(obstacles=(), reference_points=((0., 0.), (finish, 0.)))
    return GlidingLiftMPC(DroneDynamics(DroneParameters(), sim),
        FanArrayDynamics(FanParameters(), sim), AerodynamicModel.synthetic(), sim,
        course=course)


def test_short_course_reaches_finish_and_saves_complete_reference():
    from io import BytesIO
    c = controller(.5)
    plan = plan_full_course(c, jnp.array([0., 10., 6., 0.]),
                           jnp.array([.5, 10., 0., 0.]), (.2,), verbose=False)
    assert plan.feasible
    assert plan.states[-1, 0] >= .5
    assert np.min(plan.states[:, 2]) > 0.
    assert len(plan.time_s) == len(plan.states) == len(plan.lift_n)+1
    forces = np.array([c.aerodynamics.forces(35., angle) for angle in plan.alpha_rad])
    np.testing.assert_allclose(forces[:, 0], plan.lift_n, atol=1e-6)
    np.testing.assert_allclose(forces[:, 1], plan.drag_n, atol=1e-6)
    path = BytesIO()
    plan.save(path)
    path.seek(0)
    with np.load(path) as data:
        assert bool(data['feasible'])
        np.testing.assert_allclose(data['states'], plan.states)


def test_impossible_arrival_is_not_published_as_feasible():
    c = controller(100.)
    plan = plan_full_course(c, jnp.array([0., 10., 6., 0.]),
                           jnp.array([100., 10., 0., 0.]), (.2,), verbose=False)
    assert not plan.feasible
    assert plan.constraint_violation > 90.
