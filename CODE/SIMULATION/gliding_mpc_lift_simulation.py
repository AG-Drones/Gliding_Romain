"""Closed-loop simulation for lift-input MPC; importable without running a case."""
from pathlib import Path
import time
import jax
import jax.numpy as jnp
import numpy as np
from gliding_mpc_lib import (AerodynamicModel, DroneDynamics, DroneParameters,
    FanArrayDynamics, FanParameters, SimulationParameters, TargetState, ObstacleCourse)
from gliding_mpc_lib.mpc_lift import GlidingLiftMPC, LiftMPCParameters
from gliding_mpc_simulation import wind_field, course_wind_field, plot_history


def run_simulation(repository, use_synthetic_polar=False, *, scenario='obstacles',
                   course=None, fixed_fan_duty_percent=35., simulation=None,
                   parameters=None, verbose=False, inner_loop="ideal"):
    
    if inner_loop not in ('ideal', 'lqr'):
        raise ValueError('inner_loop must be ideal or lqr')
    if scenario not in ('landing', 'obstacles'):
        raise ValueError('scenario must be landing or obstacles')
    if scenario == 'landing' and course is not None:
        raise ValueError('A course is only valid for the obstacle scenario')
    
    # Env init
    course     = (course or ObstacleCourse()) if scenario == 'obstacles' else None
    simulation = simulation or SimulationParameters()
    drone      = DroneDynamics(DroneParameters(), simulation)   # mass and gravity
    fan        = FanArrayDynamics(FanParameters(), simulation)  # not doing much, just env for the fan functions
    polar      = AerodynamicModel.from_repository(repository)   # load polar data: duty_grid, alpha_grid, lift_table_n, drag_table_n
    # Lqr import
    if inner_loop == 'lqr': # if we use LQR as the inner loop control
        from lift_lqr import LQRForceTracker , MOTOR_ANGLE_LIMIT_RAD
    maximum_alpha = MOTOR_ANGLE_LIMIT_RAD if inner_loop == 'lqr' else np.deg2rad(15.)
    
    # MPC import
    controller = GlidingLiftMPC(drone, fan, polar, simulation, course=course,
                               maximum_alpha_rad=maximum_alpha,
                               parameters=parameters, fixed_fan_duty_percent=fixed_fan_duty_percent)
    
    # Ref traj.
    target = (TargetState(x_m=15., height_m=7.) if course is None else
              TargetState(x_m=course.finish_x_m, height_m=course.initial_height_m+course.reference_points[-1][1],
                          horizontal_speed_m_s=course.initial_speed_m_s, vertical_speed_m_s=0.))
    target_state = jnp.asarray(target.as_tuple(), dtype=jnp.float32)
    state        = drone.initial_state(course.reference_points[0][0], course.initial_height_m, course.initial_speed_m_s)
    
    # Wind
    environment = jax.jit(wind_field if course is None else
        lambda s, t: course_wind_field(s, t, course.initial_height_m))
    
    guess         = controller.initial_guess() # Initial guess of x lifts for MPC
    reference     = guess[0]
    previous_lift = reference
    tracker       = LQRForceTracker(controller,reference) if inner_loop == "lqr" else None
    history = {key: [] for key in ('time', 'state', 'alpha', 'fan_duty', 'lift', 'drag',
        'wind', 'gamma', 'implied_pitch', 'reference_height', 'mpc_cost', 'mpc_solve_time_s',
        'lift_reference_n', 'drag_reference_n', 'mpc_time', 'mpc_iterations', 'mpc_error',
        'mpc_failed_linesearch', 'mpc_converged', 'lift_plan_n', 'drag_plan_n','effective_polar_duty')}
    history.update(scenario=scenario, course=course, outcome='time_limit',
                   force_units='N', inner_loop=inner_loop,
                   planning_interval_s=controller.action_stride*simulation.model_dt_s)
    if tracker is not None:
        for key in ('motor_angle','wing_rate','pulse','trim_angle','lqr_saturated'):
            history[key] = []
            
    advance = jax.jit(controller.advance_model)
    start   = time.perf_counter()
    for k in range(round(simulation.final_time_s/simulation.model_dt_s)):
        t = k*simulation.model_dt_s
        wind_estimate = environment(state, t) # input wind
        actual_wind = wind_estimate
        if k % simulation.control_stride == 0:
            
            # MPC solve
            before = time.perf_counter()
            solution = controller.solve(guess, state, target_state, wind_estimate, previous_lift)
            solution.lift_references_n.block_until_ready()
            elapsed = time.perf_counter()-before
            
            # MPC bookeeping and solution shift
            if not (np.isfinite(solution.lift_references_n).all() and np.isfinite(solution.cost)):
                history['outcome'] = 'solver_failure'
                break
            if solution.constraint_violation > controller.parameters.constraint_tolerance:
                history['outcome'] = 'infeasible_plan'
                print(f'MPC returned an infeasible plan: residual={solution.constraint_violation:.3g}')
                break
            reference      = solution.lift_references_n[0]
            drag_reference = solution.drag_references_n[0]
            guess          = controller.shift_warm_start(solution.lift_references_n)
            for key, value in [('mpc_time', t), ('mpc_cost', float(solution.cost)),
                ('mpc_solve_time_s', elapsed), ('mpc_iterations', int(solution.iterations)),
                ('mpc_error', float(solution.error)), ('mpc_converged', solution.converged), ('mpc_failed_linesearch', bool(solution.failed_linesearch)),
                ('lift_plan_n', np.asarray(solution.lift_references_n)),
                ('drag_plan_n', np.asarray(solution.drag_references_n))]:
                history[key].append(value)
            if verbose:
                print(f't={t:.2f} s: lift={float(reference):.4f} N, MPC={elapsed:.3f} s, '
                      f'iterations={int(solution.iterations)}, constraint_violation={float(solution.error):.3g}, '
                      f'converged={solution.converged}, line_search_failed={bool(solution.failed_linesearch)}', flush=True)
        previous_state = state
        
        # LQR 
        if tracker is None:
            state, lift, drag, alpha = advance(state, reference, actual_wind)
        else:
            state, lift, drag, alpha, diagnostics = tracker.step(state,reference,actual_wind,std=0)
            for key,value in diagnostics.items():
                history[key].append(value)
        previous_lift = lift
        _, tangent, _ = controller.relative_flow(actual_wind)
        gamma = float(jnp.arctan2(tangent[1], tangent[0]))
        alpha = float(alpha)
        values = dict(time=t+simulation.model_dt_s, state=np.asarray(state), alpha=alpha,
            fan_duty=fixed_fan_duty_percent, lift=float(lift), drag=float(drag), wind=np.asarray(actual_wind),
            gamma=np.rad2deg(gamma), implied_pitch=np.rad2deg(alpha+gamma),
            reference_height=target.height_m if course is None else float(course.reference(state[0], state[2])[0]),
            lift_reference_n=float(reference), drag_reference_n=float(drag_reference))
        for key, value in values.items():
            history[key].append(value)
        if not np.isfinite(state).all():
            history['outcome'] = 'nonfinite_state'
            break
        outcome = None
        if course is None:
            if float(state[1]) <= target.height_m:
                outcome = 'target_height_reached'
        else:
            outcome = course.segment_outcome(previous_state, state)
            if (abs(alpha) > controller.maximum_alpha_rad+1e-4
                or abs(gamma) > course.maximum_flow_angle_rad+1e-4
                or abs(alpha+gamma) > course.maximum_pitch_rad+1e-4):
                outcome = outcome if outcome in ('collision', 'corridor_exit') else 'angle_limit'
            elif abs(float(state[3])) > course.maximum_vertical_speed_m_s+1e-4:
                outcome = outcome if outcome in ('collision', 'corridor_exit') else 'vertical_speed_limit'
        if outcome is not None:
            history['outcome'] = outcome
            break
    print(f"Lift MPC: {len(history['time'])} steps in {time.perf_counter()-start:.2f} s; "
          f"x={float(state[0]):.2f} m, h={float(state[1]):.2f} m; outcome={history['outcome']}.")
    if tracker is not None and history['lift']:
        error = np.asarray(history['lift'])-np.asarray(history['lift_reference_n'])
        history['lift_tracking_rmse_n'] = float(np.sqrt(np.mean(error**2)))
        print(f"LQR lift tracking RMSE: {history['lift_tracking_rmse_n']:.5f} N")
    return history, target, controller


def plot_lift_history(history, target, show=True):
    import matplotlib.pyplot as plt
    trajectory = plot_history(history, target, show=False)
    is_lqr = history.get('inner_loop') == 'lqr'
    trajectory.axes[1].lines[0].set_label('simulated wing angle' if is_lqr else 'equivalent AoA from polar (no actuator)')
    if is_lqr:
        trajectory.axes[1].plot(history['time'],np.rad2deg(history['motor_angle']),':',label='motor angle')
        trajectory.axes[1].plot(history['time'],np.rad2deg(history['trim_angle']),'--',label='LQR target angle')
    trajectory.axes[1].legend()
    forces, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
    for ax, name in zip(axes, ('lift', 'drag')):
        ax.step(history['time'], np.array(history[name+'_reference_n'])/(9.81e-3), where='post', label='MPC reference')
        ax.plot(history['time'], np.array(history[name])/(9.81e-3), label='polar force from simulated wing' if is_lqr else 'ideal inner-loop output')
        ax.set_ylabel(name.capitalize()+' (gram-force)')
        ax.grid(True)
        ax.legend()
    axes[-1].set_xlabel('Time (s)')
    forces.tight_layout()
    if show:
        plt.show()
    return trajectory, forces
