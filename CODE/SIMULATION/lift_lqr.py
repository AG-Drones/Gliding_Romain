"""Small adapter around the force-PI/mechanical-LQR in run_gust_rejection.

MPC and the virtual drone use newtons. The reused force controller uses gram-force.
The state is [wing angle, wing angular rate, motor angle]; pulses are integers.
"""
import jax
import numpy as np
from run_gust_rejection import (
    CascadedForceController, design_inner_lqr, wing_step, MOTOR_ANGLE_LIMIT_RAD,
)
from gliding_mpc_lib.aerodynamics import GRAM_FORCE_TO_NEWTON


# Nonzero pulse effort avoids an aggressive deadbeat gain with integer pulses.
PULSE_EFFORT_WEIGHT = 0.25


class LQRForceTracker:
    def __init__(self, mpc, initial_lift_n):
        self.mpc = mpc
        self.dt = mpc.simulation.model_dt_s
        polar = mpc.aerodynamics
        duty = np.asarray(polar.duty_grid)
        angles = np.asarray(polar.alpha_grid_rad)
        lift_g = np.asarray(polar.lift_table_n)/GRAM_FORCE_TO_NEWTON
        gain, scales, trim, self.poles = design_inner_lqr(
            duty, angles, lift_g, control_steps=1,
            design_lift_g=float(initial_lift_n)/GRAM_FORCE_TO_NEWTON,
            design_fan_duty=mpc.fixed_fan_duty_percent, dt=self.dt, r_pulses=PULSE_EFFORT_WEIGHT)
        self.controller = CascadedForceController(
            gain, scales, duty, angles, lift_g, trim,
            nominal_fan_duty=mpc.fixed_fan_duty_percent,
            control_interval_s=self.dt, max_pulses_per_decision=1)
        # Start mechanically trimmed, rather than introducing a release transient.
        self.wing_state = np.array([trim,0.,trim])
        self.controller.motor_angle_estimate = trim
        self._forces_jit = jax.jit(self._forces)

    def _forces(self, angle, wind):
        speed, _, _ = self.mpc.relative_flow(wind)
        return self.mpc.aerodynamics.forces_in_wind(self.mpc.fixed_fan_duty_percent, angle, wind[0],self.mpc.fan.parameters)

    def step(self, state, reference_n, wind,std=20):
        # Feedback is the actual polar force, not the requested MPC lift.
        measured_lift, _ = self._forces_jit(self.wing_state[0],wind)
        measured_lift    = measured_lift + np.random.normal(0.0, std)/GRAM_FORCE_TO_NEWTON
        
        command = self.controller.command(
            float(measured_lift)/GRAM_FORCE_TO_NEWTON,
            self.wing_state[0],self.wing_state[1],
            float(reference_n)/GRAM_FORCE_TO_NEWTON)
        
        pulse, raw, trim, nominal_trim, error, saturated = command
        self.wing_state = wing_step(self.wing_state,pulse,dt=self.dt)
        lift, drag = self._forces_jit(self.wing_state[0],wind)
        drag = 0
        
        next_state = self.mpc.drone.step(state,lift,drag,wind,self.mpc.fan_speed)
        
        #speed, _, _ = self.mpc.relative_flow(wind)
        # effective_duty = self.mpc.aerodynamics.equivalent_fan_duty(
        #     self.mpc.fixed_fan_duty_percent,self.mpc.fan_speed,speed,self.mpc.fan.parameters)
        effective_duty =0
        diagnostics = dict(effective_polar_duty=float(effective_duty),motor_angle=float(self.wing_state[2]),wing_rate=float(self.wing_state[1]),
                           pulse=pulse,trim_angle=trim,lqr_saturated=bool(saturated))
        return next_state,lift,drag,self.wing_state[0],diagnostics
