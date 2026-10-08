from pathlib import Path

p = Path('CODE/EXPERIMENT/followLift/MPC/MPCJAX_online_2dof_50MultipleActions_gpt_3_gptref.py')
s = p.read_text()
start = s.index('def fast_interp_jax(')
end = s.index('def update_fan_delay_jax(', start)
s = s[:start] + '''def fast_interp_jax(U, theta, model):
    """Local empirical lift polar, in the calibration's gram-force units."""
    x = jnp.clip(theta, alpha_min, alpha_max) / np.deg2rad(15.0)
    z = (jnp.clip(U, fan_min, fan_max) - 40.0) / 10.0
    return jnp.dot(jnp.array([1.0, x, x*x, z, x*z, z*z]), model[:6])


def predict_dynamics(state, motor_step, model):
    theta_w, theta_w_dot, theta_m = state
    a0, a1, b0, b1 = model[6:10]
    theta_trim = model[10]
    dt = mpc_config.model_dt
    theta_m_next = theta_m + motor_step * delta_theta_j
    theta_m_dot = (theta_m_next - theta_m) / dt
    theta_w_ddot = (-a1*theta_w_dot - a0*(theta_w-theta_trim)
                    + b1*theta_m_dot + b0*theta_m_next)
    theta_w_dot_next = theta_w_dot + theta_w_ddot * dt
    theta_w_next = theta_w + theta_w_dot_next * dt
    return jnp.array([theta_w_next, theta_w_dot_next, theta_m_next])


''' + s[end:]
s = s.replace('    d_hat\n):', '    d_hat,\n    model\n):')
s = s.replace('            motor_step\n        )', '            motor_step,\n            model\n        )')
s = s.replace('            theta_w_next\n        )', '            theta_w_next,\n            model\n        )')
s = s.replace('motor_cmd0,d_hat):', 'motor_cmd0,d_hat,model):')
s = s.replace('        d_hat=d_hat,\n', '        d_hat=d_hat,\n        model=model,\n')
s = s.replace('        d_hat_warm\n', '        d_hat_warm,\n        model_j\n')
s = s.replace('                        d_hat\n', '                        d_hat,\n                        model_j\n')
s = s.replace('                        d_hat,\n                        )', '                        d_hat,\n                        model_j,\n                        )')
s = s.replace('fast_interp_jax(U_delay, theta_w_curr)', 'fast_interp_jax(U_delay, theta_w_curr, model_j)')
# Angle constraint penalty stays smooth enough for the existing solver.
s = s.replace('    return c1 + c2 + c3', '''    angle_violation = jnp.maximum(jnp.abs(alpha) - alpha_max, 0.0)
    return c1 + c2 + c3 + 1e4 * angle_violation**2''')
p.write_text(s)
