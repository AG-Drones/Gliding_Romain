from pathlib import Path
p = Path('CODE/EXPERIMENT/followLift/MPC/MPCJAX_online_2dof_50MultipleActions_gpt_3_gptref.py')
s = p.read_text()
start = s.index('            a_tmp = np.zeros(nmean_angle)')
end = s.index('            # LPF on theta_dot', start)
s = s[:start] + '''            # The recorder owns encoder reads while this run is active.
            angle_measurement_time, theta_w_curr = recorder.latest()
            angle_list.append(np.rad2deg(theta_w_curr))
            angle_time_list.append(angle_measurement_time)
            t_list.append(t_lift_sample)
            angle_mot_list.append(np.rad2deg(theta_m_curr))
            samples = recorder.snapshot()
            ts = samples['encoder_t'][-5:]
            ys = samples['encoder_theta'][-5:]
            theta_w_dot = float(np.polyfit(ts-ts[-1], ys, 1)[0]) if ts.size >= 2 else 0.0
            previous_angle_time = angle_measurement_time

''' + s[end:]
s = s.replace("                print('STOPPING',angle_list[-1])\n                break;", "                print('STOPPING',angle_list[-1])\n                run_completed = False\n                break")
start=s.index('            # Propagate the estimated physical fan state')
end=s.index('            U_delay_list.append(U_delay)',start)
s=s[:start]+'''            # Exact replay includes load-cell reads, solve time, pulses and idle time.
            U_delay = fan_state_at(time.perf_counter()-t0)
''' + s[end:]
s=s.replace('            # if remaining > 0:\n            #     time.sleep(remaining)', '            if remaining > 0:\n                time.sleep(remaining)')
s=s.replace("        #print('Tau used',tau_list)", '''        recorder.stop()
        save_twin_run(run_completed, 'completed' if run_completed else 'pitch limit stop')
        np.save(run_dir / 'angle_t.npy', np.asarray(angle_time_list))
        if not run_completed:
            stop_smoothfan(ser_fan, U_cmd_curr)
            stop_fan(ser_fan)
        #print('Tau used',tau_list)''')
s=s.replace('        print("--- %s seconds ---" % (tcurr))', '        print("--- %s seconds ---" % (tcurr))\n        if not run_completed:\n            break')
start=s.index('except KeyboardInterrupt:')
end=s.index('    u_list_list = np.array', start)
s=s[:start]+'''except KeyboardInterrupt:
    print("Interrupted by user (Ctrl+C). Saving acquired samples without fitting.")

except Exception as e:
    print(f"Experiment failed: {e}. Saving acquired samples without fitting.")
    raise

finally:
    # Stop the sampler before touching the shared encoder port or saving its log.
    try:
        if recorder is not None:
            recorder.stop()
    finally:
        if ser_fan is not None:
            try:
                stop_smoothfan(ser_fan, U_cmd_curr)
            finally:
                stop_fan(ser_fan)
                ser_fan.close()
        if ser_encoder is not None:
            ser_encoder.close()
        if lc_pool is not None:
            lc_pool.shutdown(wait=True)
        if not run_saved and recorder is not None:
            save_twin_run(False, 'interrupted or failed')

''' + s[end:]
p.write_text(s)
