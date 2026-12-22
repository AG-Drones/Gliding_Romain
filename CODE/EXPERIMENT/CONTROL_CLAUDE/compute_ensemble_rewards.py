"""Offline computation of the reward for the first 1, 2, ..., N bench episodes."""
from pathlib import Path
import numpy as np


def latest_recording():
    here = Path(__file__).resolve().parent
    files = [path for folder in ('data', 'output_data')
             for path in (here / folder).glob('repeat_policy_exp_*.npz')]
    if not files:
        raise FileNotFoundError('Put a repeat_policy_exp_*.npz file in data or output_data.')
    return max(files, key=lambda path: path.name)


def compute_ensemble_rewards(recording):
    """Row n-1 pools all fresh lift readings from episodes 1 through n in each time window."""
    with np.load(recording, allow_pickle=False) as data:
        time, reference = data['time'], data['reference']
        times, ticks = data['episode_times'], data['episode_lift_ticks']
        lift = data['episodes'][:, :, 0]
        window_time, width = data['window_time'], float(data['cost_bin'])
        actuation = data['actuation_cost']
        single_rewards = data['instantaneous_reward']

    sizes = np.arange(1, len(lift) + 1)
    counts = np.zeros_like(actuation, dtype=int)
    lift_sums = np.zeros_like(actuation)
    ref_sums = np.zeros_like(actuation)
    for i in range(len(lift)):
        fresh = ticks[i] == np.arange(len(time))
        t = times[i, fresh]
        windows = np.floor(t / width).astype(int)
        counts[i] = np.bincount(windows, minlength=len(window_time))
        lift_sums[i] = np.bincount(windows, weights=lift[i, fresh], minlength=len(window_time))
        ref_sums[i] = np.bincount(windows, weights=np.interp(t, time, reference),
                                  minlength=len(window_time))

    # Use the actual timestamps. A held reading contributes only once.
    counts = counts.cumsum(axis=0)
    used = counts > 0
    mean_lift = np.divide(lift_sums.cumsum(axis=0), counts,
                          out=np.full_like(lift_sums, np.nan), where=used)
    mean_reference = np.divide(ref_sums.cumsum(axis=0), counts,
                               out=np.full_like(ref_sums, np.nan), where=used)
    # Square AFTER pooling. As in trial_cost, actuation is averaged across episodes.
    tracking = np.where(used, (mean_lift - mean_reference)**2, 0.) / used.sum(axis=1, keepdims=True)
    mean_actuation = actuation.cumsum(axis=0) / sizes[:, None]
    reward = -(tracking + mean_actuation)
    return dict(sizes=sizes, window_time=window_time, cost_bin=width, counts=counts,
                mean_lift=mean_lift, mean_reference=mean_reference,
                instantaneous_reward=reward, returns=reward.sum(axis=1),
                episode_returns=single_rewards.sum(axis=1), tracking_cost=tracking,
                actuation_cost=mean_actuation)


# %% Optional standalone export. The plot script can also compute everything in memory.
if __name__ == '__main__':
    recording = latest_recording()
    result = compute_ensemble_rewards(recording)
    output = recording.with_name('ensemble_rewards_' + recording.stem + '.npz')
    np.savez_compressed(output, **result)
    print(f'Saved {output}')
    for size, total in zip(result['sizes'], result['returns']):
        print(f'N = {size:2d}   return = {total:.3f}')
