"""Per-run logs, repeated-run summaries, persistence and plotting."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

import numpy as np


@dataclass
class RunLog:
    times: list = field(default_factory=list)
    lift: list = field(default_factory=list)
    pitch: list = field(default_factory=list)  # degrees, as in the original logs
    observations: list = field(default_factory=list)
    costs: list = field(default_factory=list)
    control_times: list = field(default_factory=list)
    control_pitch: list = field(default_factory=list)
    controls: list = field(default_factory=list)  # direction, fan PWM
    actions: list = field(default_factory=list)
    fan_profile: tuple = ()  # Planned (episode time, PWM offset) schedule
    fan_gust_mode: str = ""
    cumulative_reward: float = 0.0
    aborted: bool = False


def mean_common_prefix(runs):
    runs = [np.asarray(run, dtype=float) for run in runs if len(run)]
    if not runs:
        return np.array([], dtype=float)
    length = min(len(run) for run in runs)
    return np.mean(np.stack([run[:length] for run in runs]), axis=0)


class ExperimentResults:
    def __init__(self):
        self.episodes = []  # list of repetitions for each episode
        self.agent_snapshots = []

    def new_episode(self):
        self.episodes.append([])

    def new_run(self):
        run = RunLog()
        self.episodes[-1].append(run)
        return run

    def arrays(self, agent):
        episodes = [runs for runs in self.episodes if runs]
        arrays = {}
        for prefix, attribute in (("aLC", "pitch"), ("tLC", "times"), ("LLC", "lift")):
            arrays[prefix] = [mean_common_prefix([getattr(run, attribute) for run in runs])
                              for runs in episodes]
        for prefix, attribute in (("acontrol", "control_pitch"), ("tcontrol", "control_times"),
                                  ("ucontrol", "controls"), ("observations", "observations")):
            arrays[prefix] = [getattr(runs[0], attribute) for runs in episodes]
        for index in range(4):
            arrays[f"rew{index + 1}"] = [
                mean_common_prefix([[cost[index] for cost in run.costs] for run in runs])
                for runs in episodes
            ]
        arrays.update(
            cumrew=[np.mean([run.cumulative_reward for run in runs]) for runs in episodes],
            q=agent.q_values, targetq=agent.target_values, loss_cost=agent.losses,
            dqncontrol=self.agent_snapshots,
        )
        return arrays

    def save(self, config, agent):
        folder = Path(config.output_folder)
        folder.mkdir(parents=True, exist_ok=True)
        for prefix, values in self.arrays(agent).items():
            np.save(folder / f"{prefix}_{config.test_name}.npy", np.array(values, dtype=object))
        metadata = asdict(config)
        metadata["observation_features"] = config.observations.feature_names
        metadata["observation_order"] = "newest_first"
        metadata["episode_fan_profiles"] = [
            {"episode_index": index, "mode": runs[0].fan_gust_mode,
             "profile": runs[0].fan_profile}
            for index, runs in enumerate(self.episodes) if runs
        ]
        (folder / f"config_{config.test_name}.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8",
        )

    def plot(self, agent, rig, reference_lift):
        import matplotlib.pyplot as plt

        arrays = self.arrays(agent)
        if rig.raw_samples and rig.filtered_samples:
            raw = np.vstack(rig.raw_samples)
            filtered = np.vstack(rig.filtered_samples)
            _, axes = plt.subplots(4, 2, figsize=(6, 10), constrained_layout=True)
            for index, axis in enumerate(axes.flat):
                axis.plot(raw[:, index], "o-k", label="raw")
                axis.plot(filtered[:, index], "o-b", label="filtered")
                axis.set(title=rig.labels[index], xlabel="Sample number", ylabel="Raw LC signal")
                axis.legend()
        plt.figure("Cumulative reward")
        plt.plot(arrays["cumrew"])
        plt.xlabel("Episode")
        plt.ylabel("Cumulative reward")
        plt.figure("Q values")
        plt.plot(agent.q_values, label="Q")
        plt.plot(agent.target_values, label="target Q")
        plt.legend()
        episodes = [runs for runs in self.episodes if runs]
        eligible = [i for i, runs in enumerate(episodes)
                    if runs[0].times and not any(run.aborted for run in runs)]
        if eligible:
            best = max(eligible, key=lambda i: arrays["cumrew"][i])
            times = arrays["tLC"][best]
            plt.figure("Lift tracking")
            plt.plot(times, reference_lift(np.asarray(times)), "--k", label="reference")
            plt.plot(times, arrays["LLC"][best], label="RL")
            plt.xlabel("Time (s)")
            plt.ylabel("Lift (g)")
            plt.legend()
            controls = np.asarray(arrays["ucontrol"][best])
            if len(controls):
                for name, values in (("Motor direction", controls[:, 0]),
                                     ("Fan PWM (%)", controls[:, 1]),
                                     ("Pitch (deg)", arrays["acontrol"][best])):
                    plt.figure(name)
                    plt.plot(arrays["tcontrol"][best], values)
                    plt.xlabel("Time (s)")
                    plt.ylabel(name)
        plt.show()
