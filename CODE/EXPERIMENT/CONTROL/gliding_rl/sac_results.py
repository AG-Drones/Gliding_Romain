"""SAC-specific action and optimizer logs on top of common experiment results."""

from dataclasses import dataclass, field

from .results import ExperimentResults, RunLog


@dataclass
class SACRunLog(RunLog):
    desired_pitch: list = field(default_factory=list)  # degrees
    pulse_counts: list = field(default_factory=list)   # signed, sequential pulses


class SACResults(ExperimentResults):
    def new_run(self):
        run = SACRunLog()
        self.episodes[-1].append(run)
        return run

    def arrays(self, agent):
        arrays = super().arrays(agent)
        arrays["saccontrol"] = arrays.pop("dqncontrol")
        episodes = [runs for runs in self.episodes if runs]
        arrays["continuous_action"] = [runs[0].actions for runs in episodes]
        arrays["desired_pitch"] = [runs[0].desired_pitch for runs in episodes]
        arrays["pulse_count"] = [runs[0].pulse_counts for runs in episodes]
        arrays["actor_loss"] = agent.actor_losses
        arrays["alpha_loss"] = agent.alpha_losses
        arrays["alpha"] = agent.alpha_values
        return arrays
