"""Anneal final recovery while preserving the four joint-search rounds."""
import math


class CosineRecoverySchedule:
    def __init__(self, final_steps, minimum_factor=.1):
        assert isinstance(final_steps, int) and final_steps > 0
        assert 0 < minimum_factor <= 1
        self.final_steps = final_steps
        self.minimum_factor = minimum_factor
        self.observed = {}

    def factor(self, step):
        assert 1 <= step <= 32 + self.final_steps
        progress = max(0., (step - 32) / self.final_steps)
        factor = self.minimum_factor + (1 - self.minimum_factor) * (
            1 + math.cos(math.pi * progress)) / 2
        if step in {1, 10, 32, 33, 100, 192, 350, 32 + self.final_steps}:
            self.observed[str(step)] = factor
        return factor

    def report(self):
        return dict(recovery_learning_rate_schedule='cosine_after_joint_mask_search',
                    cosine_recovery_final_steps=self.final_steps,
                    cosine_recovery_minimum_factor=self.minimum_factor,
                    cosine_recovery_observed_factors=self.observed,
                    joint_mask_search_learning_rates_unchanged=True,
                    optimizer_role_lr_ratios_and_clip_limits_unchanged=True)
