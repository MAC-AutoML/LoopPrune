"""Shared-core recovery in a neighborhood of each recurrent entrance state."""
import torch


class LoopStateSmoothing:
    def __init__(self, relative_rms=.02):
        assert relative_rms > 0
        self.relative_rms = relative_rms
        self.training_calls = 0
        self.validation_calls = 0

    def apply(self, prefix):
        # Native validation remains the unchanged, unperturbed joint objective.
        if not torch.is_grad_enabled():
            self.validation_calls += 1
            return prefix
        self.training_calls += 1
        result = []
        with torch.no_grad():
            for value in prefix:
                assert value.ndim == 3 and value.shape[0] % 2 == 0
                half = value.shape[0] // 2
                rms = value.float().square().mean((1, 2), keepdim=True).sqrt()
                scale = .5 * (rms[:half] + rms[half:])
                perturbation = torch.randn_like(value[:half].float()) * scale * self.relative_rms
                # Preserve CFG pairing: both branches receive the same draw.
                perturbation = torch.cat([perturbation, perturbation])
                result.append((value.float() + perturbation).to(value.dtype))
        return tuple(result)

    def report(self):
        return dict(loop_state_smoothing=True,
                    loop_state_smoothing_relative_rms=self.relative_rms,
                    loop_state_smoothing_training_calls_local=self.training_calls,
                    loop_state_smoothing_validation_calls_local=self.validation_calls,
                    loop_state_smoothing_validation_perturbed=False,
                    loop_state_smoothing_cfg_noise_shared=True,
                    loop_state_smoothing_added_parameters=0,
                    loop_state_smoothing_extra_model_forwards=0,
                    loop_state_smoothing_location='Detached student entrance states of the rotating shared-core intervention, phases1through4',
                    loop_state_smoothing_randomness='Existing batch(step) reseeding preserves common noise across both lookahead candidates')
