"""Probe the exact normalized hidden-KD curvature at detached loop entrances."""
import torch


def hidden_probe_loss(states, generator=None, signs=None):
    assert len(states) == 2
    values = [state.float() for state in states]
    if signs is None:
        signs = [torch.empty_like(value).bernoulli_(.5, generator=generator).mul_(2).sub_(1)
                 for value in values]
    assert len(signs) == len(values)
    result = values[0].new_zeros(())
    for value, sign in zip(values, signs):
        assert value.shape == sign.shape
        energy = value.detach().square().mean().clamp_min(1e-6)
        result = result + (value * sign).sum() / (2 * value.numel() * energy).sqrt()
    return result


class LoopLocalRisk:
    def __init__(self):
        self.active_phase = None
        self.prefixes = []
        self.forward_phase_calls = [0] * 4
        self.probe_phase_calls = [0] * 4

    def attach(self, teacher):
        def capture(module, args):
            if self.active_phase is None:
                assert len(args) == 2 and len(self.prefixes) < 4
                self.prefixes.append(tuple(value.detach() for value in args))
        return teacher.blocks[teacher.pre].register_forward_pre_hook(capture)

    def begin_batch(self):
        assert self.active_phase is None
        self.prefixes.clear()

    def score(self, teacher, gates, probes, seed):
        """Return sum(probes) of mean(phase) energies, without changing gates."""
        assert len(self.prefixes) == teacher.num_loops == 4 and probes >= 1
        assert gates and all(gate.ndim == 2 and gate.shape[0] == 4 for gate in gates.values())
        result = {name: torch.zeros_like(gate[0], dtype=torch.float32)
                  for name, gate in gates.items()}
        try:
            for phase, prefix in enumerate(self.prefixes):
                self.active_phase = phase
                assert all(not value.requires_grad for value in prefix)
                with torch.enable_grad():
                    states = prefix
                    for block in teacher.blocks[teacher.pre:teacher.pre + teacher.core]:
                        states = block(*states)
                    self.forward_phase_calls[phase] += 1
                    for probe in range(probes):
                        generator = torch.Generator(states[0].device).manual_seed(seed + phase * 100000 + probe * 1000)
                        loss = hidden_probe_loss(states, generator=generator)
                        gradients = torch.autograd.grad(loss, list(gates.values()),
                            retain_graph=probe < probes - 1)
                        for name, gradient in zip(gates, gradients):
                            assert torch.isfinite(gradient).all(), name
                            result[name].add_(gradient.detach().float().square().sum(0) / 4)
                        self.probe_phase_calls[phase] += 1
        finally:
            self.active_phase = None
            self.prefixes.clear()
        return result
