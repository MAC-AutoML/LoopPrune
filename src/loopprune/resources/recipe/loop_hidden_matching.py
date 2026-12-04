"""Match shared-core geometry using the intervention's existing forwards."""
import torch


def patch(source):
    replacements = {
        'counterfactual_target = suffix(self.teacher, core(self.teacher, prefix), n)':
            'teacher_core = core(self.teacher, prefix)\n'
            '            counterfactual_target = suffix(self.teacher, teacher_core, n)',
        'counterfactual = suffix(self.teacher, core(self.student, prefix), n)':
            'student_core = core(self.student, prefix)\n'
            '        counterfactual = suffix(self.teacher, student_core, n)\n'
            '        hidden = LOOP_HIDDEN_DISTANCE(student_core, teacher_core, n)',
        'return full + self.beta * intervention':
            'return full + self.beta * intervention + hidden',
    }
    for before, after in replacements.items():
        assert source.count(before) == 1, before
        source = source.replace(before, after)
    return source


class LoopHiddenMatching:
    def __init__(self, weight=.25):
        assert weight > 0
        self.weight = weight
        self.training_phases = [0] * 4
        self.validation_phases = [0] * 4

    def loss(self, student, teacher, phase):
        assert 1 <= phase <= 4 and len(student) == len(teacher) == 2
        counts = self.training_phases if torch.is_grad_enabled() else self.validation_phases
        counts[phase - 1] += 1
        # Separate image/text normalization prevents token-count or scale bias.
        # Teacher values are constants; only the already-computed student core
        # receives gradients. Prefix detachment remains in the original engine.
        terms = []
        for actual, target in zip(student, teacher):
            target = target.detach().float()
            terms.append((actual.float() - target).square().mean() /
                         target.square().mean().clamp_min(1e-6))
        return self.weight * sum(terms) / len(terms)

    def report(self):
        return dict(loop_hidden_matching=True,
                    loop_hidden_matching_weight=self.weight,
                    loop_hidden_training_phase_calls_local=self.training_phases,
                    loop_hidden_validation_phase_calls_local=self.validation_phases,
                    loop_hidden_matching_extra_model_forwards=0,
                    loop_hidden_matching_added_parameters=0,
                    loop_hidden_matching_target='Frozen teacher core at the same detached student entrance; rotating phases1through4',
                    loop_hidden_matching_validation='Same hidden term participates in reserved-COCO joint mask selection')
