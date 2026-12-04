"""Preserve text-to-image spatial relations at the same shared-core entrance."""
import hashlib
from pathlib import Path
import torch
from torch.nn import functional as F


def patch(source):
    replacements = {
        'counterfactual_target = suffix(self.teacher, core(self.teacher, prefix), n)':
            'teacher_core = core(self.teacher, prefix)\n'
            '            counterfactual_target = suffix(self.teacher, teacher_core, n)',
        'counterfactual = suffix(self.teacher, core(self.student, prefix), n)':
            'student_core = core(self.student, prefix)\n'
            '        counterfactual = suffix(self.teacher, student_core, n)\n'
            '        relation = LOOP_RELATION_DISTANCE(student_core, teacher_core, n, mask)',
        'return full + self.beta * intervention':
            'return full + self.beta * intervention + relation',
    }
    for before, after in replacements.items():
        assert source.count(before) == 1, before
        source = source.replace(before, after)
    return source


class LoopRelationMatching:
    def __init__(self, weight=.01):
        assert weight > 0
        self.weight = weight
        self.training_phases = [0] * 4
        self.validation_phases = [0] * 4
        self.first_training_values = {}

    def loss(self, student, teacher, phase, mask):
        assert 1 <= phase <= 4 and len(student) == len(teacher) == 2
        batch = len(mask)
        assert all(a.shape == b.shape and a.ndim == 3 and len(a) == 2 * batch
                   for a, b in zip(student, teacher))
        assert student[1].shape[1] == mask.shape[1]
        training = torch.is_grad_enabled()
        counts = self.training_phases if training else self.validation_phases
        counts[phase - 1] += 1
        # Conditional tokens supervise spatial binding; pixel/CFG distillation
        # continues to supervise both classifier-free guidance branches.
        with torch.autocast(student[0].device.type, enabled=False):
            def affinity(state, detach=False):
                image, text = state
                image, text = image[:batch], text[:batch]
                if detach:
                    image, text = image.detach(), text.detach()
                image = F.normalize(image.float(), dim=-1, eps=1e-6)
                text = F.normalize(text.float(), dim=-1, eps=1e-6)
                value = image @ text.transpose(1, 2)
                return value - value.mean(dim=1, keepdim=True)
            actual, target = affinity(student), affinity(teacher, detach=True)
            valid = mask.detach().float()[:, None, :]
            count = (valid.sum(dim=(1, 2)) * actual.shape[1]).clamp_min(1)
            error = ((actual - target).square() * valid).sum(dim=(1, 2)) / count
            energy = (target.square() * valid).sum(dim=(1, 2)) / count
            value = (error / energy.clamp_min(1e-4)).mean()
        if training and str(phase) not in self.first_training_values:
            self.first_training_values[str(phase)] = float(value.detach())
        return self.weight * value

    def report(self):
        return dict(loop_relation_matching=True,
                    loop_relation_matching_weight=self.weight,
                    loop_relation_training_phase_calls_local=self.training_phases,
                    loop_relation_validation_phase_calls_local=self.validation_phases,
                    loop_relation_first_training_unweighted_values=self.first_training_values,
                    loop_relation_matching_extra_model_forwards=0,
                    loop_relation_matching_added_parameters=0,
                    loop_relation_helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    loop_relation_target='Conditional valid-token cosine image/text affinity, centered over image patches, at the same detached student entrance; rotating phases1through4',
                    loop_relation_validation='Relation loss also participates in reserved-COCO joint mask selection')
