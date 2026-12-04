"""Recover the actual recurrent entrance trajectories, including upstream drift."""
from contextlib import contextmanager
import torch


def patch(source):
    replacements={
      '    prefix = None':'    prefix = None\n    prefix_live = None',
      '            prefix = img.detach(), txt.detach()':'            prefix = img.detach(), txt.detach()\n            prefix_live = img, txt',
      'return model.decode(img, txt), prefix':'return model.decode(img, txt), prefix, prefix_live',
      'manual, _ = rollout(':'manual, _, _ = rollout(',
      'prediction, prefix = rollout(self.student, xx, tt, mm, n)':'prediction, prefix, prefix_live = rollout(self.student, xx, tt, mm, n)',
      '        with torch.no_grad():\n            target = self.teacher(xx, tt, mm)':
        '        with torch.no_grad(), CAPTURE_TEACHER_PREFIX(n):\n            target = self.teacher(xx, tt, mm)',
      'return full + self.beta * intervention':'return full + self.beta * intervention + LOOP_PREFIX_DISTANCE(prefix_live,n)',
    }
    for before,after in replacements.items():
        assert source.count(before)==1,before
        source=source.replace(before,after)
    return source


class LoopPrefixMatching:
    def __init__(self,weight=.1):
        assert weight>0
        self.weight=weight;self.active=False;self.target=None;self.phase=None
        self.training_phases=[0]*4;self.validation_phases=[0]*4
        self.captures=0;self.teacher_visits=0;self.seen=0

    def attach_teacher(self,teacher):
        assert teacher.num_loops==4
        self.handle=teacher.blocks[teacher.pre].register_forward_pre_hook(self._record)

    def _record(self,module,args):
        if not self.active:return
        self.seen+=1;self.teacher_visits+=1
        if self.seen==self.phase:
            assert len(args)==2
            self.target=tuple(v.detach().clone() for v in args)

    @contextmanager
    def capture(self,phase):
        assert 1<=phase<=4 and not self.active
        self.active=True;self.phase=phase;self.target=None;self.seen=0
        try:
            yield
            assert self.seen==4 and self.target is not None
            self.captures+=1
        finally:self.active=False

    def loss(self,prefix_live,phase):
        assert phase==self.phase and self.target is not None and len(prefix_live)==2
        counts=self.training_phases if torch.is_grad_enabled() else self.validation_phases
        counts[phase-1]+=1
        terms=[(actual.float()-target.float()).square().mean()/target.float().square().mean().clamp_min(1e-6)
               for actual,target in zip(prefix_live,self.target)]
        return self.weight*sum(terms)/2

    def report(self):
        return dict(loop_prefix_matching=True,loop_prefix_matching_weight=self.weight,
          loop_prefix_training_phase_calls_local=self.training_phases,
          loop_prefix_validation_phase_calls_local=self.validation_phases,
          loop_prefix_teacher_capture_calls_local=self.captures,
          loop_prefix_teacher_hook_visits_local=self.teacher_visits,
          loop_prefix_extra_model_forwards=0,loop_prefix_added_parameters=0,
          loop_prefix_target='Teacher entrance on its original full trajectory at the same native image, text and loop visit',
          loop_prefix_student_gradients='Live student entrance; gradients reach upstream single-use layers and prior shared-core visits',
          counterfactual_operator_prefix_still_detached=True)
