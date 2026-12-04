"""Fixed prospective shared-layer EMA bank; no optimizer or inference changes."""
import torch


class LoopEMABank:
    def __init__(self, repeat_counts, powers=(-1., -.5, 0., .5, 1.), base_alpha=.05):
        assert powers == (-1., -.5, 0., .5, 1.) and base_alpha == .05
        self.repeat_counts = repeat_counts
        self.powers = powers
        self.base_alpha = base_alpha
        self.calls = 0
        self.parameter_counts = None
        self.selection = None

    @torch.no_grad()
    def initialize(self, parameters):
        return [torch.stack([parameter.detach().clone() for _ in self.powers])
                for parameter in parameters]

    @torch.no_grad()
    def update(self, averages, parameters):
        assert len(averages) == len(parameters)
        counts = {}
        for average, parameter in zip(averages, parameters):
            repeat = self.repeat_counts[id(parameter)]
            assert repeat in [1, 4]
            assert average.shape == (len(self.powers), *parameter.shape)
            for index, power in enumerate(self.powers):
                average[index].lerp_(parameter, self.base_alpha/repeat**power)
            counts[repeat] = counts.get(repeat, 0) + parameter.numel()
        if self.parameter_counts is None:
            self.parameter_counts = counts
        else:
            assert self.parameter_counts == counts
        self.calls += 1

    @torch.no_grad()
    def select_and_copy(self, averages, parameters, student, teacher, images, text, masks,
                        evaluator=None):
        # Use the same arithmetic flags as the existing final export/grid check.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if evaluator is None:
            from diagnostic import evaluate
            evaluator = evaluate
        baseline_index = self.powers.index(0.)
        order = [baseline_index] + [i for i in range(len(self.powers)) if i != baseline_index]
        records = []
        best_index, best_score = None, float('inf')
        for index in order:
            for parameter, average in zip(parameters, averages):
                parameter.copy_(average[index])
            result = evaluator(student, teacher, images, text, masks)
            score = result['score']
            assert 0 <= score < float('inf')
            records.append(dict(index=index, exposure_power=self.powers[index],
                shared_core_alpha=self.base_alpha/4**self.powers[index], diagnostic=result))
            if score < best_score:
                best_index, best_score = index, score
        for parameter, average in zip(parameters, averages):
            parameter.copy_(average[best_index])
        self.selection = dict(selected_index=best_index, selected_exposure_power=self.powers[best_index],
            selected_reserved_teacher_grid=best_score, candidates=records,
            baseline_uniform_index=baseline_index, ties_prefer_uniform_control=True,
            objective='Existing CFG6 reserved16teacher-output grid, fixed four noise times and fixed noise seed',
            benchmark_labels_used=False, added_optimizer_updates=0,
            unique_reserved_prompts=16, diagnostic_evaluations=len(self.powers))
        return self.selection

    def report(self):
        assert self.selection is not None
        return dict(loop_ema_bank=True, ema_base_alpha=self.base_alpha,
            ema_exposure_powers=list(self.powers), ema_computed_update_calls=self.calls,
            ema_alpha_candidates_by_repeat={str(repeat): [self.base_alpha/repeat**power for power in self.powers]
                                           for repeat in self.parameter_counts},
            ema_parameter_counts_by_repeat={str(k): v for k, v in self.parameter_counts.items()},
            ema_selection=self.selection, ema_optimizer_updates_added=0,
            ema_added_inference_parameters=0,
            ema_rollback='All averaging buffers share one candidate dimension and are cloned/restored by the existing capture/restore functions',
            ema_cost_scope='Five averaging buffers and five reserved diagnostic passes, charged to the same cold recovery walltime; no extra training forward/backward or minibatch updates')


def patch(source):
    replacements = {
        'ema = [p.detach().clone() for p in parameters]':
            'ema = LOOP_EMA_INITIALIZE(parameters)',
        'for e,p in zip(ema,parameters): e.lerp_(p,.05)':
            'LOOP_EMA_UPDATE(ema,parameters)',
        'for p,e in zip(parameters,ema):p.copy_(e)':
            'LOOP_EMA_SELECT_AND_COPY(ema,parameters,student,teacher,images,text,masks)',
    }
    for before, after in replacements.items():
        assert source.count(before) == 1
        source = source.replace(before, after)
    return source
