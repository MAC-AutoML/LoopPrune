"""Persist accepted recovery states across container interruptions."""


def patch(source):
    replacements = {
        '    initial=validation()\n': (
            '    saved=RECOVERY_STATE.load()\n'
            '    if saved is None:\n'
            '        initial=validation()\n'
            '    else:\n'
            '        restore(saved["state"])\n'
            '        initial,rounds=saved["initial"],saved["rounds"]\n'
            '        selected_steps,computed_steps=saved["selected"],saved["computed"]\n'
            '        del saved\n'
        ),
        '    for iteration in range(4):\n': '    for iteration in range(len(rounds),4):\n',
        '        del base_state,best,sensitivity,proposal\n': (
            '        del base_state,best,sensitivity,proposal\n'
            '        RECOVERY_STATE.save(capture,initial,rounds,selected_steps,computed_steps)\n'
        ),
        '    for _ in range(160):\n': '    for _ in range(selected_steps,192):\n',
        '    assert (selected_steps,computed_steps)==(192,208)': (
            '        if selected_steps%32==0:\n'
            '            RECOVERY_STATE.save(capture,initial,rounds,selected_steps,computed_steps)\n'
            '    assert (selected_steps,computed_steps)==(192,208)'
        ),
    }
    for before, after in replacements.items():
        assert source.count(before) == 1, before
        source = source.replace(before, after)
    return source


class RecoveryState:
    def __init__(self, path, case, get_native, used, scope):
        self.path = path
        self.case = case
        self.get_native = get_native
        self.used = used
        self.scope = scope
        self.resumed_at = 0

    def load(self):
        import torch
        import torch.distributed as dist

        if not self.path.exists():
            return None
        saved = torch.load(self.path, map_location='cpu', weights_only=True, mmap=True)
        assert saved['case'] == self.case and saved['names'] == self.scope.names
        rank = dist.get_rank()
        metrics = saved['metrics'][rank]
        native = self.get_native()
        self.used.update(metrics['used'])
        native.time_hist[:] = metrics['hist']
        native.draws = metrics['draws']
        self.scope.history[:] = saved['gradient_history']
        self.resumed_at = saved['selected']
        if rank == 0:
            print('RECOVERY_RESUMED', self.case['id'], self.resumed_at, flush=True)
        return saved

    def save(self, capture, initial, rounds, selected, computed):
        import torch
        import torch.distributed as dist

        native = self.get_native()
        metrics = [None] * dist.get_world_size()
        dist.all_gather_object(metrics, dict(used=sorted(self.used),
                                            hist=native.time_hist, draws=native.draws))
        if dist.get_rank() == 0:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix('.partial')
            torch.save(dict(case=self.case, names=self.scope.names, state=capture(),
                            initial=initial, rounds=rounds, selected=selected, computed=computed,
                            metrics=metrics, gradient_history=self.scope.history), temporary)
            temporary.replace(self.path)
            print('RECOVERY_SAVED', self.case['id'], selected, flush=True)
        dist.barrier()
