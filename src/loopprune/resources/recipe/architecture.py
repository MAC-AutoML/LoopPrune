"""Physical head and MLP channel dependency maps."""
import re


def descriptors(name, shapes):
    """Disjoint groups and the exact parameter count saved per removed unit."""
    specs = []

    def add(key, kind, groups, headsize, block, layers, projections):
        cost = 0
        used = []
        for layer, axis, width, pieces in layers:
            weight = layer + '.weight'
            assert weight in shapes, (name, weight)
            shape = shapes[weight]
            assert len(shape) == 2 and shape[axis] == groups * width * pieces, (weight, shape, groups, width, pieces)
            cost += shape[1-axis] * width * pieces
            if axis == 0 and layer + '.bias' in shapes:
                assert shapes[layer + '.bias'] == [shape[0]]
                cost += width * pieces
            used.append(dict(layer=layer, axis=axis, width=width, pieces=pieces))
        specs.append(dict(id=key, kind=kind, groups=groups, headsize=headsize,
                          block=block, parameters_per_unit=cost,
                          quantum=1 if kind == 'head' else 8,
                          layers=used, projections=projections))

    if name in ('b16', 'b32'):
        blocks = sorted({int(re.match(r'blocks\.(\d+)\.', key)[1]) for key in shapes if key.startswith('blocks.')})
        assert blocks == list(range(17))
        for i in blocks:
            prefix = f'blocks.{i}'
            heads, hd = 12, 64
            layers = [(f'{prefix}.{stream}_qkv', 0, hd, 3) for stream in ('img', 'txt')]
            layers += [(f'{prefix}.{stream}_proj', 1, hd, 1) for stream in ('img', 'txt')]
            layers += [(f'{prefix}.{stream}_gate', 0, 1, 1) for stream in ('img', 'txt')
                       if f'{prefix}.{stream}_gate.weight' in shapes]
            projections = [prefix + '.img_proj'] + ([prefix + '.txt_proj'] if i < 16 else [])
            add(prefix+'.heads', 'head', heads, hd, i, layers, projections)
            for stream in ('img', 'txt') if i < 16 else ('img',):
                mlp = f'{prefix}.{stream}_mlp'
                channels = shapes[mlp+'.w2.weight'][1]
                add(mlp, 'channel', channels, 1, i,
                    [(mlp+'.w1', 0, 1, 1), (mlp+'.w3', 0, 1, 1), (mlp+'.w2', 1, 1, 1)], [mlp+'.w2'])
    else:
        stages = ('input_blocks', 'mid_blocks', 'output_blocks') if name == 'sdxsv3' else ('pre_blocks', 'loop_blocks', 'post_blocks')
        block_index = 0
        for stage in stages:
            indices = sorted({int(key.split('.')[1]) for key in shapes if key.startswith(stage+'.')})
            for i in indices:
                p = f'{stage}.{i}'
                if name == 'sdxsv3':
                    heads, hd = 20, 128
                    a = p+'.attn'
                    layers = [(a+'.'+suffix, 0, hd, 1) for suffix in ('wq','wk','wv','gate')]
                    layers += [(a+'.wo', 1, hd, 1)]
                    add(a, 'head', heads, hd, block_index, layers, [a+'.wo'])
                    mlp = p+'.mlp'; channels = shapes[mlp+'.down.weight'][1]
                    add(mlp, 'channel', channels, 1, block_index,
                        [(mlp+'.gate',0,1,1),(mlp+'.up',0,1,1),(mlp+'.down',1,1,1)], [mlp+'.down'])
                else:
                    heads, hd = 8, 64
                    add(p+'.attn','head',heads,hd,block_index,
                        [(p+'.attn.qkv',0,hd,3),(p+'.attn.proj',1,hd,1)], [p+'.attn.proj'])
                    add(p+'.cross','head',heads,hd,block_index,
                        [(p+'.cross.q',0,hd,1),(p+'.cross.kv',0,hd,2),(p+'.cross.proj',1,hd,1)], [p+'.cross.proj'])
                    channels = shapes[p+'.mlp_down.weight'][1]
                    add(p+'.mlp','channel',channels,1,block_index,
                        [(p+'.mlp_gate',0,1,1),(p+'.mlp_up',0,1,1),(p+'.mlp_down',1,1,1)], [p+'.mlp_down'])
                block_index += 1
    # No two groups may claim the same matrix dimension or bias.
    dimensions = [(layer['layer'], layer['axis']) for s in specs for layer in s['layers']]
    assert len(dimensions) == len(set(dimensions))
    return specs
