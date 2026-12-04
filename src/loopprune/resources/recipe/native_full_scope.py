"""Full floating-parameter masters with the frozen optimizer roles on native DiTs."""
from full_scope import FullScope,MasterParameter

class NativeFullScope(FullScope):
    def attach_call(self,model,call):
        import torch
        from torch.nn.utils import parametrize
        from jr_support import is_shared
        model.requires_grad_(False);original=list(model.named_parameters(remove_duplicate=False));unique={}
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):expected=model(*call[0],**call[1])
        for name,value in original:
            if not value.is_floating_point():continue
            parent,_,attribute=name.rpartition('.');owner=model.get_submodule(parent) if parent else model
            if id(value) not in unique:
                wrapper=MasterParameter(value);unique[id(value)]=wrapper;self.parameters.append(wrapper.master);self.names.append(name)
                self.repeat_counts[id(wrapper.master)]=2 if is_shared(parent,self.model_name) else 1
                if any(part in name for part in ['loop_emb','pos_embed','posemb','x_embed','ctx_in','txt_adapter','first.','t_embed','tmlp.']):group='embeddings'
                elif attribute=='bias' or 'norm' in name:group='norm_bias'
                else:group='shared_weights'
                self.groups[group].append(wrapper.master)
            parametrize.register_parametrization(owner,attribute,unique[id(value)]);self.bindings.append((owner,attribute))
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):actual=model(*call[0],**call[1])
        assert torch.equal(expected,actual),'Full native masters changed BF16 execution'
        self.initial_forward_exact=True
        return [],self.parameters,self.names
