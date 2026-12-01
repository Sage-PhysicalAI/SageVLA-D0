"""New native-loop capture adapter. No archived implementation is loaded.

Stage b retains per-step conditioning, masks, cache deepcopy, and native math.
Only loop control, literal storage and the cached scalar branch are specialized.
"""

import ast
from contextlib import contextmanager, nullcontext
import copy
import hashlib
import inspect
import textwrap
import types

from vla_inference.runtime.stateful_graph import (
    GraphPool, GraphRevision, SerialGraphLease, capture_callable,
)


def compile_method(model, name, transform, extra=None):
    method = getattr(type(model), name)
    tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
    tree.body[0].decorator_list = []
    tree = transform(tree)
    env = dict(inspect.getmodule(type(model)).__dict__)
    env.update(extra or {})
    exec(compile(ast.fix_missing_locations(tree), f'<readaptation:{name}>', 'exec'), env)
    return types.MethodType(env[name], model)


def map_tensors(value, fn):
    import torch
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, list):
        return [map_tensors(x, fn) for x in value]
    if isinstance(value, tuple):
        return tuple(map_tensors(x, fn) for x in value)
    if isinstance(value, dict):
        return {k:map_tensors(v,fn) for k,v in value.items()}
    if hasattr(value, 'key_cache'):
        result = copy.copy(value)
        for name in ('key_cache','value_cache','conv_states','recurrent_states'):
            setattr(result,name,map_tensors(getattr(value,name),fn))
        return result
    return value


def refresh(dst, src):
    import torch
    if isinstance(dst, torch.Tensor):
        if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
            raise ValueError('static graph tensor contract changed')
        dst.copy_(src)
    elif isinstance(dst, (list,tuple)):
        if len(dst) != len(src):
            raise ValueError('static graph container contract changed')
        for a,b in zip(dst,src):
            refresh(a,b)
    elif isinstance(dst,dict):
        if dst.keys() != src.keys():
            raise ValueError('static graph keys changed')
        for k in dst:
            refresh(dst[k],src[k])
    elif hasattr(dst,'key_cache'):
        for name in ('key_cache','value_cache','conv_states','recurrent_states'):
            refresh(getattr(dst,name),getattr(src,name))
    elif dst != src:
        raise ValueError('static graph control value changed')


class LiteralStorage:
    def __init__(self):
        self.tensors = {}

    def tensor(self, data, **kw):
        import torch
        key = (repr(data),repr(kw))
        if key not in self.tensors:
            if torch.cuda.is_current_stream_capturing():
                raise ValueError('literal not warmed before capture')
            self.tensors[key] = torch.tensor(data,**kw)
        # Keep the original per-use storage ownership and device copy.
        return self.tensors[key].clone()


class NativeLoopGraphs:
    def __init__(self, model, *, capacity=4, trace=False):
        import torch
        self.model = model
        self.trace = trace
        self.lease = SerialGraphLease()
        source = inspect.getsource(type(model).sample_actions)
        self.pool = GraphPool(GraphRevision(hashlib.sha256(source.encode()).hexdigest(), 'readapt-native-loop-b-v1'), capacity)
        self.literal = LiteralStorage()
        self.originals = [(model, name, getattr(model,name)) for name in
                          ('sample_actions','embed_suffix','denoise_step')]
        ae = model.qwen3_5_with_expert.action_expert
        self.originals.append((ae,'_update_linear_attn_mask',ae._update_linear_attn_mask))
        self.native = model.sample_actions
        suffix_len = model.config.num_learnable_tokens + model.config.chunk_size + model.config.force_history
        if not model.config.tokenize_state or model.config.num_inference_steps != 10:
            raise ValueError('this fresh adapter supports tokenized state and exactly 10 native steps')
        self.positions = torch.arange(1,suffix_len+1).repeat(3,1,1).cuda()
        self.costs = []
        self.replays = 0
        self.enabled = False
        self.last_trajectory = []
        self.contract_fields=('num_inference_steps','chunk_size','max_action_dim','force_dim',
            'force_history','tokenize_state','num_learnable_tokens','block_action_attend_fast_tokens',
            'knowledge_insulation','min_period','max_period')
        self.contract=tuple(getattr(model.config,k) for k in self.contract_fields)

        class Literals(ast.NodeTransformer):
            def visit_Call(inner,node):
                node = inner.generic_visit(node)
                if isinstance(node.func,ast.Attribute) and ast.unparse(node.func) == 'torch.tensor':
                    node.func = ast.Attribute(value=ast.Name(id='_literal',ctx=ast.Load()),attr='tensor',ctx=ast.Load())
                # This is the native CPU arange/repeat literal, copied afresh at each step.
                if ast.unparse(node).startswith('torch.arange(1, suffix_len + 1).repeat(3, 1, 1).to('):
                    return ast.parse('_positions.to(max_prefix_position_ids).clone()',mode='eval').body
                return node
        self.embed_suffix = compile_method(model,'embed_suffix',Literals().visit,{'_literal':self.literal})
        self.denoise_step = compile_method(model,'denoise_step',Literals().visit,{'_positions':self.positions})
        def prefix(tree):
            fn = tree.body[0]
            i = next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign)
                     and any(isinstance(t,ast.Name) and t.id=='dt' for t in n.targets))
            fn.body = fn.body[:i] + ast.parse('return (prefix_pad_masks, past_key_values, prefix_position_ids, noise, lang_tokens, fast_token_mask, state, force, num_steps)').body
            return tree
        self.prefix = compile_method(model,'sample_actions',prefix)

    def enable(self):
        model = self.model
        model.sample_actions = self.sample
        model.embed_suffix = self.embed_suffix
        model.denoise_step = self.denoise_step
        def cached_mask(attention_mask,cache_position):
            # Only called by AE with a nonempty pristine prefix and a full 4D mask.
            if attention_mask is None or attention_mask.ndim != 4 or cache_position.numel() < 2:
                raise ValueError('unsupported cached AE mask specialization')
            return None
        model.qwen3_5_with_expert.action_expert._update_linear_attn_mask = cached_mask
        self.enabled = True

    def disable(self):
        for obj,name,value in self.originals:
            setattr(obj,name,value)
        self.enabled = False

    @contextmanager
    def native_path(self):
        extra=getattr(self,'suspend_extra',nullcontext)
        with extra():
            enabled = self.enabled
            self.disable()
            try:
                yield
            finally:
                if enabled:
                    self.enable()

    def loop(self, values):
        import torch
        masks,cache,max_pos,noise,state,force,fast_mask = values
        dt = self.literal.tensor(-1.0/10,dtype=torch.float32,device=state.device)
        time = self.literal.tensor(1.0,dtype=torch.float32,device=state.device)
        x_t = noise
        trajectory = []
        pristine=map_tensors(cache,lambda x:x.clone()) if self.trace else None
        for _ in range(10):
            v_t = self.model.denoise_step(state,masks,cache,max_pos,
                x_t.to(state.dtype),time.expand(state.shape[0]).to(state.dtype),force=force,fast_mask=fast_mask)
            x_t = x_t + dt*v_t
            time += dt
            if self.trace:
                trajectory.append(x_t.clone())
        return x_t,trajectory,pristine

    def sample(self,*args,**kwargs):
        import torch
        with self.lease, torch.no_grad():
            # Diagnostics belong to this request, including native fallbacks.
            self.last_trajectory = []
            self.last_cache_integrity = None
            if tuple(getattr(self.model.config,k) for k in self.contract_fields)!=self.contract:
                self.pool.fallback('configuration changed')
                with self.native_path():
                    return self.native(*args,**kwargs)
            allowed=getattr(self,'operator_prefix_lengths',None)
            tokens=args[2] if len(args)>2 else kwargs.get('lang_tokens')
            if allowed is not None and tokens.shape[1] not in allowed:
                self.pool.fallback('operator prefix shape')
                with self.native_path():
                    return self.native(*args,**kwargs)
            if (args[8] if len(args)>8 else kwargs.get('num_steps',10)) not in (None,10):
                self.pool.fallback('unsupported step count')
                with self.native_path():
                    return self.native(*args,**kwargs)
            if len(self.pool)>=self.pool.capacity:
                state=args[4] if len(args)>4 else kwargs['state']
                force=args[5] if len(args)>5 else kwargs.get('force')
                fast=args[6] if len(args)>6 else kwargs.get('fast_token_mask')
                fast_shape=(tuple(fast.shape) if fast is not None else tuple(tokens.shape)) if self.model.config.block_action_attend_fast_tokens else None
                key=(tuple(tokens.shape),tuple(state.shape),str(state.dtype),
                     tuple(force.shape) if force is not None else None,fast_shape)
                if key not in self.pool:
                    self.pool.fallback('shape capacity')
                    with self.native_path():
                        return self.native(*args,**kwargs)
            prefix = self.prefix(*args,**kwargs)
            timer=getattr(self,'request_events',None)
            with timer.span('ae_denoise') if timer is not None else nullcontext():
                return self.after_prefix(prefix,args,kwargs)

    def after_prefix(self,prefix,args,kwargs):
            import torch
            masks,cache,positions,noise,tokens,fast,state,force,steps = prefix
            if steps!=10:
                self.pool.fallback('positional or configuration step count')
                with self.native_path():
                    return self.native(*args,**kwargs)
            if masks.shape[0] != 1:
                raise ValueError('only serial batch1 is supported')
            max_pos = positions.max(dim=-1,keepdim=True).values
            fast_mask = self.model._compute_fast_token_mask(tokens,fast) if self.model.config.block_action_attend_fast_tokens else None
            values = (masks,cache,max_pos,noise,state,force,fast_mask)
            key = (tuple(tokens.shape),tuple(state.shape),str(state.dtype),
                   tuple(force.shape) if force is not None else None,
                   tuple(fast_mask.shape) if fast_mask is not None else None)
            if key not in self.pool:
                if len(self.pool) >= self.pool.capacity:
                    self.pool.fallback('shape capacity')
                    with self.native_path():
                        return self.native(*args,**kwargs)
                owned = map_tensors(values,lambda x:x.clone())
                graph,output,cost = capture_callable(lambda:self.loop(owned),device=state.device,warmups=3)
                self.pool[key] = (owned,graph,output)
                self.costs.append(dict(key=key,**cost))
            owned,graph,output = self.pool[key]
            refresh(owned,values)
            graph.replay()
            self.replays += 1
            self.last_trajectory = [x.clone() for x in output[1]]
            self.last_cache_integrity=(output[2],owned[1]) if self.trace else None
            return output[0].clone()


def schedule_proof():
    """Compare the actual FP32 while predicate with the specialized trip count."""
    import torch
    dt = torch.tensor(-1.0/10,dtype=torch.float32)
    t = torch.tensor(1.0,dtype=torch.float32)
    native = []
    while t >= -dt/2:
        native.append(t.item())
        t += dt
    return dict(steps=len(native), times=native, passed=len(native)==10,
                note='same FP32 tensor dt/time and in-place updates remain inside captured loop')


class StructuralChanges:
    """Independent stage-c candidates; install only explicitly named features."""

    def __init__(self, graphs, features):
        self.graphs = graphs
        self.model = graphs.model
        self.originals = []
        self.features = set(features)
        allowed = {'cache_containers','learnable_projection','vlm_graph','vision_graph',
                   'skip_ae_state','gdn_constant'}
        if self.features - allowed:
            raise ValueError('unknown structure candidate')
        self.costs = []
        self.storage = []
        self.replays = {'vision':0,'vlm':0}

    def patch(self,obj,name,fn):
        self.originals.append((obj,name,getattr(obj,name)))
        setattr(obj,name,fn)

    def enable(self):
        import torch
        model = self.model
        model._readapt_structure=set(self.features)
        q = model.qwen3_5_with_expert
        if 'cache_containers' in self.features:
            native_forward = types.MethodType(type(q.action_expert).forward,q.action_expert)
            def forward(*args,_native=native_forward,**kw):
                cache = kw.get('past_key_values')
                if cache is not None:
                    if kw.get('use_cache') is not False or kw['inputs_embeds'].shape[1] not in (100,110):
                        raise ValueError('cache sharing excludes decoding/cache-producing calls')
                    cache = copy.copy(cache)
                    for name in ('key_cache','value_cache','conv_states','recurrent_states'):
                        setattr(cache,name,list(getattr(cache,name)))
                    kw['past_key_values'] = cache
                return _native(*args,**kw)
            self.patch(q.action_expert,'forward',forward)
        if 'learnable_projection' in self.features:
            with torch.no_grad():
                lt = model.learnable_tokens_in_proj(model.learnable_tokens)
            self.storage.append(lt)
            class Hoist(ast.NodeTransformer):
                def visit_Assign(self,node):
                    if (any(isinstance(t,ast.Name) and t.id=='lt_emb' for t in node.targets)
                            and isinstance(node.value,ast.Call) and ast.unparse(node.value.func)=='self._apply_checkpoint'):
                        node.value=ast.Name(id='_lt',ctx=ast.Load())
                    return self.generic_visit(node)
                def visit_Call(self,node):
                    node=self.generic_visit(node)
                    if ast.unparse(node.func)=='torch.tensor':
                        node.func=ast.parse('_literal.tensor',mode='eval').body
                    return node
            self.patch(model,'embed_suffix',compile_method(model,'embed_suffix',Hoist().visit,
                       {'_lt':lt,'_literal':self.graphs.literal}))
        if 'vlm_graph' in self.features:
            lm = q.qwen3_5.language_model
            # Prefix calls always provide an additive 4D mask. The native branch
            # returns that same mask when cache_position[0]==0 and all(mask==1)==False.
            native_forward = lm.forward
            self.patch(lm,'_update_linear_attn_mask',lambda attention_mask,cache_position:attention_mask)
            pool = {}
            self.storage.append(pool)
            def forward(*args,_native=native_forward,**kw):
                if args or kw.get('past_key_values') is not None or kw.get('use_cache') is not True:
                    raise ValueError('VLM graph supports fresh prefix calls only')
                if kw['attention_mask'].ndim!=4:
                    raise ValueError('VLM graph requires native additive 4D mask')
                key=tuple(kw['inputs_embeds'].shape)
                if key not in pool:
                    owned=map_tensors(kw,lambda x:x.clone())
                    graph,output,cost=capture_callable(lambda:_native(**owned),device='cuda:0')
                    pool[key]=(owned,graph,output)
                    self.costs.append(dict(partition='vlm',key=key,**cost))
                owned,graph,output=pool[key]
                refresh(owned,kw)
                graph.replay()
                self.replays['vlm']+=1
                return output
            self.patch(lm,'forward',forward)
        if 'vision_graph' in self.features:
            vision=q.qwen3_5.visual
            pool={}
            self.storage.append(pool)
            def vision_forward(hidden_states,grid_thw,**kwargs):
                if kwargs:
                    raise ValueError('unsupported Vision graph arguments')
                grid=grid_thw.detach().cpu()
                key=(tuple(map(tuple,grid.tolist())),tuple(hidden_states.shape),str(hidden_states.dtype))
                if key not in pool:
                    with torch.no_grad():
                        pos=vision.fast_pos_embed_interpolate(grid)
                        rot=vision.rot_pos_emb(grid)
                        cu=torch.nn.functional.pad(torch.repeat_interleave(grid[:,1]*grid[:,2],grid[:,0]).cumsum(0,dtype=torch.int32),(1,0))
                    self.storage.extend((pos,rot,cu))
                    class Metadata(ast.NodeTransformer):
                        def visit_Assign(self,node):
                            names={t.id for t in node.targets if isinstance(t,ast.Name)}
                            replacement=('_pos' if 'pos_embeds' in names else '_rot' if 'rotary_pos_emb' in names
                                         else '_cu' if 'cu_seqlens' in names else None)
                            if replacement:
                                node.value=ast.Name(id=replacement,ctx=ast.Load())
                            return self.generic_visit(node)
                    compute=compile_method(vision,'forward',Metadata().visit,{'_pos':pos,'_rot':rot,'_cu':cu})
                    owned=hidden_states.clone()
                    graph,output,cost=capture_callable(lambda:compute(owned,grid),device=hidden_states.device)
                    pool[key]=(owned,graph,output)
                    self.costs.append(dict(partition='vision',key=key,**cost))
                owned,graph,output=pool[key]
                refresh(owned,hidden_states)
                graph.replay()
                self.replays['vision']+=1
                return output
            self.patch(vision,'forward',vision_forward)
        for layer in q.action_expert.layers:
            if not hasattr(layer,'linear_attn'):
                continue
            gdn=layer.linear_attn
            if 'gdn_constant' in self.features:
                with torch.no_grad():
                    neg=-gdn.A_log.float().exp()
                self.storage.append(neg)
                class Constant(ast.NodeTransformer):
                    def visit_UnaryOp(self,node):
                        if ast.unparse(node)=='-self.A_log.float().exp()':
                            return ast.Name(id='_neg',ctx=ast.Load())
                        return self.generic_visit(node)
                self.patch(gdn,'forward',compile_method(gdn,'forward',Constant().visit,{'_neg':neg}))
            if 'skip_ae_state' in self.features:
                native=gdn.forward
                def forward(*args,_fn=native,**kw):
                    x=kw.get('hidden_states',args[0] if args else None)
                    if x is None or x.shape[1] not in (100,110):
                        raise ValueError('unused AE state removal excludes decoding')
                    kw['cache_params']=None
                    return _fn(*args,**kw)
                self.patch(gdn,'forward',forward)

    def disable(self):
        for obj,name,fn in reversed(self.originals):
            setattr(obj,name,fn)
        self.originals.clear()
        self.model._readapt_structure=set()


class OperatorChanges:
    """Stage-d candidates through the active explicit Triton dispatcher."""

    def __init__(self, model, features):
        self.model=model
        self.features=set(features)
        self.originals=[]
        self.costs=[]
        self.storage=[]
        self.packed={}
        self.attributes=[]
        if self.features-{'rms_ae','rms_vlm','rms_vlm_expanded','dual_mlp','qknorm_rope_ae',
                          'vision_rope','dual_ab','split_l2','force_down16','short_gdn'}:
            raise ValueError('unknown operator candidate')

    def enable(self):
        from vla_inference.ops.recipes.revo2.dispatch import run
        from vla_inference.ops.recipes.revo2.fresh_dispatch import run as fresh_run
        import torch
        q=self.model.qwen3_5_with_expert
        if 'short_gdn' in self.features:
            from vla_inference.ops.recipes.revo2.triton.short_wrapper import short_gdn
            for layer in q.action_expert.layers:
                if hasattr(layer,'linear_attn'):
                    module=layer.linear_attn
                    self.attributes.append((module,'chunk_gated_delta_rule',module.chunk_gated_delta_rule))
                    module.chunk_gated_delta_rule=short_gdn
        for component,root in (('ae',q.action_expert),('vlm',q.qwen3_5.language_model)):
            if 'rms_'+component in self.features or (component=='vlm' and 'rms_vlm_expanded' in self.features):
                for module in root.modules():
                    if type(module).__name__=='Qwen3_5RMSNorm':
                        original=module.forward
                        def forward(x,_module=module,_component=component):
                            if _component=='vlm' and 'rms_vlm_expanded' in self.features:
                                return fresh_run('fresh_prefix_rms','vlm',x,_module.weight,_module.eps)
                            return run('exact_rms',_component,x,_module.weight,_module.eps)
                        self.originals.append((module,original))
                        module.forward=forward
            if component=='ae' and 'qknorm_rope_ae' in self.features:
                for layer in root.layers:
                    if not hasattr(layer,'self_attn'):
                        continue
                    module=layer.self_attn
                    class QK(ast.NodeTransformer):
                        def visit_FunctionDef(self,node):
                            node=self.generic_visit(node)
                            node.body.insert(0,ast.parse('cos,sin=position_embeddings').body[0])
                            return node
                        def visit_Assign(self,node):
                            names=[t.id for t in node.targets if isinstance(t,ast.Name)]
                            text=ast.unparse(node.value)
                            if names==['query_states'] and text.startswith('self.q_norm('):
                                node.value=ast.parse("_run('exact_rms','ae',query_states.view(hidden_shape),self.q_norm.weight,self.q_norm.eps,rope=(cos,sin))",mode='eval').body
                            elif names==['key_states'] and text.startswith('self.k_norm('):
                                node.value=ast.parse("_run('exact_rms','ae',self.k_proj(hidden_states).view(hidden_shape),self.k_norm.weight,self.k_norm.eps,rope=(cos,sin))",mode='eval').body
                            elif text.startswith('apply_rotary_pos_emb('):
                                return ast.Pass()
                            return self.generic_visit(node)
                    self.originals.append((module,module.forward))
                    module.forward=compile_method(module,'forward',QK().visit,{'_run':run})
            if component=='ae' and 'force_down16' in self.features:
                if self.model.config.force_dim!=6:
                    raise ValueError('Force down16 has no Base acceptance')
                import time
                start=time.perf_counter()
                for layer in root.layers:
                    module=layer.mlp.down_proj
                    if id(module) not in self.packed:
                        self.packed[id(module)]=module.weight.detach().T.contiguous()
                    packed=self.packed[id(module)]
                    def forward(x,_weight=packed):
                        return run('down16','ae_force',x,_weight)
                    self.originals.append((module,module.forward))
                    module.forward=forward
                torch.cuda.synchronize()
                self.costs.append(dict(weight_packing_seconds=time.perf_counter()-start))
            if component=='ae' and self.features & {'dual_ab','split_l2'}:
                for layer in root.layers:
                    if not hasattr(layer,'linear_attn'):
                        continue
                    module=layer.linear_attn
                    with torch.no_grad():
                        neg=-module.A_log.float().exp()
                    self.storage.append(neg)
                    dual='dual_ab' in self.features
                    split='split_l2' in self.features
                    skip='skip_ae_state' in getattr(self.model,'_readapt_structure',set())
                    constant='gdn_constant' in getattr(self.model,'_readapt_structure',set())
                    class GDN(ast.NodeTransformer):
                        def visit_FunctionDef(self,node):
                            node=self.generic_visit(node)
                            if skip:
                                node.body.insert(0,ast.parse('cache_params=None').body[0])
                            return node
                        def visit_UnaryOp(self,node):
                            if constant and ast.unparse(node)=='-self.A_log.float().exp()':
                                return ast.Name(id='_neg',ctx=ast.Load())
                            return self.generic_visit(node)
                        def visit_Assign(self,node):
                            names=[t.id for t in node.targets if isinstance(t,ast.Name)]
                            text=ast.unparse(node.value)
                            if dual and names==['b'] and text.startswith('self.in_proj_b('):
                                return ast.parse("g,beta=_run('dual_ab','ae',hidden_states,self.in_proj_a.weight,self.in_proj_b.weight,self.dt_bias,_neg)").body[0]
                            if dual and (names==['a'] or names==['beta'] or names==['g']):
                                return ast.Pass()
                            if split and text.startswith('torch.split('):
                                node.value=ast.parse("_run('split_l2','ae',mixed_qkv)",mode='eval').body
                            return self.generic_visit(node)
                        def visit_keyword(self,node):
                            if split and node.arg=='use_qk_l2norm_in_kernel':
                                node.value=ast.Constant(value=False)
                            return node
                    self.originals.append((module,module.forward))
                    module.forward=compile_method(module,'forward',GDN().visit,{'_run':run,'_neg':neg})
        if 'vision_rope' in self.features:
            for block in q.qwen3_5.visual.blocks:
                module=block.attn
                class Vision(ast.NodeTransformer):
                    def visit_Call(self,node):
                        node=self.generic_visit(node)
                        if ast.unparse(node.func)=='apply_rotary_pos_emb_vision':
                            node.func=ast.Name(id='_vision_rope',ctx=ast.Load())
                        return node
                def rotary(q,k,c,s):
                    return fresh_run('fresh_vision_rotary','vision',q,k,c,s)
                self.originals.append((module,module.forward))
                module.forward=compile_method(module,'forward',Vision().visit,{'_vision_rope':rotary})
        if 'dual_mlp' in self.features:
            for module in q.action_expert.modules():
                if type(module).__name__=='Qwen3_5MLP':
                    original=module.forward
                    def forward(x,_module=module):
                        return _module.down_proj(run('dual_mlp','ae',x,
                            _module.gate_proj.weight,_module.up_proj.weight))
                    self.originals.append((module,original))
                    module.forward=forward

    def disable(self):
        for module,fn in reversed(self.originals):
            module.forward=fn
        self.originals.clear()
        for module,name,value in reversed(self.attributes):
            setattr(module,name,value)
        self.attributes.clear()
