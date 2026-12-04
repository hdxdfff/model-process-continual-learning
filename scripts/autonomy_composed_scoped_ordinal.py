"""Keep two published contracts in the existing four slow LoRA columns."""

from pathlib import Path
from string import ascii_uppercase, ascii_lowercase
from types import MethodType

from scripts.run_autonomy_composed_ordinal_lora import Learner, RATE, SCALE, TEMPERATURE


ARMS = ("hard-fifo", "predictive-fifo", "predictive-value")
STEPS = 2
SLOTS = 2
WIDTH = 2


def sliced_forward(lora, source):
    from torch.nn.functional import linear

    at = lora.live_slice
    if at is None:
        return source.new_zeros((*source.shape[:-1], lora.B.shape[0]))
    return linear(linear(source.to(lora.A.dtype), lora.A[at]), lora.B[:, at]).to(source.dtype) * lora.scale


class RoutedLearner(Learner):
    def __init__(self, model):
        super().__init__(model)
        torch = self.torch
        tokenizer = self.net.tokenizer
        alphabet = (ascii_uppercase + ascii_lowercase)[:28]
        tokens = [tokenizer.encode(" "+k,add_special_tokens=False) for k in alphabet]
        self.extra = []
        while min(map(len,tokens))>1 and len({t[0] for t in tokens})==1:
            self.extra.append(tokens[0][0])
            tokens = [t[1:] for t in tokens]
        assert all(len(t)==1 for t in tokens) and len({t[0] for t in tokens})==28
        self.markers = torch.tensor([t[0] for t in tokens],device=self.net.device)
        for layer in self.net.layers.values():
            assert layer.slow.A.shape[0] == layer.fast.A.shape[0] == SLOTS*WIDTH
            assert layer.slow.scale==layer.fast.scale
            for lora in (layer.slow, layer.fast):
                lora.forward = MethodType(sliced_forward,lora)
                lora.live_slice = None
        self.reset(ARMS[0])

    def reset(self, arm):
        super().reset(arm)
        self.active_scope = None
        self.slots = [None]*SLOTS
        self.bases = {}

    def select(self, slot=None, fast=False):
        assert slot is None or 0<=slot<SLOTS
        for layer in self.net.layers.values():
            layer.slow.live_slice = None if slot is None else slice(WIDTH*slot,WIDTH*(slot+1))
            layer.fast_enabled = fast
            layer.fast.live_slice = slice(0,WIDTH)

    def pair_logits(self, forms, training=False):
        outputs = []
        for ids in forms:
            logits = self.net.model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1]
            outputs.append(logits.index_select(0,self.markers).float())
            self.bill[0]+=1
            self.bill[1]+=ids.shape[-1]
            self.bill[3]+=int(training)*ids.shape[-1]
        pair = self.torch.stack(outputs).reshape(2,2,7,2)
        return pair[:,:,:,0]-pair[:,:,:,1]

    def start(self, scope):
        assert self.active_scope is None and scope not in self.slots and scope not in self.bases
        self.clear_fast()
        self.active_scope = scope
        self.load_base(scope)
        return self.read_scope(scope)

    def clear_fast(self):
        with self.torch.no_grad():
            for layer,initial in zip(self.net.layers.values(),self.init_a,strict=True):
                layer.fast.A.copy_(initial)
                layer.fast.B.zero_()
        self.net.fast_optimizer.state.clear()
        for g in self.net.fast_optimizer.param_groups:
            g["lr"]=RATE

    def load_base(self, scope):
        # The suffix is the visible public date, and identifies a released version.
        contract, _, _ = scope.partition(":")
        forms = self.tokens(contract.split("/"))
        self.select()
        with self.torch.no_grad():
            reference=self.pair_logits(forms)
        self.bases[scope]=(forms,reference)

    def read_scope(self, scope, zero=False):
        if scope==self.active_scope and not zero:
            self.select(fast=True)
        elif scope in self.slots and not zero:
            self.select(self.slots.index(scope))
        else:
            self.select()
        forms, reference = self.bases[scope]
        with self.torch.no_grad():
            return (SCALE*(self.pair_logits(forms)-reference)).cpu().tolist()

    def learn(self, evidence, predictive):
        torch = self.torch
        self.select(fast=True)
        x,tie = (torch.tensor(evidence[k],device=self.net.device,dtype=torch.float32) for k in ("x","ties"))
        forms,reference = self.bases[self.active_scope]
        public,ticks,teacher = (torch.tensor(predictive[k],device=self.net.device,dtype=torch.float32)
                                for k in ("rows","ties","target"))
        assert len(x)==6 and evidence["winner"] in range(6) and public.shape[-2:]==(6,7)
        assert tuple(teacher.shape)==tuple(public.shape[:-1])
        norms=[]
        for _ in range(STEPS):
            self.net.fast_optimizer.zero_grad(set_to_none=True)
            theta=SCALE*(self.pair_logits(forms,True)-reference)
            posterior=torch.softmax((theta @ x.T-tie)/TEMPERATURE,dim=-1).mean(dim=1)
            hard=-torch.log(posterior[:,evidence["winner"]].clamp_min(1e-12)).mean()
            soft_rows=torch.softmax(
                (torch.einsum("vhf,nrf->vhnr",theta,public)-ticks[None,None])/TEMPERATURE,dim=-1,
            ).mean(dim=1)
            soft=-(teacher[None]*torch.log(soft_rows.clamp_min(1e-12))).sum(-1).mean()
            objective=hard if self.arm=="hard-fifo" else .50*hard+soft
            objective.backward()
            norm=torch.nn.utils.clip_grad_norm_(
                [p for m in self.net.layers.values() for p in m.fast.parameters()],max_norm=1.,
            )
            self.net.fast_optimizer.step()
            self.bill[2]+=1
            norms.append([round(float(a),8) for a in (hard.item(),soft.item(),norm.item())])
        self.net.fast_optimizer.zero_grad(set_to_none=True)
        return {"vector":self.read_scope(self.active_scope),"steps":norms}

    def release(self, index):
        active=self.active_scope
        assert active is not None
        before=self.read_scope(active)
        if index is not None:
            old=self.slots[index]
            keep=slice(WIDTH*index,WIDTH*(index+1))
            with self.torch.no_grad():
                for layer in self.net.layers.values():
                    layer.slow.A[keep].copy_(layer.fast.A[:WIDTH])
                    layer.slow.B[:,keep].copy_(layer.fast.B[:,:WIDTH])
            if old is not None:
                del self.bases[old]
            self.slots[index]=active
        else:
            del self.bases[active]
        self.active_scope=None
        self.clear_fast()
        after={name:self.read_scope(name) for name in self.slots if name is not None}
        if index is not None:
            assert before==after[active]
        return {"last":before,"slots":self.slots,"vectors":after}

    def check_erasure(self, scopes):
        # After releasing the last period, there is no active fast state.
        assert self.active_scope is None
        result={}
        for scope in scopes:
            present=scope in self.bases
            if not present:
                self.load_base(scope)
            result[scope]=self.read_scope(scope,zero=True)
            if not present:
                del self.bases[scope]
        assert all(not self.torch.count_nonzero(self.torch.tensor(v)) for v in result.values())
        return result

    def load_checkpoint(self, path, arm, slots):
        self.reset(arm)
        for key in slots:
            if key is not None:
                self.load_base(key)
        self.slots=slots.copy()
        state={f.name:f.read_bytes() for f in Path(path).iterdir() if f.is_file()}
        self.net.restore(state)
        assert self.net.snapshot()==state
        return {scope:self.read_scope(scope) for scope in self.slots if scope is not None}
