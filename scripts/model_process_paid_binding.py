"""Private versioned binding beliefs and metered active numerical learning."""

from json import loads
from math import fsum
from os import getpid
from sys import stderr

import torch

from model_process import BaseRef
from model_process.isolated_backend import serve_backend
from model_process.store import canonical
from scripts.model_process_numeric_cell import NumericalCell, SCOPES, distribution
from scripts.model_process_protocol_factor import PERMUTATIONS, key
from scripts.model_process_private_transfer import (
    CROSSED_TRANSFER_POLICIES, INHERITED_POLICIES, LOCAL_POLICIES, RETRIEVAL_MODES,
)
from scripts.model_process_trace_consolidation import VERSION as TRACE_VERSION, local_optimizer, trace_update


VERSION = "model-process-paid-binding-feedback-v1"
POLICIES = ("gradient-fixed5", "posterior-fixed5", "posterior-active5",
            "posterior-fixed4", "posterior-active4", "frozen")
FULL = (1 << len(PERMUTATIONS))-1
EXPECTED = tuple(tuple(sum(1 << i for i,p in enumerate(PERMUTATIONS) if p[d]==label)
                       for label in range(4)) for d in range(4))


def cap(policy):
    return 4 if policy.endswith("4") else 5


def binding(mask):
    compatible = [p for i,p in enumerate(PERMUTATIONS) if mask & (1<<i)]
    if not compatible:
        raise ValueError("no compatible private protocol binding")
    return [[sum(p[d]==c for p in compatible)/len(compatible) for c in range(4)] for d in range(4)]


def coverage(answer):
    bank = answer["binding"]
    uncertain = [max(row)<1-1.e-8 for row in bank]
    mass = fsum(p for p,missing in zip(answer["digit"],uncertain,strict=True) if missing)
    return sum(uncertain),round(mass,12),round(max(answer["digit"]),12)


def acquire(policy,index,current_scope,phase_count,recent_steps,answer):
    """Select from the two already-arriving same-domain slots of each block."""
    phase, offset = divmod(index,25)
    window, slot = divmod(offset,5)
    if current_scope!=phase or phase_count>=cap(policy) or slot not in (0,2):
        return False
    if recent_steps and recent_steps[-1]//5==index//5:
        return False
    if "-active" not in policy:
        return slot==0 and window<cap(policy)
    n,mass,certainty = coverage(answer)
    if n:
        return slot==2 or mass+1.e-10>=max(.60,n/4)
    return certainty<.70


class PaidCell(NumericalCell):
    def __init__(self, seed, policy):
        if policy not in (*POLICIES, *INHERITED_POLICIES, *CROSSED_TRANSFER_POLICIES, *RETRIEVAL_MODES):
            raise ValueError("unknown paid-feedback policy")
        super().__init__(seed, "frozen" if policy in RETRIEVAL_MODES else "shared-trace")
        self.base_ref = BaseRef("paid-numerical-transition-cell",VERSION,key([VERSION,self.base_ref.sha256,policy]))
        self.policy = policy
        if policy in LOCAL_POLICIES:
            self.base_ref = BaseRef(self.base_ref.model_id, TRACE_VERSION, key([self.base_ref.sha256, TRACE_VERSION]))
            self.optimizer = local_optimizer(self)
        self.masks = [FULL]*SCOPES

    def prediction(self,item):
        belief,_ = self.cells(item)
        scope = item["scope"]
        if self.policy.startswith("posterior"):
            codec = torch.tensor(binding(self.masks[scope]),dtype=torch.float64)
        else:
            codec = self.code(scope)
        return {"digit":distribution(belief),"code":distribution(belief@codec),
                "binding":[distribution(row) for row in codec]}

    def infer(self,observation):
        request = loads(observation)
        with torch.inference_mode():
            if set(request)=={"batch"}:
                return [self.prediction(item) for item in request["batch"]]
            return self.prediction(request)

    def update_fast(self,examples,steps):
        example,=examples
        packet=loads(example.target)
        scope=packet["scope"]
        mask=self.masks[scope] & EXPECTED[packet["digit"]][packet["label"]]
        if not mask:
            raise ValueError("receipt contradicts the private protocol state")
        result = (trace_update(self, examples, steps, local=True) if self.policy in LOCAL_POLICIES
                  else super().update_fast(examples,steps))
        self.masks[scope]=mask
        return {**result,"compatible":mask.bit_count()}

    def snapshot(self):
        return {**super().snapshot(),"paid.json":canonical({"policy":self.policy,"masks":self.masks})}

    def restore(self,snapshot):
        state=loads(snapshot["paid.json"])
        if state["policy"]!=self.policy or len(state["masks"])!=SCOPES:
            raise ValueError("incompatible binding state")
        if any(type(value) is not int or not 0<value<=FULL for value in state["masks"]):
            raise ValueError("invalid binding posterior")
        super().restore(snapshot)
        self.masks=state["masks"]


def worker(args):
    for path in args.private:
        try:
            path.read_bytes()
        except PermissionError:
            print("DENIED",path.name,file=stderr,flush=True)
        else:
            raise AssertionError(f"worker accessed {path.name}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    process = PaidCell(args.seed,args.arm)
    print("CPU READY",getpid(),file=stderr,flush=True)
    serve_backend(process)
