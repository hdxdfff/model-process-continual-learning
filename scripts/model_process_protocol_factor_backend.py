"""Private versioned readout on a real neural causal language model."""

from hashlib import sha256
from json import loads

import torch
from safetensors.torch import load, save
from torch.nn import functional as F

from model_process.store import canonical
from scripts.model_process_protocol_factor import CHANGES, LABELS, WIDTH, release_packet
from scripts.model_process_step_backend import StepBackend


def probability(value):
    return [[round(float(p),9) for p in row] for row in value.detach().cpu()]


class ProtocolViews(StepBackend):
    def __init__(self, weights, seed):
        super().__init__(weights, seed)
        letters=[self.tokens_for(" "+label) for label in LABELS]
        assert all(len(x)==1 for x in letters) and len({x[0] for x in letters})==4
        self.indices=torch.cat((self.digit_ids[:4],torch.tensor([x[0] for x in letters],device=self.device)))
        assert int(self.indices.unique().numel())==8

    def logits_for(self, prompts, *, padded=None):
        seqs = [self.tokens_for(text) for text in prompts]
        lengths = [len(ids) for ids in seqs]
        width = ((max(lengths) + 15) // 16) * 16 if padded is None else padded
        assert 0 < min(lengths) <= max(lengths) <= width <= WIDTH
        tokenizer=self.tokenizer
        pad=tokenizer.pad_token_id
        assert pad is not None
        ids=torch.tensor([[pad]*(width-length)+seq for seq,length in zip(seqs,lengths,strict=True)],device=self.device)
        mask=torch.arange(width,device=self.device)[None,:]>=(width-torch.tensor(lengths,device=self.device)[:,None])
        position=(mask.long().cumsum(dim=1)-1).clamp_min(0)
        rows=self.model(input_ids=ids,attention_mask=mask.long(),position_ids=position,
                        use_cache=False,logits_to_keep=1).logits[:,-1]
        return rows.index_select(1,self.indices).float(),lengths,width

    def decode_inputs(self,item):
        assert set(item) in ({"scope","number","letter"},{"scope","number","letter","retrieved"})
        assert type(item["scope"]) is int and 0<=item["scope"]<CHANGES
        assert all(isinstance(item[k],str) and item[k] for k in set(item)-{"scope"})
        rows=[self.tokenizer.apply_chat_template([{"role":"user","content":item[key]}],
                   tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    + ("Value: " if key=="number" else "Code:")
              for key in ("number","letter","retrieved") if key in item]
        return rows,item["scope"]


class ProtocolHead(ProtocolViews):
    def __init__(self, weights, seed, arm):
        super().__init__(weights, seed)
        assert arm in ("flat","factor","frozen")
        self.arm=arm
        self.code_logits=torch.nn.Parameter(torch.zeros((CHANGES,4,4),device=self.device))
        self.fast_optimizer.add_param_group({"params":[self.code_logits],"lr":.4})

    def snapshot(self):
        document=super().snapshot()
        document["protocol-head.safetensors"]=save({"weights":self.code_logits.detach().cpu().contiguous()})
        document["protocol-schema.json"]=canonical({"arm":self.arm,"shape":[CHANGES,4,4],"lr":.4})
        return document

    def restore(self, snapshot):
        extra=dict(snapshot)
        schema=loads(extra.pop("protocol-schema.json"))
        assert schema=={"arm":self.arm,"shape":[CHANGES,4,4],"lr":.4}
        code=load(extra.pop("protocol-head.safetensors"))["weights"]
        assert tuple(code.shape)==tuple(self.code_logits.shape)
        super().restore(extra)
        with torch.no_grad():
            self.code_logits.copy_(code)

    def transform(self,scopes):
        log=self.code_logits.index_select(0,scopes)
        for _ in range(6):
            log=log-torch.logsumexp(log,dim=-1,keepdim=True)
            log=log-torch.logsumexp(log,dim=-2,keepdim=True)
        return torch.softmax(log,-1)

    def infer(self, observation):
        request=loads(observation)
        assert set(request)=={"cases"} and 0<len(request["cases"])<=5
        cases=request["cases"]
        capture="retrieved" in cases[0]
        count=3 if capture else 2
        assert all(("retrieved" in q)==capture for q in cases)
        templated=[self.decode_inputs(c) for c in cases]
        prompts=[text for rows,_ in templated for text in rows]
        with torch.inference_mode():
            z,lengths,width=self.logits_for(prompts)
            z=z.reshape(len(cases),count,8)
            numeric=z[:,0,:4].softmax(-1)
            alternate=z[:,1,:4].softmax(-1)
            direct=z[:,1,4:].softmax(-1)
            scopes=torch.tensor([scope for _,scope in templated],device=self.device)
            learned=self.transform(scopes)
            combined=(numeric+alternate)*.5
            if self.arm=="factor":
                answer=torch.bmm(combined[:,None,:],learned).squeeze(1)
            else:
                mix=torch.bmm(direct[:,None,:],self.code_logits.index_select(0,scopes)).squeeze(1)
                answer=(z[:,1,4:]+mix).softmax(-1)
            result=[]
            lookup=[p.detach().cpu().tolist() for p in learned]
            for k,(a,b,c,d,e) in enumerate(zip(probability(numeric),probability(alternate),probability(combined),
                                              probability(answer),probability(direct),strict=True)):
                first=k*count
                row={"semantic":a,"alternate":b,"mixed":c,"code":d,"native_letter":e,
                     "map":[[round(x,9) for x in line] for line in lookup[k]],"tokens":lengths[first:first+count],
                     "prompts":[sha256(x.encode()).hexdigest() for x in prompts[first:first+count]],"padded":width}
                if capture:
                    row["rag"]=probability(z[k:k+1,2,4:].softmax(-1))[0]
                result.append(row)
        return result

    def update_fast(self, examples, steps):
        sample,=examples
        assert self.arm in ("flat","factor") and steps==1
        prompt=loads(sample.prompt)
        rows,scope=self.decode_inputs(prompt)
        label=release_packet(sample.target)
        assert len(rows)==2 and label["scope"]==scope
        opt=self.fast_optimizer
        opt.zero_grad(set_to_none=True)
        try:
            logits,lengths,width=self.logits_for(rows)
            digit=torch.tensor([label["digit"]],device=self.device)
            code=torch.tensor([label["label"]],device=self.device)
            semantic=F.cross_entropy(logits[:1,:4],digit)
            if self.arm=="factor":
                second=F.cross_entropy(logits[1:,:4],digit)
                bank=self.transform(torch.tensor([scope],device=self.device))
                protocol=-bank[0,label["digit"],label["label"]].clamp_min(1.e-12).log()
                loss=.5*semantic+.25*(second+protocol)
            else:
                p=logits[1:,4:].softmax(-1)
                protocol=F.cross_entropy(logits[1:,4:]+p@self.code_logits[scope],code)
                loss=(semantic+protocol)*.5
            assert bool(torch.isfinite(loss))
            loss.backward()
            magnitude=torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]],
                                                     1.,error_if_nonfinite=True)
            opt.step()
            return {"loss":round(float(loss.detach().cpu()),9),"canonical_loss":round(float(semantic.detach().cpu()),9),
                    "label_loss":round(float(protocol.detach().cpu()),9),"grad":round(float(magnitude.detach().cpu()),9),
                    "tokens":lengths,"padded":width,"scope":scope,"source":label["id"],"optimizer_steps":1}
        finally:
            opt.zero_grad(set_to_none=True)


class PlainOnlineLoRA(ProtocolViews):
    """One ordinary online adapter, with the same two labelled views per receipt."""

    def infer(self, observation):
        cases = loads(observation)["cases"]
        assert 0 < len(cases) <= 5
        with torch.inference_mode():
            prompts = [text for case in cases for text in self.decode_inputs(case)[0]]
            logits, lengths, width = self.logits_for(prompts)
            digits = probability(logits[::2, :4].softmax(-1))
            symbols = probability(logits[1::2, 4:].softmax(-1))
        return [{"digit": digit, "code": code, "tokens": lengths[2*i:2*i+2], "padded": width}
                for i, (digit, code) in enumerate(zip(digits, symbols, strict=True))]

    def update_fast(self, examples, steps):
        from scripts.run_model_process_protocol_factor import observation

        sample, = examples
        item, receipt = loads(sample.prompt), loads(sample.target)
        assert steps == 1 and receipt["id"] == item["task"]["task_id"] and receipt["scope"] == item["scope"]
        prompts, _ = self.decode_inputs(observation(item))
        opt = self.fast_optimizer
        opt.zero_grad(set_to_none=True)
        try:
            logits, lengths, width = self.logits_for(prompts)
            values = torch.stack((logits[0, :4], logits[1, 4:]))
            target = torch.tensor([receipt["digit"], receipt["label"]], device=self.device)
            loss = F.cross_entropy(values, target)
            loss.backward()
            magnitude = torch.nn.utils.clip_grad_norm_(
                [parameter for group in opt.param_groups for parameter in group["params"]], 1., error_if_nonfinite=True,
            )
            opt.step()
            return {"source": receipt["id"], "optimizer_steps": 1, "tokens": lengths, "padded": width,
                    "loss": float(loss.detach().cpu()), "grad": float(magnitude.detach().cpu())}
        finally:
            opt.zero_grad(set_to_none=True)


class MatchedRehearsalLoRA(PlainOnlineLoRA):
    """Two equal-width passes and one optimizer step per mature feedback receipt."""

    def __init__(self, weights, seed, arm):
        from scripts.model_process_paid_rehearsal import ARMS

        assert arm in ARMS
        super().__init__(weights, seed)
        self.arm = arm

    def update_fast(self, examples, steps):
        from scripts.model_process_paid_rehearsal import CURRENT, KL_WEIGHT, PRESERVE, context_digest
        from scripts.run_model_process_protocol_factor import observation

        sample, = examples
        context = loads(sample.prompt)
        if set(context) != {"item", "replay"}:
            return super().update_fast(examples, steps)
        current = context["item"]
        receipt = loads(sample.target)
        old = context["replay"]
        assert steps == 1 and receipt["id"] == current["task"]["task_id"] and receipt["scope"] == current["scope"]
        current_prompts, _ = self.decode_inputs(observation(current))
        old_prompts = current_prompts
        if old is not None:
            old_item, old_receipt = old["item"], old["receipt"]
            assert old_receipt["id"] == old_item["task"]["task_id"] and old_receipt["scope"] == old_item["scope"]
            old_prompts, _ = self.decode_inputs(observation(old_item))
        width = ((max(len(self.tokens_for(prompt)) for prompt in (*current_prompts, *old_prompts)) + 15) // 16) * 16
        previous_used = old is not None and self.arm != CURRENT
        teachers = old["teacher"] if previous_used and self.arm == PRESERVE else {}
        other = (old_prompts, old["receipt"], teachers) if previous_used else (current_prompts, receipt, {})
        opt = self.fast_optimizer
        opt.zero_grad(set_to_none=True)
        all_lengths, retained_views = [], []
        total_loss, retention_loss = 0.0, 0.0
        try:
            for prompts, verified, teacher in ((current_prompts, receipt, {}), other):
                logits, lengths, padded = self.logits_for(prompts, padded=width)
                assert padded == width and len(lengths) == 2
                scores = torch.stack((logits[0, :4], logits[1, 4:]))
                expected = torch.tensor([verified["digit"], verified["label"]], device=self.device)
                supervised = F.cross_entropy(scores, expected)
                constraint = scores.new_zeros(())
                for index, view in enumerate(("digit", "code")):
                    if view in teacher:
                        probabilities = scores.new_tensor(teacher[view])
                        assert len(probabilities) == 4 and int(probabilities.argmax()) == int(expected[index])
                        probabilities = probabilities / probabilities.sum()
                        constraint = constraint + F.kl_div(scores[index].log_softmax(-1), probabilities, reduction="sum") / 2
                        retained_views.append(view)
                loss = (supervised + KL_WEIGHT * constraint) / 2
                loss.backward()
                total_loss += float(loss.detach().cpu())
                retention_loss += float(constraint.detach().cpu())
                all_lengths.extend(lengths)
            magnitude = torch.nn.utils.clip_grad_norm_(
                [parameter for group in opt.param_groups for parameter in group["params"]],
                1., error_if_nonfinite=True,
            )
            opt.step()
            return {"source": receipt["id"], "optimizer_steps": 1, "tokens": all_lengths, "padded": width,
                    "passes": 2, "arm": self.arm, "context_sha256": context_digest(context),
                    "replay_candidate": old["step"] if old else None,
                    "supervised_receipts": [receipt["id"], other[1]["id"]],
                    "retained": retained_views, "kl": retention_loss, "loss": total_loss,
                    "grad": float(magnitude.detach().cpu())}
        finally:
            opt.zero_grad(set_to_none=True)


class PackedTraceLoRA(PlainOnlineLoRA):
    def update_fast(self, examples, steps):
        from torch import tensor
        from scripts.audit_model_process_packed_trace import packed_batch

        example, = examples
        ask, receipt = loads(example.prompt), loads(example.target)
        if set(ask) not in ({"item", "packed"}, {"item", "packed", "hide_final_input"}):
            return super().update_fast(examples, steps)
        assert steps == 1
        hide = ask.get("hide_final_input", False)
        batch = packed_batch(self.tokenizer, ask["item"], receipt, packed=ask["packed"], hide_final_input=hide)
        scheduler = self.fast_optimizer
        scheduler.zero_grad(set_to_none=True)
        try:
            torch.cuda.reset_peak_memory_stats(self.device)
            ids = tensor(batch.input_ids, device=self.device)
            mask = tensor(batch.attention, device=self.device)
            position = (mask.cumsum(dim=1) - 1).clamp_min(0)
            full_logits = self.model(input_ids=ids, attention_mask=mask, position_ids=position,
                                     use_cache=False, logits_to_keep=batch.keep).logits
            assert tuple(full_logits.shape[:2]) == (2, batch.keep)
            views, indexes = zip(*batch.coordinates, strict=True)
            active = full_logits[tensor(views, device=self.device), tensor(indexes, device=self.device)]
            loss = F.cross_entropy(active.float(), tensor(batch.targets, device=self.device))
            loss.backward()
            magnitude = torch.nn.utils.clip_grad_norm_(
                [p for group in scheduler.param_groups for p in group["params"]], 1., error_if_nonfinite=True)
            scheduler.step()
            metric = {"source": receipt["id"], "tokens": [sum(row) for row in batch.attention],
                      "padded": batch.width, "full_trace_labels_available": batch.trace_labels,
                      "supervised_tokens": len(batch.targets), "shape": [2, batch.width],
                      "projection_shape": list(full_logits.shape),
                      "peak_cuda_allocated": torch.cuda.max_memory_allocated(self.device),
                      "optimizer_steps": 1, "loss": float(loss.detach().cpu()), "grad": float(magnitude.detach().cpu())}
            if hide:
                metric["final_input_hidden"] = True
            return metric
        finally:
            scheduler.zero_grad(set_to_none=True)
