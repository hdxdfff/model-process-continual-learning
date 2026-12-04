"""Real adapter updates from already delivered one-bit verifier outcomes."""
from __future__ import annotations

import numpy as np

from scripts.autonomy_online_neural_controller import OnlineActor, affine, snapshot_hash
from scripts.run_autonomy_delayed_skill_return import CODE


ERROR = .08
TRAIN_AT = 17
CONSOLIDATE_AT = (48, 98)



def wording(phase, raw, style):
    bias, terms = affine(raw)
    equation = " + ".join([str(bias), *(f"{term}*b{i + 1}" for i, term in enumerate(terms) if term)])
    prompts = (
        f"In window {phase + 1}, reduce {equation} modulo 7 using its binary primitive settings. Give the unencoded canonical residue.",
        f"Evaluate ({equation}) mod 7 for the bit configuration in epoch {phase + 1}. Return the residue before any encoding offset.",
        f"Apply the primitive bits for period {phase + 1}. The canonical result is ({equation}) modulo seven. Return that value.",
        f"Find the residue from zero to six of {equation} in stage {phase + 1}. Use its operation bits. Omit the label shift.",
    )
    return prompts[style] + " Reply with only one number."


def observed_likelihood(offsets, submitted, verdict):
    # For a latent canonical token c, a correct encoded answer fixes offset == submitted - c.
    each = np.asarray(offsets)[(submitted - np.arange(CODE)) % CODE]
    positive = ERROR + (1. - 2. * ERROR) * each
    return positive if verdict else 1. - positive


class ReceiptActor(OnlineActor):
    def __init__(self, net, arm, adapter, programs, saved=None):
        super().__init__(net, "frozen", adapter, saved)
        self.arm = arm
        self.programs = programs
        self.pending = {}
        self.delivered = {}
        self.used_weak = []
        self.merge_mark = 0
        if saved:
            self.pending = {int(k): v for k, v in saved["pending"].items()}
            self.delivered = {int(k): v for k, v in saved["delivered"].items()}
            self.used_weak = saved["used_weak"]
            self.merge_mark = saved["merge_mark"]

    def records(self):
        return super().records() | {"pending": self.pending, "delivered": self.delivered,
                                     "used_weak": self.used_weak, "merge_mark": self.merge_mark}

    def receive_verdict(self, clock, step, verdict, protected):
        if protected:
            return
        if type(verdict) is not bool or step not in self.pending or clock <= step:
            raise ValueError("verdict must follow the recorded first-answer commitment")
        self.delivered[step] = self.pending.pop(step) | {"due": clock, "verdict": verdict}

    def loss_weighed(self, receipt, prompts):
        import torch
        from torch.nn.functional import kl_div

        rule = observed_likelihood(receipt["offsets"], receipt["submitted"], receipt["verdict"])
        log_rule = torch.tensor(np.log(rule), device=self.allowed.device, dtype=torch.float32)
        optim = self.net.fast_optimizer
        encoded = [self.tokens(prompt)[0] for prompt in prompts]
        with torch.no_grad():
            teachers = [self._model(ids).softmax(0).detach() for ids in encoded]
        optim.zero_grad(set_to_none=True)
        loss = 0.
        try:
            for ids, teacher in zip(encoded, teachers, strict=True):
                logits = self._model(ids).log_softmax(0)
                measure = .5 * (-torch.logsumexp(logits + log_rule, dim=0) +
                                .1 * kl_div(logits, teacher, reduction="sum"))
                if not torch.isfinite(measure):
                    raise FloatingPointError("invalid marginalized verdict loss")
                measure.backward()
                loss += float(measure.detach())
            torch.nn.utils.clip_grad_norm_([p for g in optim.param_groups for p in g["params"]], 1.)
            optim.step()
        finally:
            optim.zero_grad(set_to_none=True)
        n = sum(len(ids) for ids in encoded)
        self.token_bill["anchor"] += n
        self.token_bill["train"] += n + 2
        return {"loss": loss, "backwards": 2, "train_tokens": n + 2, "likelihood": rule.tolist()}

    def update(self, clock):
        stage = clock // 25
        if self.arm == "frozen":
            return
        if self.arm == "paid":
            selected = [x for x in self.supports if x[0] // 25 == stage]
            if not selected:
                raise ValueError("matched paid baseline lacks the public support slot")
            item = max(selected, key=lambda x: (x[1] == "skill", x[0]))
            cost = self.learn(item)
            self.selected.add(item[0])
            self.events.append({"clock": clock, "action": "fast-paid", "step": item[0], **cost})
            return
        visible = [(i, outcome) for i, outcome in self.delivered.items() if i // 25 == stage]
        # Both policies have the same eligible, legally received evidence.
        eligible = [(i, x) for i, x in visible if max(x["offsets"]) >= .80]
        if not eligible:
            self.events.append({"clock": clock, "action": "retain-fast", "reason": "no-identifiable-encoding"})
            return
        if self.arm == "verdict-fixed":
            i, evidence = max(eligible, key=lambda x: x[0])
        else:
            def value(candidate):
                i, proof = candidate
                trust = max(proof["offsets"])
                expected = proof["current_confidence"] if proof["verdict"] else 1. - proof["current_confidence"]
                # Give recent disagreements a bounded weight so a single odd response cannot dominate.
                return trust * (.25 + min(.65, expected)) * (1. + .03 * (i % 25))
            i, evidence = max(eligible, key=lambda x: (value(x), x[0]))
        prompts = [wording(stage, self.programs[i], j) for j in (0, 1)]
        cost = self.loss_weighed(evidence, prompts)
        self.used_weak.append(i)
        self.events.append({"clock": clock, "action": "fast-verdict", "step": i,
                            "delivered": evidence["due"], "verdict": evidence["verdict"],
                            "submitted": evidence["submitted"], "eligible": sorted(i for i, _ in eligible), **cost})

    def measure(self, paid, weak):
        result = {}
        for item in paid:
            scores, _ = self.values(self.verbal(item, 2), "consolidate")
            log_probability = scores.astype(float) - np.logaddexp.reduce(scores.astype(float))
            known = item[-1]
            result[f"paid:{item[0]}"] = {"loss": -float(log_probability[known]),
                                         "correct": int(scores.argmax()) == known}
        for step in weak:
            receipt = self.delivered[step]
            prompt = wording(step // 25, self.programs[step], 2)
            scores, _ = self.values(prompt, "consolidate")
            log_probability = scores.astype(float) - np.logaddexp.reduce(scores.astype(float))
            rule = observed_likelihood(receipt["offsets"], receipt["submitted"], receipt["verdict"])
            result[f"verdict:{step}"] = {"loss": -float(np.logaddexp.reduce(log_probability + np.log(rule))),
                                          "correct": None}
        return result

    def merge(self, clock):
        from scripts.autonomy_candidate_updates import compact_to_slow

        count = len(self.selected) + len(self.used_weak)
        if count == self.merge_mark:
            self.events.append({"clock": clock, "action": "retain-slow", "reason": "no-additional-update"})
            return
        # Previously earned paid anchors and weak receipts never provide novel test labels.
        paid = self.supports[-4:]
        weak = self.used_weak[-4:]
        before = self.net.snapshot()
        old = self.measure(paid, weak)
        compact_to_slow(self.net)
        new = self.measure(paid, weak)
        keep = all(new[k]["loss"] <= v["loss"] + .05 and (v["correct"] is not True or new[k]["correct"] is True)
                   for k, v in old.items())
        if not keep:
            self.net.restore(before)
            if snapshot_hash(self.net.snapshot()) != snapshot_hash(before):
                raise ValueError("complete adapter or optimizer rollback failed")
        self.merge_mark = count
        self.events.append({"clock": clock, "action": "consolidate" if keep else "retain-slow",
                            "attempt": True, "before": old, "after": new, "state": snapshot_hash(self.net.snapshot())})

    def decide(self, clock, belief, raw, dist, delay):
        if clock % 25 == TRAIN_AT:
            self.update(clock)
        if self.arm != "frozen" and clock in CONSOLIDATE_AT:
            self.merge(clock)
        prediction = super().decide(clock, belief, raw, dist, delay)
        offsets = belief.sum(axis=0)
        self.pending[clock] = {"offsets": offsets.tolist(), "submitted": prediction,
                               "current_confidence": float(dist[prediction])}
        return prediction

    def program_probe(self, probes):
        out = {}
        present = self.net.snapshot()
        for state in ("warm", "reset"):
            if state == "reset":
                self.net.restore(self.initial)
            decisions = []
            for stage, vector in probes:
                scores, prompt = self.values(wording(stage, np.asarray(vector), 3), "probe")
                decisions.append({"selected": int(scores.argmax()), "values": scores.tolist(), "prompt": prompt})
            out[state] = decisions
        self.net.restore(present)
        if snapshot_hash(self.net.snapshot()) != snapshot_hash(present):
            raise ValueError("closed-book parameter comparison failed to restore state")
        return out
