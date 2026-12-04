"""Apply learned private transitions to the published v2 table-query syntax."""

from json import loads
from re import fullmatch

import torch

from model_process import BaseRef
from scripts.model_process_numeric_cell import NumericalCell, distribution, vector
from scripts.model_process_protocol_factor import key
from scripts.verify_autonomy_v2_complementary_self_assessment import TITLE


VERSION="v2-private-numeric-composition-v1"


def parse(question):
    *rows,rule,prompt=question.splitlines()
    if len(rows)!=6 or prompt!="What is its value?":
        raise ValueError("unsupported document finding")
    records=[]
    for line in rows:
        match=fullmatch(TITLE,line)
        if match is None:
            raise ValueError("unsupported public table row")
        team,area,rank,tie,value=match.groups()
        records.append((int(team=="V"),int(area=="Y"),int(rank),int(tie),int(value)))
    operator="MAX" if "largest" in rule else "MIN"
    if "For a tie choose the larger tie number." in rule and "team V and area Y" in rule:
        order="rank-with-tie"
    elif "team is V or area is Y" in rule and "rank is at least 2" in rule:
        order="filtered-tie"
    else:
        raise ValueError("unsupported published table instruction")
    return records,operator,order


class NeuralAuthor(NumericalCell):
    """Use learned EQ, GE, MAX and MIN components, with no evaluation labels."""

    def __init__(self,seed):
        super().__init__(seed,"shared-trace")
        self.base_ref=BaseRef("neural-author-composition",VERSION,key([VERSION,self.base_ref.sha256]))

    def infer(self,observation):
        questions=loads(observation)["questions"]
        with torch.inference_mode():
            filters=self.bank("predicate")[0].softmax(-1)[:,:,1]
            reducers=self.bank("reducer")[0].softmax(-1)[:,:,1]
            return [self.compose(question,filters,reducers) for question in questions]

    def compose(self,question,filters,reducers):
        records,operator,order=parse(question)
        rows=torch.tensor(records)
        team,area,rank,tie,value=rows.T
        eq=lambda x:filters[0,x.clamp(-4,4)+4]
        ge=lambda x:filters[1,x.clamp(-4,4)+4]
        replace=lambda op,x:reducers[op,x.clamp(-4,4)+11]
        p_team,p_area=eq(team-1),eq(area-1)
        prefer=int(operator=="MIN")
        if order=="rank-with-tie":
            qualify=p_team*p_area
            gap=rank[:,None]-rank[None,:]
            at_tie=eq(gap)
            take=(1-at_tie)*replace(prefer,gap)+at_tie*replace(0,tie[:,None]-tie[None,:])
        else:
            qualify=(1-(1-p_team)*(1-p_area))*ge(rank-2)
            take=replace(prefer,tie[:,None]-tie[None,:])
        chosen=torch.cat((take,torch.full((6,1),float(reducers[prefer,23]),dtype=torch.float64)),dim=1)
        belief=vector(6,7)
        for i in range(6):
            update=qualify[i]*chosen[i]
            belief=belief*(1-update)+vector(i,7)*(belief@update)
        digits=torch.cat((value,torch.zeros(1,dtype=torch.long)))
        return distribution(belief@torch.nn.functional.one_hot(digits,4).to(torch.float64))
