"""Decompose the earlier blinded reviewer error with its sealed input predictions."""

from argparse import ArgumentParser
from math import fsum
from pathlib import Path

from scripts.capture_autonomy_v2_authored_filings import EXPERTS
from scripts.run_autonomy_v2_authored_filings import forecast_value
from scripts.run_autonomy_v2_direct_duties import digest, read, save


def components(pairs):
    n=len(pairs)
    predicted=fsum(q for q,_ in pairs)/n
    reality=fsum(y for _,y in pairs)/n
    total=fsum((q-y)**2 for q,y in pairs)/n
    shift=(predicted-reality)**2
    centered=fsum((q-y-predicted+reality)**2 for q,y in pairs)/n
    assert abs(total-shift-centered)<1.e-12
    return {"rows":n,"average_forecast":round(predicted,12),"correct_rate":round(reality,12),
            "brier":round(total,12),"mean_error_squared":round(shift,12),"centered_error":round(centered,12)}


def decompose(root):
    known=[row for row in read(root/"development.json") if row["split"]=="calibration"]
    gate=root/"development-gate"
    sealed=read(gate/"sealed.json")
    test=root/"filings"/"summary.json"
    score=read(test)
    sets={"historical_gate":{},"independent_history":{}}
    for mode,key in (("frozen","raw"),("learned","own")):
        forecasts={}
        for a in EXPERTS:
            asset=gate/f"{mode}-{a}.json"
            assert digest(asset)==sealed["outputs"][asset.name]
            forecasts[a]=[r for b in read(asset) for r in b["rows"]]
        develop=[(forecast_value(forecasts[row["author"]][i]),row["target"]) for i,row in enumerate(known)]
        held=[(row["p"][key],row["correct"]) for row in score["forecasts"]]
        sets["historical_gate"][mode]=components(develop)
        sets["independent_history"][mode]=components(held)
    current=sets["independent_history"]["learned"]
    before=sets["independent_history"]["frozen"]
    delta=current["brier"]-before["brier"]
    amount=current["mean_error_squared"]-before["mean_error_squared"]
    assert delta>0
    return sets | {"held_brier_increase":round(delta,12),"increase_from_mean_error":round(amount,12),
                   "share_of_increase_from_mean_error":round(amount/delta,12),
                   "original_score":digest(test),"original_gate":digest(gate/"sealed.json")}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--replay",action="store_true")
    a=parser.parse_args()
    actual=decompose(a.baseline)
    if a.replay:
        assert read(a.output)==actual
    else:
        save(a.output,actual)
    print(actual,flush=True)
