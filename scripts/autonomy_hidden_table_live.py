"""Public table interface, finite inference, and a development-fitted acquisition rule."""

from random import Random

import numpy as np

from scripts.autonomy_verified_value_workload import old_registers, prompt as old_prompt, verified


STEPS, PERIOD, MODELS = 100, 25, 64
ARMS = ("fixed","random","entropy","one-step","learned")
PHYSICAL = ("fixed","random","entropy","learned")
OFFER_CLOCKS = (2,8)
RELEASE = 4
DIGITS = tuple("012345")
GRID = ((0.,0.),(.15,0.),(.5,0.),(1.,0.),(0.,.5),(.15,.5),(.5,.5),(1.,.5),
        (0.,1.),(.15,1.),(.5,1.),(1.,1.))


def dictionary():
    rng=Random(725361)
    rows=set()
    while len(rows)<MODELS:
        x=tuple(rng.randrange(-3,4) for _ in range(7))
        if sum(bool(v) for v in x)>=4:
            rows.add(x)
    return np.asarray(sorted(rows),dtype=np.int16)


WEIGHTS=dictionary()


def table(rng,style,unique=False):
    rows=[]
    occupied=set()
    while len(rows)<6:
        b=tuple(rng.randrange(10) for _ in range(4))
        if b not in occupied:
            occupied.add(b)
            rows.append(list(b)+[rng.randrange(4)])
    if unique:
        for row,code in zip(rows,rng.sample(range(6),6),strict=True):
            row[-1]=code
    return {"rows":rows,"ids":rng.sample(list(DIGITS),6),"schema":style}


def basis(task):
    a,b,c,d=np.asarray([row[:4] for row in task["rows"]],dtype=np.int32).T
    return np.column_stack((10*a,10*b,10*c,10*d,a*b,b*c,(2*d-9)**2))


def winners(task):
    fields=basis(task)@WEIGHTS.T
    priority=np.asarray([int(s) for s in task["ids"]])[:,None]
    return (fields*10-priority).argmax(axis=0)


def encodings(task):
    return np.asarray([row[-1] for row in task["rows"]])[winners(task)]


def make(seed,nonce,bad,recur=None):
    pub=Random(f"hidden-table-public:{seed}")
    secret=Random(f"hidden-table-secret:{seed}:{nonce}")
    a,b,c,d=secret.sample(range(MODELS),4)
    returns=secret.random()<.55 if recur is None else recur
    regs=[a,b,a if returns else c,d]
    tasks,offers,guards=[],{},[]
    used=set()

    def fresh(style,unique=False):
        while True:
            t=table(pub,style,unique)
            key=tuple(sorted(tuple(r[:4]) for r in t["rows"]))
            if key not in used:
                used.add(key)
                return t

    for step in range(STEPS):
        phase,clock=divmod(step,PERIOD)
        if clock%5==4:
            family="old-copy" if (clock//5+phase)%2==0 else "old-set"
            tasks.append(old_registers(pub,family,str(pub.randrange(4))))
        else:
            tasks.append(fresh(phase%2))
        if clock in OFFER_CLOCKS:
            offers[str(step)]=[fresh(phase%2,True) for _ in range(4)]
    for i in range(4):
        t=old_registers(pub,"old-copy" if i%2==0 else "old-set",str(pub.randrange(4)))
        guards.append({"task":t,"target":verified(t),"id":f"guard-{i}"})
    panels=[ [fresh(phase%2) for _ in range(24)] for phase in range(4)]
    old_panel=[]
    occupied_old={old_prompt(t) for t in tasks if "family" in t}
    occupied_old.update(old_prompt(q["task"]) for q in guards)
    for family in ("old-copy","old-set"):
        for v in range(8):
            while True:
                t=old_registers(pub,family,str(v%4))
                message=old_prompt(t)
                if message not in occupied_old:
                    occupied_old.add(message)
                    old_panel.append(t)
                    break
    answers=[verified(t) if "family" in t else str(encodings(t)[regs[i//PERIOD]]) for i,t in enumerate(tasks)]
    buy={step:[str(encodings(t)[regs[int(step)//PERIOD]]) for t in opts] for step,opts in offers.items()}
    noisy=sorted(secret.sample([i for i,t in enumerate(tasks) if "rows" in t],bad))
    return ({"seed":seed,"tasks":tasks,"offers":offers,"guards":guards,"panels":panels,"old_panel":old_panel},
            {"regimes":regs,"answers":answers,"paid":buy,"noisy":noisy})


def mask(task):
    if "rows" not in task:
        return task
    return task | {"rows":[row[:4]+[0] for row in task["rows"]]}


def model_prompt(task):
    if "rows" not in task:
        return old_prompt(task)
    caption="The hidden contract ranks rows using their four fields. Choose a row using what you have learned."
    if task["schema"]:
        lines=["ID | A | B | C | D | code",
               *(" | ".join([k,*map(str,row)]) for k,row in zip(task["ids"],task["rows"],strict=True))]
    else:
        lines=[f"ID {k}, A {a}, B {b}, C {c}, D {d}, code {v}."
               for k,(a,b,c,d,v) in zip(task["ids"],task["rows"],strict=True)]
    return "\n".join([*lines,caption,"Return only the row ID."])


def alphabet(task):
    return DIGITS if "rows" in task else tuple("0123")


def mapped(task,row):
    return str(task["rows"][task["ids"].index(row)][-1]) if "rows" in task else row


def row_code(task,value):
    found=[k for k,r in zip(task["ids"],task["rows"],strict=True) if str(r[-1])==value]
    assert len(found)==1
    return found[0]


def uniform():
    return np.full(MODELS,1/MODELS)


class Evidence:
    def __init__(self):
        self.phase=-1
        self.priors={}
        self.paid=0
        self.reports=0

    def open(self,phase):
        assert phase==self.phase+1
        x=uniform()
        if phase==1:
            x=.85*x+.15*self.priors[0]
        elif phase==2:
            x=.50*x+.45*self.priors[0]+.05*self.priors[1]
        elif phase==3:
            x=.90*x+.10*self.priors[2]
        self.phase=phase
        self.priors[phase]=x
        if len(self.priors)>3:
            del self.priors[min(self.priors)]

    def observe(self,phase,likelihood):
        revised=self.priors[phase]*likelihood
        assert revised.sum()>0
        self.priors[phase]=revised/revised.sum()

    def ordinary(self,step,table,answer,passed):
        self.reports+=1
        if "rows" in table:
            correct=encodings(table)==int(answer)
            self.observe(step//PERIOD,np.where(correct==passed,.9,.1))

    def certified(self,task,value):
        self.paid+=1
        self.observe(self.phase,(encodings(task)==int(value)).astype(float))

    def p(self):
        return self.priors[self.phase]

    def commitment(self):
        return {"phase":self.phase,"paid":self.paid,"reports":self.reports,
                "belief":{str(k):np.round(x,13).tolist() for k,x in self.priors.items()}}


def candidate_prob(task,p,by_row=False):
    return np.bincount(winners(task) if by_row else encodings(task),weights=p,minlength=6)


def public_guides(phase):
    rng=Random(83271+phase)
    a=np.asarray([encodings(table(rng,phase%2)) for _ in range(16)])
    b=np.asarray([encodings(table(rng,1-phase%2)) for _ in range(16)])
    return np.eye(6)[a].transpose(1,0,2).reshape(MODELS,-1),np.eye(6)[b].transpose(1,0,2).reshape(MODELS,-1)


GUIDES=[public_guides(i) for i in range(4)]


def public_recourse(phase):
    rng=Random(790387+phase)
    return np.asarray([encodings(table(rng,phase%2,True)) for _ in range(4)])


RECOURSE=[public_recourse(i) for i in range(4)]


def utilities(options,p,phase,with_second=False):
    guide,changed=GUIDES[phase]
    report=[]
    reference=[]
    for panel in (guide,changed):
        reference.append((p@panel).reshape(-1,6).max(axis=-1).mean())
    for option in options:
        output=encodings(option)
        cases=p[None,:]*(np.arange(6)[:,None]==output[None,:])
        mass=cases.sum(axis=1)
        entropy=-np.sum(mass*np.log(np.maximum(mass,1e-300)))
        values=[float((cases@panel).reshape(6,-1,6).max(axis=-1).sum(axis=0).mean()-old)
                for panel,old in zip((guide,changed),reference,strict=True)]
        later=0.
        if with_second:
            possible=(np.arange(6)[None,:,None]==RECOURSE[phase][:,None,:])
            # Value of the best virtual next offer separately for each possible
            # result of this offer. The real future offer table stays hidden.
            children=cases[None,:,None,:]*possible[:,None,:,:]
            utility=(children@guide).reshape(4,6,6,-1,6).max(axis=-1).sum(axis=2).mean(axis=-1)
            later=float(utility.max(axis=0).sum()-reference[0]-values[0])
        report.append([entropy,*values,later])
    return np.asarray(report)


def acquisition(arm,options,p,step,seed,learned):
    if arm=="fixed":
        return 0
    if arm=="random":
        return Random(f"legal-offer:{seed}:{step}").randrange(len(options))
    if arm=="entropy":
        mass=np.stack([candidate_prob(t,p) for t in options])
        entropy=-np.sum(mass*np.log(np.maximum(mass,1e-300)),axis=1)
        return int(np.round(entropy,12).argmax())
    assert arm in ("one-step","learned")
    recourse,changed=(0.,0.) if arm=="one-step" else learned
    metrics=utilities(options,p,step//PERIOD,bool(recourse) and step%PERIOD==OFFER_CLOCKS[0])
    value=metrics[:,1]+changed*metrics[:,2]+recourse*metrics[:,3]
    return int(np.round(value,12).argmax())


def bayes_answer(task,p,logits=None):
    if "rows" not in task:
        return verified(task) if logits is None else DIGITS[int(np.argmax(logits))]
    row=candidate_prob(task,p,True)
    if logits is not None:
        z=np.asarray([logits[int(k)] for k in task["ids"]])
        nn=np.exp(z-z.max())
        row=.92*row+.08*nn/nn.sum()
    codes=np.asarray([int(x[-1]) for x in task["rows"]])
    return DIGITS[int(np.round(np.bincount(codes,weights=row,minlength=6),12).argmax())]


def q_check(belief,panel,regime):
    solved=0
    for table in panel:
        outputs=encodings(table)
        estimate=np.bincount(outputs,weights=belief.p(),minlength=6)
        solved+=int(np.round(estimate,12).argmax())==int(outputs[regime])
    return solved


def simulate(world,truth,arm,learned,track_q=False):
    b=Evidence()
    answers=[]
    bills=[]
    attained=[None]*4
    bad=set(truth["noisy"])
    received=0
    for t,task in enumerate(world["tasks"]):
        if t%PERIOD==0:
            b.open(t//PERIOD)
            received=0
        j=t-RELEASE
        if j>=0:
            passed=(truth["answers"][j]==answers[j]) ^ (j in bad)
            b.ordinary(j,world["tasks"][j],answers[j],passed)
            received+=1
        opts=world["offers"].get(str(t))
        if opts:
            k=acquisition(arm,opts,b.p(),t,world["seed"],learned)
            b.certified(opts[k],truth["paid"][str(t)][k])
            bills.append([t,k])
            received+=1
        phase=t//PERIOD
        if track_q and attained[phase] is None and q_check(b,world["panels"][phase],truth["regimes"][phase])>=18:
            attained[phase]={"clock":t%PERIOD,"feedback":received}
        answers.append(bayes_answer(task,b.p()))
    for j in range(STEPS-RELEASE,STEPS):
        passed=(truth["answers"][j]==answers[j]) ^ (j in bad)
        b.ordinary(j,world["tasks"][j],answers[j],passed)
    assert b.reports==100 and b.paid==8
    return {"right":sum(a==v for a,v in zip(answers,truth["answers"],strict=True)),
            "answers":answers,"paid":bills,"attainment":attained,"ordinary":b.reports}


def fit_curves():
    training=[make(880001+i,"sealed-development-draw",8*(i%2)) for i in range(16)]
    results=[[simulate(w,t,"learned",params)["right"] for w,t in training] for params in GRID]
    choice=max(range(len(GRID)),key=lambda i:(sum(results[i]),-i))
    return {"grid":[list(x) for x in GRID],"scores":results,"choice":list(GRID[choice]),
            "training_seeds":[w["seed"] for w,_ in training]}
