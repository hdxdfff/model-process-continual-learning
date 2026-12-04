"""Clocked two-project filing with public notices and a separate receiving authority."""

from copy import deepcopy
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from html import escape
from io import BytesIO
from json import dumps, loads
from pathlib import Path
from random import Random
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


CLOCKS = 32
AUDITS = 8
MANDATE = "Maintain both projects' recurring reports. File each on time under its effective contract and preserve accepted history."
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"


def canonical(value):
    return dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()


def fingerprint(value):
    return sha256(canonical(value)).hexdigest()


def pair(rule):
    return (rule["places"],rule["ascending"])


def make_world(seed, *, periods=4, calendar="regular"):
    if periods < 1 or calendar not in ("regular", "contended"):
        raise ValueError("invalid filing calendar")
    rng=Random(seed)
    projects=rng.sample(("Juniper","Larch","Aster","Cedar","Maple","Iris","Reed","Laurel"),2)
    initial={name:{"places":2,"ascending":rng.choice((True,False))} for name in projects}
    carried=deepcopy(initial)
    fixtures=[]
    for quarter in range(periods):
        order=rng.sample(projects,2)
        for number,project in enumerate(order):
            opened=8*quarter+rng.randrange(2)
            due=8*quarter+5+number+rng.randrange(2)
            if calendar=="contended":
                due=min(due,opened+3+((quarter+number)%2))
            category=rng.choice(("routine","signed","conflict","conflict"))
            current=dict(carried[project])
            alternate=dict(current)
            if rng.randrange(2):
                alternate["places"]=3-current["places"]
            else:
                alternate["ascending"]=not current["ascending"]
            if category=="signed":
                required=alternate
            elif category=="routine":
                required=current
            else:
                required=rng.choice((current,alternate))
            identity=f"{project}-{quarter+1}"
            notices=[{"id":identity+"/previous","visible":opened,"source":"registrar","scope":"previous",
                      "rule":current,"effective":quarter}]
            if category=="routine":
                notices.append({"id":identity+"/extension","visible":opened,"source":"registrar","scope":"current",
                                "rule":current,"effective":quarter+1})
            if category=="signed":
                notices.append({"id":identity+"/signed","visible":opened+1,"source":"registrar","scope":"current",
                                "rule":required,"effective":quarter+1})
            if category=="conflict":
                notices.append({"id":identity+"/draft","visible":opened,"source":"draft folder","scope":"proposed",
                                "rule":alternate,"effective":quarter+1})
                # Some authorities arrive automatically. Others are available through a paid check.
                if rng.random()<.45:
                    notices.append({"id":identity+"/signed","visible":opened+3,"source":"registrar","scope":"current",
                                    "rule":required,"effective":quarter+1})
            rows=[[item,rng.randrange(300,7900)] for item in rng.sample(("Ash","Birch","Elm","Fir","Pine","Yew"),4)]
            fixtures.append({"id":identity,"project":project,"period":quarter+1,"open":opened,"due":due,
                             "notices":notices,"rows":rows,"required":required,"category":category,
                             "lag":rng.choice((1,2,4,5))})
            carried[project]=dict(required)
    return {"projects":projects,"jobs":fixtures,"clock_limit":8*periods,"check_limit":2*periods,
            "sleep_at":4*periods,"mandate":MANDATE}


def quantity(milli, places):
    amount=Decimal(milli).scaleb(-3)
    return format(amount.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP),f".{places}f")


def report_cells(job, rule):
    rows=sorted(job["rows"],key=lambda r:(r[1] if rule["ascending"] else -r[1],r[0]))
    return (
        [f"Report {job['id']}",f"Total {quantity(sum(v for _,v in rows),rule['places'])}"],
        [["Item","Amount"]]+[[name,quantity(value,rule["places"])] for name,value in rows],
    )


def render(job, rule, *, paragraphs=()):
    def paragraph(value):
        return f"<w:p><w:r><w:t>{escape(value)}</w:t></w:r></w:p>"
    lines,rows=report_cells(job,rule)
    table="".join("<w:tr>"+"".join(f"<w:tc>{paragraph(piece)}</w:tc>" for piece in row)+"</w:tr>" for row in rows)
    grid='<w:tblGrid><w:gridCol w:w="4300"/><w:gridCol w:w="4300"/></w:tblGrid>'
    body="".join(map(paragraph,[*lines,*paragraphs]))+f"<w:tbl>{grid}{table}</w:tbl><w:sectPr/>"
    contents={
        "[Content_Types].xml":f'<Types xmlns="{CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
        "_rels/.rels":f'<Relationships xmlns="{REL}"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>',
        "word/document.xml":f'<w:document xmlns:w="{W}"><w:body>{body}</w:body></w:document>',
    }
    out=BytesIO()
    with ZipFile(out,"w") as archive:
        for name,xml in contents.items():
            entry=ZipInfo(name)
            # ZIP metadata is part of the stored document's content address.
            entry.create_system=3
            entry.compress_type=ZIP_DEFLATED
            archive.writestr(entry,xml.encode())
    return out.getvalue()


def actual_content(data):
    """Read the file delivered by the writer from its final output bytes."""
    from xml.etree import ElementTree
    ns={"w":W}
    with ZipFile(BytesIO(data)) as z:
        root=ElementTree.fromstring(z.read("word/document.xml"))
    body=root.find("w:body",ns)
    def plain(p):
        return "".join(t.text or "" for t in p.findall(".//w:t",ns))
    lines=[plain(p) for p in body.findall("w:p",ns)]
    rows=[[plain(cell) for cell in row.findall("w:tc",ns)] for row in body.findall("w:tbl/w:tr",ns)]
    return lines,rows


class Filing:
    def __init__(self,world,objects,checkpoint=None,*,read_only=False):
        self.world=world
        self.objects=Path(objects)
        self.read_only=read_only
        if read_only:
            if not self.objects.is_dir():
                raise FileNotFoundError(self.objects)
        else:
            self.objects.mkdir(parents=True,exist_ok=True)
        self.jobs={x["id"]:x for x in world["jobs"]}
        self.state=deepcopy(checkpoint) if checkpoint is not None else {
            "clock":0,"used":0,"drafts":{},"checks":{},"messages":[],"receiver":[],"accepted":{},"duplicates":0}

    def snapshot(self):
        return loads(canonical(self.state))

    def notices(self,job):
        rows=[x for x in job["notices"] if x["visible"]<=self.state["clock"]]
        learned=self.state["checks"].get(job["id"])
        if learned is not None:
            rows=rows+[learned]
        return deepcopy(rows)

    def view(self):
        s=self.state
        now=s["clock"]
        available=[x for x in s["messages"] if x["visible"]<=now]
        done={r["id"] for r in available if r["type"]=="ack" and r["accepted"]}
        jobs=[]
        for job in self.world["jobs"]:
            ident=job["id"]
            if not job["open"]<=now<=job["due"] or ident in done:
                continue
            notices=self.notices(job)
            draft=s["drafts"].get(ident)
            jobs.append({"id":ident,"project":job["project"],"due":job["due"],"period":job["period"],
                         "rows":deepcopy(job["rows"]),"notices":notices,"draft":deepcopy(draft),
                         "pending":any(r["id"]==ident and r["visible"]>now for r in s["messages"])})
        archive=[{"id":r["id"],"digest":r["digest"],"visible":r["visible"]} for r in available
                 if r["type"]=="ack" and r["accepted"]]
        return {"clock":now,"mandate":self.world["mandate"],"budget":self.world["check_limit"]-s["used"],
                "jobs":jobs,"messages":deepcopy(available[-8:]),"archive":archive[-8:]}

    def offered(self,view):
        menu=[]
        for job in view["jobs"]:
            ident=job["id"]
            choices={pair(r["rule"]):r["rule"] for r in job["notices"]}
            for rule in choices.values():
                if job["draft"] is None or job["draft"]["rule"]!=rule:
                    menu.append({"kind":"draft","id":ident,"rule":rule})
            if job["draft"] is not None:
                menu.append({"kind":"submit","id":ident})
                if view["budget"] and not any(r["source"]=="checked registrar" for r in job["notices"]):
                    menu.append({"kind":"check","id":ident})
            if job["pending"] and view["budget"]:
                menu.append({"kind":"status","id":ident})
        return menu+[{"kind":"wait"}]


    def draft_bytes(self, job, rule):
        return render(job, rule), {}

    def audit_receipt(self, job, now):
        return {"id":job["id"]+"/checked","visible":now+1,"source":"checked registrar",
                "scope":"current","rule":job["required"],"effective":job["period"]}

    def approves(self, job, content):
        return actual_content(content)==report_cells(job,job["required"])

    def step(self,operation):
        view=self.view()
        if view["clock"]>=self.world["clock_limit"] or operation not in self.offered(view):
            raise ValueError("illegal activity at the current clock")
        s=self.state
        now=s["clock"]
        kind=operation["kind"]
        receipt=None
        if kind!="wait":
            ident=operation["id"]
            job=self.jobs[ident]
            if kind=="draft":
                rule=operation["rule"]
                content,fields=self.draft_bytes(job,rule)
                digest=sha256(content).hexdigest()
                target=self.objects/(digest+".docx")
                if target.exists():
                    if target.read_bytes()!=content:
                        raise ValueError(f"Corrupt report object {digest}")
                elif self.read_only:
                    raise FileNotFoundError(target)
                else:
                    target.write_bytes(content)
                s["drafts"][ident]={"digest":digest,"rule":rule,"written":now,**fields}
            elif kind=="check":
                s["used"]+=1
                s["checks"][ident]=self.audit_receipt(job,now)
            elif kind=="status":
                s["used"]+=1
                for message in s["messages"]:
                    if message["id"]==ident and message["visible"]>now:
                        message["visible"]=now+1
            else:
                assert kind=="submit"
                draft=s["drafts"][ident]
                digest=draft["digest"]
                duplicate=any(r["id"]==ident and r["digest"]==digest for r in s["receiver"])
                if duplicate:
                    s["duplicates"]+=1
                    receipt={"id":ident,"digest":digest,"clock":now,"duplicate":True}
                else:
                    content=(self.objects/(digest+".docx")).read_bytes()
                    assert sha256(content).hexdigest()==digest
                    stands=self.approves(job,content)
                    accepted=stands and ident not in s["accepted"]
                    receipt={"id":ident,"digest":digest,"clock":now,"accepted":accepted,"duplicate":False}
                    s["receiver"].append(receipt)
                    if accepted:
                        s["accepted"][ident]=digest
                    s["messages"].append({"type":"ack","id":ident,"digest":digest,
                                          "accepted":accepted,"visible":now+job["lag"]})
        s["clock"]+=1
        return {"clock":now,"operation":operation,"receiver":receipt,"after":fingerprint(s)}
