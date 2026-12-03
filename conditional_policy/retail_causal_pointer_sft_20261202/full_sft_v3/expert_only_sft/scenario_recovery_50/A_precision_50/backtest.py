"""Run the locked model with the original replay engine, then audit returned fills."""
import argparse
import json
import numpy as np
import torch
from components import OUT, PREVIOUS, fit
from precision_policy import PrecisionPolicy
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError, reset_tzpath
try:
    ZoneInfo("America/New_York")
except ZoneInfoNotFoundError:
    reset_tzpath([str(OUT.parent/"runtime/deps/tzdata/zoneinfo")])
from continuous import runner
from extras import replay
from account_days import measure

def full():
    with torch.inference_mode():
        runner.main(policy_factory=lambda _:PrecisionPolicy(),output_dir=OUT,code_dtype="i8",
                    set_grid=lambda p,t,n:p.set_grid(np.arange(n),[t]))
    run=json.loads((OUT/"run.json").read_text())
    run.update(arm="A_precision_50",validation_rule=json.loads((OUT/"lock.json").read_text())["rule"],
               dependencies={k:fit.digest(OUT/k) for k in ("lock.json","router.pt","assets.pt","weight.pt")})
    (OUT/"run.json").write_text(json.dumps(run,indent=2))
    import audit_result
    # The accounting check uses its mode as a folder name under HERE.
    audit_result.HERE=OUT.parent
    audit_result.audit(OUT.name)
    from verify_policy import main as verify
    verify(policy_factory=lambda _:PrecisionPolicy(),folder=OUT,set_grid=lambda p,ids,steps:p.set_grid(ids,steps))

class DayPolicy(PrecisionPolicy):
    def one(self,market,weights,hist,slot,empty=False):
        self.set_grid(np.arange(len(weights)),[slot])
        return super().one(market,weights,hist,slot,empty)

@torch.inference_mode()
def day():
    tape=fit.Tape();d=fit.open_native("test",tape);ids=np.arange(len(d))
    result=replay.simulate(DayPolicy(),d,tape.panel,"natural",ids,np.full(len(d),-1))
    summary=measure(result)
    old=json.loads((PREVIOUS/"day_test.json").read_text())["map"]
    (OUT/"day_comparison.json").write_text(json.dumps(dict(map=old,precision=summary),indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("kind",choices=["day","full"]);arg=ap.parse_args()
    if arg.kind=="day":day()
    else:full()

