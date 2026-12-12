"""Cross-seed control for the k=0 U x M coupling (Claude, 2026-12-12): U from one model, M from an independently trained one.
If the cross-model OR ~= the within-model OR, the coupling lives in the ITEMS (shared difficulty), not in the model. Zero GPU."""
import json, sys, math
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
from eval_wave_v3_step3_ums_8cell import _match_step, _stats_2x2
from mycelium.wave_v3.gsm8k_mining import load_gsmb_splits
sp = load_gsmb_splits(); test = sp["TEST"] if isinstance(sp, dict) else sp.TEST
def k0(arm):
    P = json.load(open(f"results/wave_v3_step3_{arm}.json"))["test_preds"]; out=[]
    for pr,g in zip(P,test):
        out.append(_match_step(pr["prog"][0], g["prog"][0]) if pr["prog"] else None)
    return out
A = {a:k0(a) for a in ["S3_Ctrl_seed2026","S3_Ctrl_seed2027","S3_A_seed2026","S3_A_seed2027"]}
def OR(uarm, marm):
    c={(1,1):0,(1,0):0,(0,1):0,(0,0):0}
    for x,y in zip(A[uarm],A[marm]):
        if x is None or y is None: continue
        c[(x[0],y[1])]+=1
    s=_stats_2x2(c[(1,1)],c[(1,0)],c[(0,1)],c[(0,0)]); return s["n"],s["odds_ratio"],s["or_95ci"]
pairs=[("S3_Ctrl_seed2026","S3_Ctrl_seed2026"),("S3_Ctrl_seed2027","S3_Ctrl_seed2027"),
       ("S3_Ctrl_seed2026","S3_Ctrl_seed2027"),("S3_Ctrl_seed2027","S3_Ctrl_seed2026"),
       ("S3_A_seed2026","S3_A_seed2026"),("S3_A_seed2026","S3_Ctrl_seed2027"),("S3_Ctrl_seed2026","S3_A_seed2027")]
for u,m in pairs: print(f"U from {u:18s} M from {m:18s}", OR(u,m))
# U-U and M-M agreement across seeds (shared item difficulty)
for leg in (0,1):
    c={(1,1):0,(1,0):0,(0,1):0,(0,0):0}
    for x,y in zip(A["S3_Ctrl_seed2026"],A["S3_Ctrl_seed2027"]):
        if x and y: c[(x[leg],y[leg])]+=1
    print("leg",["U","M"][leg],"cross-seed OR",_stats_2x2(c[(1,1)],c[(1,0)],c[(0,1)],c[(0,0)])["odds_ratio"])
