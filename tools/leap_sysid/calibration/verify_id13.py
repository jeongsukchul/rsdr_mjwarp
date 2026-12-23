"""Run with python -B verify_id13.py. Reads saved logs only."""
import csv
import json
import math
import statistics as st
from pathlib import Path
from leap_id13 import decode, preview_goal13, RAD, LOW, HIGH, LIMITS

root = Path(__file__).resolve().parents[1] / "archive/initial/sysid"
base = json.loads((root / "baseline_20261222_230302.json").read_text())
motor = next(x for x in base["motors"] if x["id"] == 13)
assert (motor["model"], motor["mode"], motor["drive"], motor["offset"]) == (1240,5,0,0)

def samples(name):
    with (root / (name + ".csv")).open() as f:
        return [(float(r["end_s"]), int(r["q13"]), int(r["v13"]))
                for r in csv.DictReader(f) if r["rc"] == "0"]

def pose(name, start, end):
    c = [x for t,x,v in samples(name) if start <= t < end]
    return dict(count=st.median(c), degrees=math.degrees(decode(13, int(st.median(c)))),
                std_deg=st.pstdev(c)*360/4096)

perp = pose("thumb_perpendicular_20261223_000207",20,31)
parallel = pose("thumb_parallel_20261223_000054",20,25)
assert 0 <= perp["degrees"] < 15 and 75 < parallel["degrees"] < 105
data = samples("thumb_axl_20261222_235047")
rates = []
for j in range(5,len(data)-5):
    t0,c0,_ = data[j-5]
    t1,c1,_ = data[j+5]
    if t1-t0 < .06 and abs(c1-c0) >= 10:
        rates.append(((decode(13,c1)-decode(13,c0))/(t1-t0),data[j][2]))
corr = st.correlation(*zip(*rates))
assert corr > .9 and min(x for x,v in rates)<0<max(x for x,v in rates)
for i in range(16):
    if i != 13:
        assert all(decode(i,x) == (x-2048)*RAD for x in range(4096))
n = 0
for origin in (-4096,0,4096):
    last = None
    for c in range(LOW,HIGH+1):
        goal = preview_goal13(c*RAD,present_count=origin+38)
        assert goal == origin+c and decode(13,goal) == c*RAD
        assert int.from_bytes(goal.to_bytes(4,"little",signed=True),"little",signed=True)==goal
        assert last is None or goal == last+1
        last=goal
        n+=1
for current,goal in [(4095,4097),(1,-1),(-1,1),(4097,4095)]:
    assert preview_goal13(decode(13,goal),present_count=current)==goal
for angle,current in [(-.35,0),(2.1,0),(math.nan,0),(0,1702),(0,-262),(0,1048576)]:
    try:
        preview_goal13(angle,present_count=current)
    except ValueError:
        continue
    raise AssertionError((angle,current))
errors=[]
for i in range(10001):
    target=LIMITS[0]+(LIMITS[1]-LIMITS[0])*(i/10000)
    goal=preview_goal13(target,present_count=38)
    assert LIMITS[0]<=decode(13,goal)<=LIMITS[1]
    errors.append(abs(math.degrees(target-decode(13,goal))))
assert max(errors)<360/4096
print(json.dumps(dict(perpendicular=perp,parallel=parallel,delta_deg=parallel["degrees"]-perp["degrees"],
    moving_windows=len(rates),velocity_correlation=corr,
    out_of_model=sum(not LIMITS[0]<=decode(13,c)<=LIMITS[1] for t,c,v in data),
    total=len(data),tick_tests=n,max_error_deg=max(errors),
    preview_at_38={deg:preview_goal13(math.radians(deg),present_count=38) for deg in (-10,0,45,90)}),indent=2))
