import sys, types
from unittest.mock import Mock

sys.modules["dynamixel_sdk"] = types.SimpleNamespace(
    PortHandler=Mock(), PacketHandler=Mock()
)
import controller as c

c.p = Mock()
q = [c.wave(i / 80) for i in range(641)]
assert max(q) == 10 and min(q) == -10 and q[0] == q[-1] == 0
assert max(abs(a - b) for a, b in zip(q, q[1:])) == 1
d = dict(
    torque=1,
    hw=0,
    i=0,
    voltage=52,
    temp=22,
    cur=5,
    v=0,
    q=2050,
    traj=2050,
    goal=2050,
    **{k: x for a, n, k, x in c.settings},
)
c.check(d, 2050, 2050, True)
for k, v in [
    ("watch", -1),
    ("q", 2065),
    ("cur", 70),
    ("goal", 2051),
    ("hw", 1),
    ("torque", 0),
    ("temp", 40),
    ("voltage", 43),
]:
    try:
        c.check({**d, k: v}, 2050, 2050, True)
    except RuntimeError:
        continue
    raise AssertionError(k)
c.time.sleep = lambda _: None
for errors in range(4):
    c.setparam = Mock(side_effect=[TimeoutError()] * errors + [None])
    off, log = c.disarm()
    assert off == (errors < 3) and len(log) == errors
    assert all(a.args == (64, 1, 0) for a in c.setparam.call_args_list)
print("PASS")
