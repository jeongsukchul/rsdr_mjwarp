"""Optional check with the original rsdr_mjwarp environment, CPU only."""
import sys
from pathlib import Path
import torch
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'sim'))
from student import TrialStudent
from rsdr_mjwarp.rl.leap_icrl import TrialStudent as Original
torch.set_num_threads(1)
torch.manual_seed(42)
with torch.inference_mode():
    for f in sorted((root/'weights').glob('s*.pt')):
        s=torch.load(f,map_location='cpu',weights_only=True)
        nets=[cls(s['method']).eval() for cls in (Original,TrialStudent)]
        for n in nets:
            n.load_state_dict(s['student'])
        h=[None,None]
        for i in range(12):
            x=torch.randn(1,48)
            noise=torch.randn(1,16)
            acts=[]
            for j,n in enumerate(nets):
                z,h[j]=n.trial_condition(n.append_trial(h[j],x,torch.tensor([i%2==0])))
                acts.append(n.sample(z,None,noise=noise))
            torch.testing.assert_close(*acts,rtol=0,atol=0)
        print(f.name,'exact')
