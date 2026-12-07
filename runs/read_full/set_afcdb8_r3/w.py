import json
m={}
def s(ts,c,conf,ev):
    for t in ts:m[t]=dict(trial=t,choice=c,confidence=conf,evidence=ev)
s([0,5,7,13],'B',0.35,'74 input-free neurons driven at 150 Hz, weak propagation (14% of targets active); olfactory-type targets overlapping groups A/C; B vs A/C assigned by size/strength guess')
s([4,8],'A',0.4,'55 input-free driven neurons, strong propagation to shared olfactory targets (81% active); small glomerulus-sized set')
s([6,9],'C',0.35,'204 input-free driven neurons whose targets overlap the other olfactory groups; largest olfactory-like set')
s([2,3],'D',0.5,'270 input-free driven neurons with a private target set (no overlap with olfactory groups), broad mid-level activation')
s([10,15],'H',0.55,'131 input-free neurons, many (683) distinct targets with diffuse low in-degree, no overlap with olfactory sets, consistent with leg gustatory/VNC-like')
s([11],'E',0.3,'Descending-type stimulation (stim neurons receive input); 2 exclusive driven neurons plus overlap with the other descending condition; E vs F is a guess')
s([1,12,14],'F',0.3,'Three near-identical trials (r>0.97) with driven neurons receiving input (descending-type); E vs F is a guess')
json.dump([m[k] for k in range(16)],open('answers.json','w'),indent=1)
