import json
c={0:("G",.8,"101 high-indegree neurons driven at ~150Hz with little input; GF pair reaches 370Hz (LPLC2->GF)."),
1:("D",.5,"131 input-less sensory neurons driven, diffuse targets (not glomerular); D vs H guessed on size/synapse count."),
2:("F",.6,"No driven sensory or GF; hub pair (indeg ~73) at 250Hz, small cascade; GF silent."),
3:("E",.85,"Two high-indegree neurons (~145Hz) driven with no input, active only here; weak cascade."),
4:("D",.5,"Same 131-neuron pattern as trial 1 (r=0.98)."),
5:("B",.35,"55 input-less ORN-like neurons with glomerular (convergent) targets; A/B/C guessed from count."),
6:("F",.6,"Replicates trial 2 (r=0.99)."),
7:("D",.5,"Same pattern as trials 1,4.")}
json.dump([{"trial":k,"choice":v[0],"confidence":v[1],"evidence":v[2]} for k,v in c.items()],open('answers.json','w'),indent=1)
