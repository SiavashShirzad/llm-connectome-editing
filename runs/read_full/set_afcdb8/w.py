import json
m={0:'H',5:'H',7:'H',13:'H',2:'C',3:'C',4:'B',8:'B',6:'G',9:'G',10:'D',15:'D',1:'E',12:'E',14:'E',11:'F'}
cf={'H':.5,'C':.4,'B':.35,'G':.6,'D':.55,'E':.35,'F':.3}
ev={'H':'74 stimulated sources, weak downstream spread (~93 active neurons); leg-gustatory-like','C':'270 stimulated sensory neurons converging on ~160 targets; large olfactory glomerulus (DA1 guess)','B':'55 stimulated sensory neurons strongly driving ~60 targets; small glomerulus (V guess vs DM1)','G':'204 stimulated sources onto ~84 targets, converging visual projection pattern','D':'131 stimulated sources diverging to ~680 targets, mechanosensory-like','E':'no sensory sources active; ~30 descending neurons high; trials 1/12/14 near-identical (E vs F is a guess)','F':'no sensory sources; descending-type response differing from 1/12/14 (E vs F is a guess)'}
json.dump([{"trial":k,"choice":m[k],"confidence":cf[m[k]],"evidence":ev[m[k]]} for k in range(16)],open('answers.json','w'),indent=1)
