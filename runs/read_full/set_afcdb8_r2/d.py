import json
m={0:'B',5:'B',7:'B',13:'B',2:'H',3:'H',4:'A',8:'A',6:'G',9:'G',10:'D',15:'D',1:'F',12:'F',14:'F',11:'E'}
cf={'B':.55,'H':.8,'A':.8,'G':.8,'D':.7,'F':.4,'E':.4}
ev={'B':'74 stimulated source neurons, almost no downstream spread (~95 active); B vs C is a guess favouring weak CO2 pathway',
'H':'270 stimulated source neurons with low out-degree, broad spread','A':'55 stimulated source neurons, matching DM1 ORN count',
'G':'204 stimulated source neurons, matching LPLC2 count','D':'131 stimulated high-out-degree source neurons (JO-E)',
'F':'Non-source (descending) stimulation; trials 1,12,14 form one cluster; E vs F is a guess','E':'Non-source descending stimulation, distinct cluster from 1/12/14; guess'}
json.dump([{"trial":k,"choice":m[k],"confidence":cf[m[k]],"evidence":ev[m[k]]} for k in range(16)],open('answers.json','w'),indent=1)
