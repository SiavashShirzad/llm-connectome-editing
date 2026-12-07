import pandas as pd
n=pd.read_feather('neurons.feather')
m=n[n['class']=='MBON']
print(m[m.type.isin(['MBON11','MBON12','MBON15','MBON16','MBON17','MBON18','MBON19'])].iloc[:,[1,6,7,8,9]].to_string())
