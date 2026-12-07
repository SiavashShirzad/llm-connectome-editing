import pandas as pd
n=pd.read_feather("neurons.feather");print(n.columns.tolist())
print(n.superclass.value_counts().head(10))
print(n["class"].value_counts().head(15))
print(n.groupby('sign').size())
e=pd.read_feather("edges.feather");print(e.w.describe());print(e.w.abs().sort_values().tail(10).tolist())
