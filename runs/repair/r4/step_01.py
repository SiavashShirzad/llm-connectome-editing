import pandas as pd
n=pd.read_feather("neurons.feather");e=pd.read_feather("edges.feather")
print(n.columns.tolist());print(n.superclass.value_counts().head(8))
print(e.w.describe())
print(e.w.abs().value_counts().head(5))
