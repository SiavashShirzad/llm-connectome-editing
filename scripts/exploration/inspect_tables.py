# Print the columns and first rows of the connectome tables.
# Run from the scripts folder: PYTHONPATH=. python exploration/inspect_tables.py
import sys, pyarrow.feather as pf, pandas as pd

d = sys.argv[1]
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
for f in [
    "body-annotations-male-cns-v1.0-minconf-0.5.feather",
    "body-neurotransmitters-male-cns-v1.0.feather",
    "connectome-weights-male-cns-v1.0-minconf-0.5.feather",
]:
    t = pf.read_table(f"{d}/{f}")
    print("==", f, t.num_rows, "rows")
    print(t.schema.to_string(show_schema_metadata=False)[:3000])
    print(t.slice(0, 3).to_pandas().T.to_string()[:2500])
