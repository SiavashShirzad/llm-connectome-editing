# Measure folder sizes in the public data bucket.
# Run from the scripts folder: PYTHONPATH=. python exploration/bucket_size.py
import json, sys, urllib.request, urllib.parse

A = "https://storage.googleapis.com/storage/v1/b/flyem-male-cns/o"
for pre in sys.argv[2:]:
    n = sz = pages = 0
    tok = None
    capped = ""
    while True:
        q = {"prefix": pre, "maxResults": 1000, "fields": "items(size),nextPageToken"}
        if tok:
            q["pageToken"] = tok
        j = json.load(urllib.request.urlopen(A + "?" + urllib.parse.urlencode(q), timeout=60))
        it = j.get("items", [])
        n += len(it)
        sz += sum(int(o["size"]) for o in it)
        pages += 1
        tok = j.get("nextPageToken")
        if not tok:
            break
        if pages >= int(sys.argv[1]):
            capped = " (CAPPED, more remain)"
            break
    print(f"{pre:70s} {n:>9d} files {sz/1e9:10.2f} GB{capped}", flush=True)
