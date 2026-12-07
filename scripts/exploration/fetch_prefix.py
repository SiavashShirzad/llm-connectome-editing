"""List a public GCS prefix and download it with aria2c, mirroring the bucket layout under dest."""

import json, subprocess, sys, urllib.request, urllib.parse, os

dest, prefixes = sys.argv[1], sys.argv[2:]
A = "https://storage.googleapis.com/storage/v1/b/flyem-male-cns/o"
lst = os.path.join(dest, ".aria2-input.txt")
n = sz = 0
with open(lst, "w") as f:
    for pre in prefixes:
        tok = None
        while True:
            q = {"prefix": pre, "maxResults": 1000, "fields": "items(name,size),nextPageToken"}
            if tok:
                q["pageToken"] = tok
            j = json.load(urllib.request.urlopen(A + "?" + urllib.parse.urlencode(q), timeout=120))
            for o in j.get("items", []):
                if o["name"].endswith("/"):
                    continue
                f.write(
                    "https://storage.googleapis.com/flyem-male-cns/%s\n  out=%s\n"
                    % (urllib.parse.quote(o["name"]), o["name"])
                )
                n += 1
                sz += int(o["size"])
            tok = j.get("nextPageToken")
            if not tok:
                break
        print(f"listed {pre}: running total {n} files, {sz/1e9:.2f} GB", flush=True)
r = subprocess.run(
    [
        "aria2c",
        "-i",
        lst,
        "-d",
        dest,
        "-j",
        "32",
        "-x",
        "4",
        "-c",
        "--auto-file-renaming=false",
        "--console-log-level=error",
        "--summary-interval=0",
        "--download-result=hide",
    ]
)
print("aria2c exit", r.returncode)
