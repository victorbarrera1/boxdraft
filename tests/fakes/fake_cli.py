"""Stand-in for locate-anything-cli: same arguments, canned output.

Writes ``{"detections": [...]}`` to --output and appends its argv to the file in
FAKE_CLI_LOG. Images named "broken*" and models named "invalid*" make it exit 1
with the same messages as the real CLI.
"""

import json
import os
import sys

args = sys.argv[1:]
opts = dict(zip(args[1::2], args[2::2], strict=False))
if os.environ.get("FAKE_CLI_LOG"):
    with open(os.environ["FAKE_CLI_LOG"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps(args) + "\n")
if args[0] != "detect":
    sys.exit(2)
if "invalid" in opts["--model"]:
    print("error: failed to load model " + opts["--model"], file=sys.stderr)
    sys.exit(1)
if "broken" in opts["--input"]:
    print("error: failed to load image", file=sys.stderr)
    sys.exit(1)
dets = [{"label": "person", "box": [10.0, 20.0, 50.0, 90.0]}]
with open(opts["--output"], "w", encoding="utf-8") as fh:
    json.dump({"detections": dets}, fh)
