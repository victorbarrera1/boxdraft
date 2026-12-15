# Recorded detections

These files hold real LocateAnything-3B detections (q8_0 GGUF, run by
locate-anything.cpp), copied from the `benchmarks/demo/spec_*.json` files of
[mudler/locate-anything.cpp](https://github.com/mudler/locate-anything.cpp)
and converted to the CLI's `{"detections": [...]}` output format. Only the
boxes and labels are included, not the images.

| file | image size | prompt categories |
| ---- | ---------- | ----------------- |
| `bus.json` | 812 x 1092 | person, bus |
| `coco_kitchen.json` | 644 x 448 | bottle, bowl (only bottles detected) |
| `coco_skater.json` | 644 x 504 | person, skateboard |

locate-anything.cpp is MIT licensed:
Copyright (c) 2026 Ettore Di Giacinto and the LocalAI team.
