"""Export only position and attitude samples from the five simulated target-reaching runs."""
import csv
import json
import math
from pathlib import Path
import sys

tracks = []
for episode in range(5):
    with (Path(sys.argv[1]) / f'rollout_ep{episode:02}.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 300 and rows[-1]['truncated'] == 'True'
    track = []
    for step, row in enumerate(rows):
        assert int(row['step']) == step and abs(float(row['time']) - step * .02) < 1e-6
        assert [float(row['target_' + axis]) for axis in 'xyz'] == [0, 0, 5]
        xyz = [float(row['pos_' + axis]) for axis in 'xyz']
        assert abs(math.dist(xyz, [0, 0, 5]) - float(row['target_dist'])) < 1e-6
        track.append([round(v, 9) for v in xyz] + [round(float(row['euler_' + a]), 6) for a in 'zyx'])
    tracks.append(track)
out = Path(__file__).resolve().parents[1] / 'src/lib/rollouts.json'
out.write_text(json.dumps(tracks, separators=(',', ':')) + '\n')
