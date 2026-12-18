# Flightmare RL · Interactive demo

Original development in this repository: November–December 2025. Browser edition: December 2026.

I rebuilt the reinforcement learning stack around Flightmare’s C++ simulator. The Python side separates the task, the Gymnasium environment and the training loop. These five flights show one trained controller approaching the same target from different starting points.

From the repository root with Node.js 22.12+ and npm:

```sh
cd demo
npm ci
npm run dev
```

Open the local URL printed by Astro. To test the static build, run `npm run build` followed by `npm run preview`. Serve the build at the site root. The bundled examples need no Python process at runtime.

The video illustrates the first four seconds of each takeoff. The following six seconds use the recorded simulation samples. All five episodes ended at the time limit. They do not establish a success rate. The LiDAR example illustrates sensing only.

From the repository root, run the isolated task checks with `uv run --python 3.11 demo/public/flightmare/check_target.py`. These read the local task modules and use synthetic observations. They do not train a policy. The hold timer now waits for the whole interval even when the timestep does not divide it evenly.

## Rebuild the video

The five tracks are included in `src/lib/rollouts.json`. To replace them with equivalent 50 Hz recordings, run `python scripts/export-rollouts.py /path/to/csv-directory` inside demo. The exporter expects rollout_ep00.csv through rollout_ep04.csv. The narrative and measurements refer to the bundled recordings.

After npm ci, run these commands from demo with FFmpeg available. The Three.js scene in [studio.js](scripts/studio.js) is a reconstruction. The texture grain can vary between renders.

```sh
npm install --no-save playwright
npx playwright install chromium
node scripts/render.mjs --snapshot > frame.jpg
node scripts/render.mjs | ffmpeg -f image2pipe -vcodec mjpeg -framerate 25 -i - -pix_fmt yuv420p -vcodec libx264 -g 50 -crf 21 -movflags +faststart replay.mp4
```

The full render contains 1,250 frames. To update the player, replace public/flightmare/recordings.mp4 after checking the output.

## Source

The page lives in [src/pages/index.astro](src/pages/index.astro), with the interaction code in [src/components](src/components/) and data in [src/lib](src/lib/). Font licenses are included in [public/type](public/type/).
