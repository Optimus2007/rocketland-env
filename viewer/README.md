# RocketLand replay viewer

A 3D player for the replay files the environment writes (`runs/<run>/episodes/*.jsonl`).
Live at https://optimus2007.github.io/rocketland-env/

What you see:

* the rocket, posed from the logged state every 0.05 s, with a flame that follows throttle and nozzle angle
* the model's prediction as a **ring** hung where it said the rocket would be one second later. The brighter the ring, the more sure it was. When the second is up the ring flashes green if the prediction was within tolerance and red if not
* an **altitude tape** on the left, like an aircraft's, with the prediction drawn as a band exactly as wide as the tolerance it's graded against
* a telemetry tile, and the model's own words for each turn as captions with the action it sent
* wind as streaks (medium and hard tiers), dust kicked up by the engine near the ground, and a score card at the end

Pick a pair from "same start, two pilots" to watch two flights side by side in sync, or
open any replay file of your own from the picker (or drag it onto the page).

**Recording.** "record 9:16" or "16:9" switches to a fixed 1080×1920 or 1920×1080 frame
with the HUD drawn in, and "start recording" saves the whole flight as a video. Chrome and
Safari save MP4, ready for X. Firefox saves WebM, which X won't take, so convert it:

    ffmpeg -i in.webm -c:v libx264 -pix_fmt yuv420p -movflags +faststart out.mp4

Keys: space plays or pauses, arrows step a second.

## Run it locally

    cd viewer
    npm install
    npm run dev       # http://localhost:5173
    npm test          # checks every shipped replay plays back at the logged pose

The flights that ship with the site are picked in `analysis/export_viewer.py`:

    uv run python -m analysis.export_viewer

Built with Vite, React, three.js, React Three Fiber and postprocessing (bloom and filmic
tone mapping). The rocket, ground and pad are all made in code, so the site loads no model
or image files.

## Launch film

`film.html` is a scripted 57 second film made from the same scene: fixed camera moves, titles, and real replays. It doesn't play by itself. `scripts/render_film.mjs` steps it one frame at a time in Chrome and pipes the frames into ffmpeg, so the result is a smooth 1080p 60 fps MP4 however slow a frame is to draw. With the dev server running on port 5199 (`npx vite --port 5199`):

```bash
FFMPEG=$(which ffmpeg) node scripts/render_film.mjs rocketland_launch.mp4   # needs playwright and Chrome
```

Open `film.html?t=12.5` in a browser to look at a single moment. `window.film.cues()` gives the per frame throttle, crashes, touchdowns, prediction grades and cuts, which the soundtrack is built from. The voiceover is [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) text to speech (`af_heart` voice); the music and effects are synthesized.
