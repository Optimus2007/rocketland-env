# RocketLand replay viewer

A 3D player for the replay files the environment writes (`runs/<run>/episodes/*.jsonl`).
Live at https://optimus2007.github.io/rocketland-env/

What you see:

* the rocket, posed from the logged state every 0.05 s, with a flame that follows throttle and nozzle angle
* a see through **ghost rocket** at the altitude the model predicted for the end of the turn. The fainter it is, the less sure the model was. When the turn ends it flashes green if the prediction was within tolerance and red if not
* the model's own words for each turn, typed out, and the action it sent
* wind as drifting specks (medium and hard tiers), a trail of the path flown, dust on touchdown
* a score card at the end with the reward split into its parts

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

Built with Vite, React, three.js and React Three Fiber. The rocket is made from simple
shapes in code, so there are no model files.
