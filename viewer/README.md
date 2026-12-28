# RocketLand replay viewer

A 3D player for the replay files the environment writes (`runs/<run>/episodes/*.jsonl`).
Live at https://optimus2007.github.io/rocketland-env/

What you see:

* the rocket, posed from the logged state every 0.05 s, with a flame that follows throttle and nozzle angle
* the model's prediction as a **ring** hung where it said the rocket would be one second later. The brighter the ring, the more sure it was. When the second is up the ring flashes green if the prediction was within tolerance and red if not
* an **altitude tape** on the left, like an aircraft's, with the prediction drawn as a band exactly as wide as the tolerance it's graded against
* a telemetry tile, and the model's own words for each turn as captions with the action it sent
* wind as streaks (medium and hard tiers), dust kicked up by the engine near the ground, and a score card at the end

* exhaust smoke that appears only while the logged throttle is above 0 and drifts with the logged wind, and a scorch mark on the pad that grows as the engine burns close to it

The effects are drawn around the flight and never change it. The rocket's position, tilt,
throttle and timing are the logged values, and `npm test` checks that for every shipped replay.

**Cameras.** Chase, side, pad and free, plus **cinematic**: a wide shot, a chase shot on the
way down, then a low angle at the pad for the last seconds, cut from the logged touchdown
time (`src/lib/shots.ts`). A flight that never touches down has no pad shot.

**Ghosts.** "ghosts" puts two to four pilots from the same start in one view. The one you
follow is solid and the others are see-through, each with a number and colour from the
legend. Click a name, or press 1 to 4, to follow another. The rings, captions, smoke, dust
and scorch belong to the pilot you're following.

**Low quality** turns off bloom, shadows and focus blur and thins the smoke. Phones start
with it on.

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

Built with Vite, React, three.js, React Three Fiber and postprocessing (bloom, depth of
field and filmic tone mapping). The rocket model and the ground and concrete textures are
CC0, listed in [ASSETS.md](ASSETS.md). If the model can't load, a rocket built in code takes
its place.
