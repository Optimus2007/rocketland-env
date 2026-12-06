// Renders film.html to an MP4, one exact frame at a time.
//
//   npx vite --port 5199            (in viewer/, leave it running)
//   FFMPEG=/path/to/ffmpeg node scripts/render_film.mjs out.mp4
//
// Needs playwright (npm i playwright) and Chrome. Each frame is set with
// window.film.render(n), screenshotted, and piped into ffmpeg, so playback is smooth
// no matter how long a frame takes to draw. About 3 minutes on an M2.

import { spawn } from "node:child_process";
import { chromium } from "playwright";

const out = process.argv[2] ?? "rocketland_launch.mp4";
const url = process.env.URL ?? "http://localhost:5199/film.html";
const ffmpeg = process.env.FFMPEG ?? "ffmpeg";

const browser = await chromium.launch({ channel: "chrome", args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"] });
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
page.on("pageerror", (e) => console.error("page error:", e.message));
await page.goto(url);
await page.waitForFunction(() => window.film?.ready, null, { timeout: 60000 });
const { total, fps } = await page.evaluate(() => ({ total: window.film.total, fps: window.film.fps }));

const enc = spawn(
  ffmpeg,
  ["-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", String(fps), "-c:v", "mjpeg", "-i", "-",
   "-vf", "scale=in_range=full:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p", "-color_range", "tv", "-colorspace", "bt709",
   "-color_primaries", "bt709", "-color_trc", "bt709",
   "-c:v", "libx264", "-preset", "slow", "-crf", "14", "-tune", "film", "-profile:v", "high",
   "-movflags", "+faststart", out],
  { stdio: ["pipe", "inherit", "inherit"] },
);

const t0 = Date.now();
for (let f = 0; f < total; f++) {
  await page.evaluate((n) => window.film.render(n), f);
  const jpg = await page.screenshot({ type: "jpeg", quality: 96 });
  if (!enc.stdin.write(jpg)) await new Promise((r) => enc.stdin.once("drain", r));
  if (f % 300 === 0) console.log(`frame ${f}/${total}  ${((Date.now() - t0) / 1000).toFixed(0)}s`);
}
enc.stdin.end();
await new Promise((r) => enc.on("close", r));
await browser.close();
console.log(`wrote ${out}: ${total} frames at ${fps} fps in ${((Date.now() - t0) / 1000).toFixed(0)}s`);
