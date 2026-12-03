// One playback clock shared by every panel, so compare mode stays in sync.
// Scenes read it every frame without re-rendering React; the HUD subscribes.

import { useSyncExternalStore } from "react";

export const END_HOLD = 2.5; // seconds of sim time to keep showing the end state

class PlaybackClock {
  time = 0;
  speed = 1;
  playing = true;
  duration = 1;
  private listeners = new Set<() => void>();
  private last = 0;
  private raf = 0;
  private version = 0;

  start() {
    const tick = (now: number) => {
      const dt = this.last ? (now - this.last) / 1000 : 0;
      this.last = now;
      if (this.playing) {
        // a long pause (tab hidden) shouldn't jump the replay
        this.time = Math.min(this.time + Math.min(dt, 0.1) * this.speed, this.end);
        if (this.time >= this.end) this.playing = false;
        this.emit();
      }
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(this.raf);
  }

  get end() {
    return this.duration + END_HOLD;
  }

  set(patch: Partial<Pick<PlaybackClock, "time" | "speed" | "playing" | "duration">>) {
    Object.assign(this, patch);
    this.time = Math.max(0, Math.min(this.time, this.end));
    this.emit();
  }

  restart() {
    this.set({ time: 0, playing: true });
  }

  toggle() {
    if (!this.playing && this.time >= this.end) this.time = 0;
    this.set({ playing: !this.playing });
  }

  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };

  snapshot = () => this.version;

  private emit() {
    this.version++;
    for (const fn of this.listeners) fn();
  }
}

export const clock = new PlaybackClock();

/** Re-render on every clock change and return the current time. */
export function useClock() {
  useSyncExternalStore(clock.subscribe, clock.snapshot);
  return clock;
}
