/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { configDefaults, defineConfig } from "vitest/config";

// relative base so the build works from GitHub Pages under /rocketland-env/
export default defineConfig({
  base: "./",
  plugins: [react()],
  test: {
    // macOS writes ._ copies of every file on non-Apple drives
    exclude: [...configDefaults.exclude, "**/._*"],
  },
});
