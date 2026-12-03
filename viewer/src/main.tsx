import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { clock } from "./lib/clock";
import "./styles.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

// handy from the browser console (and for screenshot scripts): rocketland.clock.set({ time: 12 })
(window as unknown as { rocketland: object }).rocketland = { clock };
