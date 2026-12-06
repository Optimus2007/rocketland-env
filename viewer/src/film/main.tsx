// The launch film: the same 3D scene as the viewer, with scripted cameras and titles.
// It never plays by itself. scripts/render_film.mjs asks for one frame at a time with
// window.film.render(frame) and screenshots it, so the video is perfectly smooth.

import { createRoot } from "react-dom/client";
import { Film } from "./Film";
import "./film.css";

createRoot(document.getElementById("root")!).render(<Film />);
