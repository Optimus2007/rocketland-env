// Ghost mode's legend: who is flying, how each one is doing, and which one you follow.

import { useClock } from "../lib/clock";
import { type Flight, MAX_PILOTS, pilotStatus } from "../lib/pilots";

interface Candidate {
  file: string;
  label: string;
  slot: number; // -1 when it isn't flying right now
}

interface LegendProps {
  flights: Flight[];
  selected: number;
  onSelect: (slot: number) => void;
  candidates: Candidate[];
  onToggle: (file: string) => void;
}

export function Legend({ flights, selected, onSelect, candidates, onToggle }: LegendProps) {
  const c = useClock();
  const count = candidates.filter((x) => x.slot >= 0).length;
  return (
    <div className="legend">
      {[...candidates]
        .sort((a, b) => (a.slot < 0 ? 9 : a.slot) - (b.slot < 0 ? 9 : b.slot))
        .map((x) => {
          const f = flights.find((q) => q.slot === x.slot);
          const flying = x.slot >= 0;
          return (
            <div key={x.file} className={`row ${flying ? "" : "spare"} ${x.slot === selected ? "on" : ""}`}>
              <button className="pick" disabled={!flying} onClick={() => onSelect(x.slot)} title={flying ? `follow ${x.label}` : x.label}>
                <span className={`num ${flying ? "" : "off"}`} style={flying ? { background: f?.color } : undefined}>
                  {flying ? x.slot + 1 : ""}
                </span>
                <span className="name">{x.label}</span>
                {f && <span className="state">{pilotStatus(f.ep, c.time)}</span>}
              </button>
              <button
                className="swap"
                disabled={flying ? count <= 2 : count >= MAX_PILOTS}
                onClick={() => onToggle(x.file)}
                title={flying ? "remove" : "add"}
              >
                {flying ? "×" : "+"}
              </button>
            </div>
          );
        })}
    </div>
  );
}
