import type * as THREE from "three";
import type { ViewCamera } from "./viewCamera";

/** Something that is not on the stage as it should be, said over its place. */
export interface Notice {
  key: string;
  at: THREE.Vector3;
  name: string;
  status: string;
  action?: { label: string; run: () => void };
}
export interface Socket {
  name: string;
  at: THREE.Vector3;
}

/** What is written over the canvas: names of the sockets of the selection, notices, and where something is being moved to. */
export function createLabels(host: HTMLElement, view: ViewCamera) {
  const dragHud = document.createElement("div");
  dragHud.className = "viewport-drag-hud";
  dragHud.style.display = "none";
  host.appendChild(dragHud);

  function put(element: HTMLElement, at: THREE.Vector3, display: string) {
    const { x, y, depth } = view.toScreen(at);
    element.style.display = depth > -1 && depth < 1 ? display : "none";
    element.style.left = `${x}px`;
    element.style.top = `${y}px`;
  }

  type Pill = { element: HTMLDivElement; label: HTMLSpanElement; button: HTMLButtonElement; run?: () => void };
  const sockets: HTMLSpanElement[] = [], pills = new Map<string, Pill>();
  return {
    /** Says where something is being moved to; null when it is let go. */
    moving(text: string | null) {
      dragHud.textContent = text;
      dragHud.style.display = text === null ? "none" : "block";
    },
    placeSockets(list: Socket[]) {
      list.forEach(({ name, at }, i) => {
        let element = sockets[i];
        if (!element) {
          element = document.createElement("span");
          element.className = "socket";
          element.style.pointerEvents = "none";
          element.append(document.createElement("i"), document.createElement("span"));
          host.appendChild(element);
          sockets.push(element);
        }
        put(element, at, "flex");
        element.lastChild!.textContent = name;
      });
      for (const element of sockets.slice(list.length)) element.style.display = "none";
    },
    placeNotices(list: Notice[]) {
      for (const { key, at, name, status, action } of list) {
        let pill = pills.get(key);
        if (!pill) {
          const element = document.createElement("div"), label = document.createElement("span"), button = document.createElement("button");
          element.className = "scene-placeholder-pill";
          button.type = "button";
          button.className = "sp-act";
          const made: Pill = { element, label, button };
          button.addEventListener("click", (event) => {
            event.stopPropagation();
            made.run?.();
          });
          element.append(label, button);
          host.appendChild(element);
          pills.set(key, (pill = made));
        }
        pill.run = action?.run;
        pill.label.textContent = `${name} · ${status}`;
        pill.button.textContent = action?.label ?? "";
        pill.button.style.display = action ? "" : "none";
        put(pill.element, at, "inline-flex");
      }
      const live = new Set(list.map(({ key }) => key));
      for (const [key, { element }] of pills) {
        if (live.has(key)) continue;
        element.remove();
        pills.delete(key);
      }
    },
    dispose() {
      dragHud.remove();
      for (const element of sockets) element.remove();
      for (const { element } of pills.values()) element.remove();
    },
  };
}
export type Labels = ReturnType<typeof createLabels>;
