import { expect, test } from "@playwright/test";
import { readChoice } from "../src/workflow/tabChoice";

test("the detached editing target stays local to this tab and project", () => {
  const original = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  const data = new Map([["vfx.1","instance-id"],["vfx.2","x".repeat(221)]]);
  Object.defineProperty(globalThis,"sessionStorage",{configurable:true, value:{
    getItem(k:string) {
      if(k==="blocked") throw new Error("disabled");
      return data.get(k) ?? null;
    },
  }});
  try {
    expect(readChoice("vfx.1","")).toBe("instance-id");
    for (const key of [undefined,"vfx.2","vfx.3","blocked"]) {
      expect(readChoice(key,"")).toBe("");
    }
  } finally {
    if (original) Object.defineProperty(globalThis,"sessionStorage",original);
    else Reflect.deleteProperty(globalThis,"sessionStorage");
  }
});
