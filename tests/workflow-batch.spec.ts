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
import { batchIds, nextInBatch, rememberSubmission, sameBatch, stopFollowingBatch } from "../src/workflow/batch";

const runList = [
  {id:"different",status:"waiting_human"},
  {id:"c",status:"running"},
  {id:"a",status:"completed"},
  {id:"b",status:"running"},
  {id:"d",status:"queued"},
] as const;

test("follow siblings in submission order within the current project", () => {
  const ids = ["a","b","c","d","missing"];
  expect(nextInBatch(ids, runList, "a")?.id).toBe("b");
  expect(nextInBatch(ids, runList, "b")?.id).toBe("c");
  expect(nextInBatch(ids, [{id:"c", status:"failed"}, {id:"b", status:"completed"}])).toBeUndefined();
  expect(nextInBatch(["a","b","d"], [...runList, {id:"d",status:"waiting_human"}])?.id).toBe("d");
});

test("opening a task cancels tracking even during submission", () => {
  const original = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  const data = new Map<string, string>();
  Object.defineProperty(globalThis, "sessionStorage", { configurable:true, value:{
    getItem:(k:string)=>data.get(k)??null,
    setItem:(k:string, v:string)=>data.set(k,v),
    removeItem:(k:string)=>data.delete(k),
  } });
  try {
    rememberSubmission("vfx","a",null);
    rememberSubmission("vfx","b","a");
    expect(sameBatch("vfx","a","b")).toBeTruthy();
    expect(sameBatch("motion","a","b")).toBeFalsy();
    expect(sameBatch("vfx","a","outside")).toBeFalsy();
    stopFollowingBatch("vfx");
    rememberSubmission("vfx","c","a");
    expect(batchIds("vfx")).toEqual([]);
    rememberSubmission("vfx","e",null);
    rememberSubmission("vfx","d","a");
    expect(batchIds("vfx")).toEqual(["e"]);
  } finally {
    if (original) Object.defineProperty(globalThis,"sessionStorage",original);
    else Reflect.deleteProperty(globalThis,"sessionStorage");
  }
});
