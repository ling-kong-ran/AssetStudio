import { useEffect, useState } from "react";
import { apiBytes } from "../coreApi";

/** Addresses of pictures the daemon serves. They come through its own connection, which the packaged app needs. */
const loading = new Map<string, Promise<string>>();
function load(route: string): Promise<string> {
  if (!loading.has(route)) {
    loading.set(route, apiBytes(route).then((data) => URL.createObjectURL(new Blob([data]))).catch((error) => {
      loading.delete(route);
      throw error;
    }));
  }
  return loading.get(route)!;
}

/** The addresses by route; one that could not be loaded is missing, and `failed` says why. */
export function usePictures(routes: string[], failed: (message: string) => void): Record<string, string> {
  const [found, setFound] = useState<Record<string, string>>({});
  const key = [...new Set(routes)].sort().join("\n");
  useEffect(() => {
    let live = true;
    for (const route of key ? key.split("\n") : []) {
      load(route).then(
        (url) => live && setFound((cur) => (cur[route] === url ? cur : { ...cur, [route]: url })),
        (error) => live && failed(error instanceof Error ? error.message : String(error)),
      );
    }
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return found;
}

export const fileRoute = (id: string) => `/ui/files/${id}`;
