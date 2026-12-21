"use client";

import { useEffect, useState } from "react";
import { ApiError, load } from "./api";

interface ApiState<T> {
  data?: T;
  error?: ApiError;
  loading: boolean;
}

export function useApi<T>(path: string): ApiState<T> {
  const [state, setState] = useState<ApiState<T>>({ loading: true });
  useEffect(() => {
    let alive = true;
    load<T>(path).then(
      (data) => alive && setState({ data, loading: false }),
      (error: unknown) =>
        alive &&
        setState({ error: error instanceof ApiError ? error : new ApiError(0, String(error)), loading: false }),
    );
    return () => {
      alive = false;
    };
  }, [path]);
  return state;
}
