import { pollWithRetry } from "./jobs/retry"
import type { components } from "./contracts"
import { useCallback, useEffect, useRef, useState } from "react"
import { create } from "zustand"
import { useQuery, QueryClient } from "@tanstack/react-query"

export type Schema = components["schemas"]
export type Config = Schema["RunConfig"] & {
  model: Schema["Recipe"]
  backend: Schema["Compute"]
  augment: Schema["Augment"]
}
export type Run = Schema["RunSummary"]
export type Detail = Schema["RunDetail"] & { config: Config }
export type Entry = Schema["Entry"]
export type Session = Schema["Session"] & { defaults: Config }
export type Metric = Schema["Metric"]
export type Host = Schema["Host"]
export type Task = Pick<Schema["Task"], "kind"> & Partial<Schema["Task"]>
export type Job = Schema["JobState"]
export const client = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } },
})
export const msg = (e: unknown) => (e instanceof Error ? e.message : String(e))
export const human = (n?: number | null) =>
  n == null ? "—" : n.toLocaleString("en-US", { maximumFractionDigits: 2 })
export const precision = (n?: number | null) => (n == null ? "—" : n.toPrecision(4))
export const bytes = (n?: number | null) => {
  if (n == null) return "—"
  const unit = Math.min(4, Math.max(0, Math.floor(Math.log(Math.max(1, n)) / Math.log(1024))))
  return human(n / 1024 ** unit) + " " + ["B", "KiB", "MiB", "GiB", "TiB"][unit]
}
export const goto = (page: string) => {
  location.hash = page
}
export function usePage() {
  const [p, set] = useState(location.hash.slice(1))
  useEffect(() => {
    const update = () => {
      set(location.hash.slice(1))
      window.scrollTo(0, 0)
    }
    window.addEventListener("hashchange", update)
    return () => window.removeEventListener("hashchange", update)
  }, [])
  return p.split("/")
}
interface Store {
  cfg: Config
  session: Session
  setConfig: (patch: Partial<Config>) => void
  trust: boolean
  setTrust: (flag: boolean) => void
  alert: string
  say: (message: string) => void
  theme: string
  toggle: () => void
}
export const useApp = create<Store>((set) => ({
  cfg: null as unknown as Config,
  session: null as unknown as Session,
  setConfig: (patch) => set((s) => ({ cfg: { ...s.cfg, ...patch } })),
  trust: false,
  setTrust: (trust) => set({ trust }),
  alert: "",
  say: (alert) => set({ alert }),
  theme: localStorage.getItem("flora-theme") === "light" ? "light" : "dark",
  toggle: () =>
    set((s) => {
      const theme = s.theme === "dark" ? "light" : "dark"
      localStorage.setItem("flora-theme", theme)
      return { theme }
    }),
}))
export function needsTrust(c: Config) {
  return c.model.provider === "custom" || !!c.augment.hook
}
class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}
export async function api<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const r = await fetch("/api" + path, {
    method: body === undefined ? "GET" : "POST",
    signal,
    headers:
      body === undefined
        ? {}
        : { "content-type": "application/json", "X-Flora-Token": useApp.getState().session?.token ?? "" },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  const data = await r.json().catch(() => null)
  if (!r.ok) {
    const errors = data?.detail
    const text = Array.isArray(errors)
      ? errors.map((e) => e.loc.slice(1).join(".") + ": " + e.msg).join("; ")
      : errors
    throw new ApiError(text || "Request failed (" + r.status + ")", r.status)
  }
  return data
}
export function useRuns() {
  return useQuery({
    queryKey: ["runs"],
    queryFn: () => api<Run[]>("/runs"),
    refetchInterval: (q) =>
      q.state.data?.some((r) => ["running", "queued", "pausing"].includes(r.state.status)) ? 1500 : 7500,
  })
}
export function useData() {
  return useQuery({
    queryKey: ["datasets"],
    queryFn: () => api<Entry[]>("/datasets"),
    refetchInterval: (q) => (q.state.data?.length ? false : 1000),
  })
}
export function useJob<T = Record<string, unknown>>() {
  const [job, set] = useState<Job | null>(null),
    [busy, waiting] = useState(false),
    [reconnecting, connect] = useState(false),
    [error, fail] = useState("")
  const gen = useRef(0)
  useEffect(
    () => () => {
      gen.current++
    },
    [],
  )
  const reset = useCallback(() => {
    gen.current++
    set(null)
    waiting(false)
    connect(false)
    fail("")
  }, [])
  const run = useCallback(async (task: Task, trust = useApp.getState().trust) => {
    const ticket = ++gen.current
    waiting(true)
    connect(false)
    fail("")
    set(null)
    try {
      let j = await api<Job>("/jobs", { task, trust_code: trust })
      while (ticket === gen.current) {
        set(j)
        if (j.state.status === "completed") return j.result as T
        if (!["queued", "running"].includes(j.state.status)) throw Error(j.state.message || "Job failed")
        await new Promise((r) => setTimeout(r, 450))
        const id = j.id
        const updated = await pollWithRetry(
          () => api<Job>("/jobs/" + id),
          () => ticket === gen.current,
          (ms) => new Promise((r) => setTimeout(r, ms)),
          connect,
        )
        if (!updated) return
        j = updated
      }
    } catch (e) {
      if (ticket === gen.current) fail(msg(e))
    } finally {
      if (ticket === gen.current) {
        waiting(false)
        connect(false)
      }
    }
  }, [])
  return { job, run, busy, error, reset, reconnecting, result: job?.result as T | undefined }
}
export function socket<T>(url: () => string, onData: (value: T) => void, onState?: (value: boolean) => void) {
  let ended = false,
    ws: WebSocket,
    retry: number,
    wait = 300
  const open = () => {
    if (ended) return
    const scheme = location.protocol === "https:" ? "wss://" : "ws://"
    ws = new WebSocket(scheme + location.host + url(), ["flora", useApp.getState().session.token])
    ws.onopen = () => {
      wait = 300
      onState?.(true)
    }
    ws.onmessage = (e) => {
      if (!ended) onData(JSON.parse(e.data))
    }
    ws.onclose = () => {
      if (!ended) {
        onState?.(false)
        retry = window.setTimeout(open, wait)
        wait = Math.min(wait * 1.7, 8000)
      }
    }
  }
  open()
  return () => {
    ended = true
    clearTimeout(retry)
    ws?.close()
  }
}
export const useHardware = create<{ samples: Host[]; online: boolean }>(() => ({ samples: [], online: false }))
export const useHost = () => useHardware((s) => s.samples.at(-1))
export function listenHardware() {
  return socket<Host>(
    () => "/ws/system",
    (h) => useHardware.setState((s) => ({ samples: [...s.samples.slice(-119), h] })),
    (online) => useHardware.setState({ online }),
  )
}
