import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { api, client, msg, type Schema } from "../api"
import { tr } from "../i18n"
import { ErrorNote } from "../components/ui"

export default function TrainingQueue() {
  const q = useQuery({
    queryKey: ["training-queue"],
    queryFn: () => api<Schema["QueueEntry"][]>("/training-queue"),
    refetchInterval: (s) => (s.state.data?.length ? 1200 : 5500),
  })
  const [error, fail] = useState("")
  const [busy, mark] = useState("")
  if (!q.data?.some((r) => !r.active) && !error) return null
  async function remove(id: string) {
    mark(id)
    fail("")
    try {
      const queue = await api<Schema["QueueEntry"][]>("/training-queue/" + id + "/remove", {})
      client.setQueryData(["training-queue"], queue)
      await client.invalidateQueries({ queryKey: ["runs"] })
    } catch (e) {
      fail(msg(e))
      void q.refetch()
    } finally {
      mark("")
    }
  }
  return (
    <details open className="queue-panel">
      <summary>{tr("Training queue")}</summary>
      {(q.data ?? []).map((r) => (
        <div key={r.id} className="row between">
          <a href={"#experiments/" + r.id} className="row">
            <span className="caption num">{r.active ? tr("In progress") : "#" + r.position}</span>
            <span>{r.name}</span>
          </a>
          {!r.active && (
            <button className="link" disabled={!!busy} onClick={() => remove(r.id)}>
              {tr("Remove from queue")}
            </button>
          )}
        </div>
      ))}
      <ErrorNote message={error} />
    </details>
  )
}
