import type { Run } from "../../api"

export type RunFilter = "all" | "active" | "completed" | "attention"
export type RunOrder = "recent" | "oldest" | "name"
export function filterRuns(
  rows: Run[],
  datasetNames: Map<string, string>,
  query: string,
  filter: RunFilter,
  order: RunOrder,
) {
  const tokens = query.trim().normalize("NFKC").toLocaleLowerCase().split(/\s+/).filter(Boolean)
  const matches = rows.filter((r) => {
    const hay = [r.name, r.model, r.dataset, datasetNames.get(r.dataset), r.id]
      .join(" ")
      .normalize("NFKC")
      .toLocaleLowerCase()
    if (!tokens.every((token) => hay.includes(token))) return false
    const state = r.state.status
    if (filter === "active") return ["queued", "running", "pausing"].includes(state)
    if (filter === "completed") return state === "completed"
    if (filter === "attention") return ["paused", "stopped", "failed", "interrupted"].includes(state)
    return true
  })
  return matches.sort((a, b) =>
    order === "name"
      ? a.name.localeCompare(b.name) || b.created - a.created
      : order === "oldest"
        ? a.created - b.created
        : b.created - a.created,
  )
}
