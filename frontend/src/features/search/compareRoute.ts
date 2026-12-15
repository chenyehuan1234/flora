export function comparisonIds(raw: string | undefined) {
  if (!raw || raw.length > 330) return []
  const ids = [...new Set(raw.split(","))]
  return ids.length >= 2 && ids.length <= 4 && ids.every((s) => /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$/.test(s))
    ? ids
    : []
}
export function comparisonRoute(ids: string[]) {
  const valid = comparisonIds(ids.join(","))
  return valid.length ? "experiments/compare/" + valid.join(",") : "experiments"
}
