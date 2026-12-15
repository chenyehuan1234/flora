import { it } from "node:test"
import assert from "node:assert/strict"
import { comparisonIds, comparisonRoute } from "./compareRoute.ts"

it("restores comparison order from the hash without encoding unsafe paths", () => {
  assert.equal(comparisonRoute(["r-a", "r-b", "r-c"]), "experiments/compare/r-a,r-b,r-c")
  assert.deepEqual(comparisonIds("r-c,r-a,r-c,r-b"), ["r-c", "r-a", "r-b"])
  for (const route of ["r,../r", "r,r", "r,xx%2f", "a,b,c,d,e"]) assert.deepEqual(comparisonIds(route), [])
})
