import { SplitSummary } from "./data/Splits"
import { tr } from "../i18n"
import { selectDataset } from "./data/selectDataset"
import { useState } from "react"
import { ArrowRight } from "lucide-react"
import { useApp, useData, goto, type Entry } from "../api"
import { Heading, Spinner, ErrorNote } from "../components/ui"
import { Imports } from "./data/Imports"
import { Inspector, Quality } from "./data/Inspector"
import Embedding from "./data/Embedding"
import "../styles/data.css"
const modes = ["Embedding map", "Samples", "Quality", "Transforms"]
export default function Datasets() {
  const { data = [], error } = useData()
  const { cfg } = useApp()
  const [tab, select] = useState(0),
    [offset, setOffset] = useState(0)
  const entry = data.find((d) => d.id === cfg.dataset) || data[0]
  function choose(d: Entry) {
    setOffset(0)
    selectDataset(d)
  }
  return (
    <>
      <Heading
        label={tr("Dataset library")}
        actions={
          <>
            <Imports />
            <button
              className="primary"
              disabled={!entry}
              onClick={() => {
                if (entry.id !== cfg.dataset) choose(entry)
                goto("train")
              }}
            >
              {tr("Use in Train ")}
              <ArrowRight />
            </button>
          </>
        }
      >
        {tr(modes[tab])}
      </Heading>
      <ErrorNote message={error?.message} />
      {!entry && !error ? (
        <Spinner>{tr("Indexing Digits…")}</Spinner>
      ) : (
        entry && (
          <div className="stack">
            <div className="row between">
              <select
                aria-label={tr("Active dataset")}
                className="dataset-picker"
                value={entry.id}
                onChange={(e) => choose(data.find((d) => d.id === e.target.value)!)}
              >
                {data.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} · {d.version.slice(0, 8)}
                  </option>
                ))}
              </select>
              <div className="tabline">
                {modes.map((label, i) => (
                  <button key={i} className={tab === i ? "selected" : ""} onClick={() => select(i)}>
                    {i === 0 ? tr("Map") : tr(label)}
                  </button>
                ))}
              </div>
            </div>
            <SplitSummary entry={entry} />
            {tab === 0 ? (
              <Embedding
                key={entry.id}
                entry={entry}
                onPick={(i) => {
                  setOffset(i)
                  select(3)
                }}
              />
            ) : tab === 2 ? (
              <Quality entry={entry} />
            ) : (
              <Inspector
                entry={entry}
                key={entry.id}
                offset={offset}
                setOffset={setOffset}
                editing={tab === 3}
              />
            )}
          </div>
        )
      )}
    </>
  )
}
