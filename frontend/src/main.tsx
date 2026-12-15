import { restoreDraft, watchDraft } from "./draft"
import { tr, useLanguage } from "./i18n"
import { createRoot } from "react-dom/client"
import { useEffect } from "react"
import { QueryClientProvider } from "@tanstack/react-query"
import { api, client, msg, usePage, useApp, type Session } from "./api"
import Shell from "./components/Shell"
import { ErrorNote, Spinner } from "./components/ui"
import Overview from "./features/Overview"
import Train from "./features/Train"
import Models from "./features/Models"
import Datasets from "./features/Datasets"
import { Experiments, RunPage } from "./features/Experiments"
import Playground from "./features/Playground"
import System from "./features/System"
import "./styles/base.css"
import "./styles/shell.css"
import "./styles/work.css"
function Workbench() {
  const language = useLanguage((s) => s.language)
  useEffect(() => {
    document.documentElement.lang = language
    document.title = language === "zh-CN" ? "Flora · 深度学习工作站" : "Flora · Training workbench"
  }, [language])
  const [page, id, detail] = usePage()
  return (
    <Shell page={page}>
      {page === "train" ? (
        <Train />
      ) : page === "models" ? (
        <Models />
      ) : page === "datasets" ? (
        <Datasets />
      ) : page === "experiments" ? (
        id && id !== "compare" ? (
          <RunPage key={id} id={id} />
        ) : (
          <Experiments comparison={id === "compare" ? detail : undefined} />
        )
      ) : page === "playground" ? (
        <Playground id={id} />
      ) : page === "system" ? (
        <System />
      ) : (
        <Overview />
      )}
    </Shell>
  )
}
document.documentElement.lang = useLanguage.getState().language
const root = createRoot(document.getElementById("root")!)
document.documentElement.dataset.theme = useApp.getState().theme
root.render(
  <main>
    <Spinner>{tr("Opening Flora…")}</Spinner>
  </main>,
)
api<Session>("/session")
  .then(async (session) => {
    useApp.setState({ session, cfg: session.defaults })
    const cfg = await restoreDraft(session)
    useApp.setState({ cfg, trust: false })
    watchDraft(session)
    root.render(
      <QueryClientProvider client={client}>
        <Workbench />
      </QueryClientProvider>,
    )
  })
  .catch((e) =>
    root.render(
      <main>
        <div className="stack">
          <ErrorNote message={msg(e)} />
          <button className="btn" onClick={() => location.reload()}>
            {tr("Retry connection")}
          </button>
        </div>
      </main>,
    ),
  )
