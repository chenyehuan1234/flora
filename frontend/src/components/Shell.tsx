import CommandPalette from "./CommandPalette"
import { tr, useLanguage, errorLabel } from "../i18n"
import { useEffect, type ReactNode } from "react"
import {
  Moon,
  Sun,
  Activity,
  ChartSpline,
  Layers,
  Database,
  Play,
  FlaskConical,
  ChevronsUpDown,
  X,
} from "lucide-react"
import { listenHardware, useApp, useHost, useHardware, type Config } from "../api"
import { Flower } from "./ui"
const sections = [
  ["datasets", "Datasets", Database],
  ["models", "Models", Layers],
  ["train", "Train", Play],
  ["experiments", "Experiments", ChartSpline],
  ["playground", "Playground", FlaskConical],
  ["system", "System", Activity],
] as const
function TopBar() {
  const host = useHost(),
    online = useHardware((s) => s.online)
  const { cfg, setConfig } = useApp()
  const load = host?.gpus[0]?.load ?? null
  return (
    <div className="globalbar">
      <label>
        <ChevronsUpDown size={15} />
        <select
          aria-label={tr("Compute backend")}
          value={cfg.backend.kind}
          onChange={(e) =>
            setConfig({
              backend: {
                ...cfg.backend,
                device: e.target.value === "modal" ? "auto" : cfg.backend.device,
                kind: e.target.value as Config["backend"]["kind"],
              },
            })
          }
        >
          <option value="local">{tr("Local")}</option>
          <option value="modal">Modal</option>
          <option value="ssh">SSH</option>
        </select>
      </label>
      <a href="#system" className="globalgpu">
        <span>GPU</span>
        <i>
          <b style={{ width: (load ?? 0) + "%" }} />
        </i>
        <span className="num">{load == null ? "—" : load + "%"}</span>
      </a>
      <a href="#experiments" className="globalstatus">
        {online ? (
          <>
            <span className="num">{host?.running ?? 0}</span>
            {tr(" running")}
          </>
        ) : (
          tr("Connecting…")
        )}
      </a>
      <CommandPalette />
    </div>
  )
}
export default function Shell({ page, children }: { page: string; children: ReactNode }) {
  const { language, toggle: toggleLanguage } = useLanguage()
  const { theme, toggle, alert, say } = useApp()
  useEffect(() => listenHardware(), [])
  useEffect(() => {
    document.documentElement.dataset.theme = theme
  }, [theme])
  useEffect(() => {
    if (!alert) return
    const t = setTimeout(() => say(""), 5600)
    return () => clearTimeout(t)
  }, [alert, say])
  return (
    <>
      <aside className="side">
        <a href="#" aria-label={tr("Flora home")} title={tr("Overview")} className="brand">
          <Flower size={33} />
          <span>Flora</span>
        </a>
        <nav>
          {sections.map(([id, label, Icon]) => (
            <a
              key={id}
              className={id === page ? "selected" : ""}
              aria-current={id === page ? "page" : undefined}
              href={"#" + id}
              title={tr(label)}
            >
              <Icon size={20} strokeWidth={1.6} />
              <span>{tr(label)}</span>
            </a>
          ))}
        </nav>
        <div className="shell-preferences">
          <button
            type="button"
            className="language-switch icon"
            onClick={toggleLanguage}
            title={language === "en" ? "Switch to Simplified Chinese" : "切换为英文"}
            aria-label={language === "en" ? "Switch to Simplified Chinese" : "切换为英文"}
          >
            <span lang={language === "en" ? "zh-CN" : "en"}>{language === "en" ? "中文" : "EN"}</span>
          </button>
          <button
            className="theme-switch icon"
            title={theme === "dark" ? tr("Light theme") : tr("Dark theme")}
            aria-label={tr("Toggle theme")}
            onClick={toggle}
          >
            {theme === "dark" ? <Sun size={19} /> : <Moon size={19} />}
          </button>
        </div>
      </aside>
      <TopBar />
      <main>
        <div className="content">{children}</div>
      </main>
      {alert && (
        <div className="toast" role="status">
          <span>{errorLabel(alert)}</span>
          <button className="icon" onClick={() => say("")} aria-label={tr("Dismiss")}>
            <X size={16} />
          </button>
        </div>
      )}
    </>
  )
}
