import { tr, optionLabel, statusLabel, errorLabel } from "../../i18n"
import type { ReactNode, InputHTMLAttributes } from "react"
import { X, LoaderCircle, ChevronDown, TriangleAlert } from "lucide-react"
import * as Dialog from "@radix-ui/react-dialog"
import { human, useApp, type Job } from "../../api"

export function Flower({
  size = 30,
  petals = 8,
  angle = 0,
}: {
  size?: number
  petals?: number
  angle?: number
}) {
  return (
    <svg width={size} height={size} viewBox="-22 -22 44 44" aria-hidden="true">
      {Array.from({ length: petals }, (_, i) => (
        <g key={i} transform={"rotate(" + ((i * 360) / petals + angle) + ")"}>
          <ellipse cy="-12" rx="4.1" ry="10" transform="rotate(16 0 -12)" fill="currentColor" />
        </g>
      ))}
    </svg>
  )
}
export function Heading({
  label,
  children,
  actions,
}: {
  label?: ReactNode
  children: ReactNode
  actions?: ReactNode
}) {
  return (
    <header className="heading">
      <div>
        {label && <div className="eyebrow">{label}</div>}
        <h1>{children}</h1>
      </div>
      <div className="actions">{actions}</div>
    </header>
  )
}
export function Field({
  label,
  children,
  description,
  wide = false,
}: {
  label: ReactNode
  children: ReactNode
  description?: string
  wide?: boolean
}) {
  return (
    <label className={"field" + (wide ? " wide" : "")}>
      <span>{label}</span>
      {children}
      {description && <small>{description}</small>}
    </label>
  )
}
export function NumberField({
  label,
  value,
  set,
  description,
  ...props
}: { label: string; value: number; set: (n: number) => void; description?: string } & Omit<
  InputHTMLAttributes<HTMLInputElement>,
  "value"
>) {
  return (
    <Field label={label} description={description}>
      <input
        type="number"
        step="any"
        value={Number.isNaN(value) ? "" : value}
        onChange={(e) => set(e.target.valueAsNumber)}
        {...props}
      />
    </Field>
  )
}
export function Choice<T extends string>({
  label,
  value,
  set,
  options,
}: {
  label?: string
  value: T
  set: (v: T) => void
  options: readonly T[]
}) {
  const select = (
    <span className="select">
      <select aria-label={label || tr("Choose")} value={value} onChange={(e) => set(e.target.value as T)}>
        {options.map((o) => (
          <option key={o} value={o}>
            {optionLabel(o)}
          </option>
        ))}
      </select>
      <ChevronDown size={16} />
    </span>
  )
  return label ? <Field label={label}>{select}</Field> : select
}
export function Check({
  label,
  value,
  set,
  disabled = false,
}: {
  label: ReactNode
  value: boolean
  set: (v: boolean) => void
  disabled?: boolean
}) {
  return (
    <label className="check">
      <input type="checkbox" checked={value} onChange={(e) => set(e.target.checked)} disabled={disabled} />
      {label}
    </label>
  )
}
export function Trust() {
  const { trust, setTrust } = useApp()
  return (
    <Check
      label={tr("I trust this Python code. It will run as my local user, not inside a security sandbox.")}
      value={trust}
      set={setTrust}
    />
  )
}
export function Status({ state }: { state: string }) {
  return (
    <span className={"status " + state}>
      <span />
      {statusLabel(state)}
    </span>
  )
}
export function ErrorNote({ message }: { message?: string }) {
  return message ? (
    <div role="alert" className="notice">
      <TriangleAlert size={16} />
      <span>{errorLabel(message)}</span>
    </div>
  ) : null
}
export function Spinner({ children }: { children?: ReactNode }) {
  return (
    <span className="spinlabel">
      <LoaderCircle size={16} className="animate-spin" />
      {children}
    </span>
  )
}
export function JobNote({
  job,
  busy,
  error,
  reconnecting,
}: {
  job: Job | null
  busy: boolean
  error: string
  reconnecting?: boolean
}) {
  const progress = job?.progress
  return (
    <>
      {busy && (
        <div className="job-note">
          <Spinner>
            {reconnecting
              ? tr("Reconnecting to this task…")
              : errorLabel(String(progress?.detail || "Working…"))}
          </Spinner>
          {progress?.fraction != null && <progress value={Number(progress.fraction)} max={1} />}
        </div>
      )}
      <ErrorNote message={error} />
      {error && job?.error?.traceback != null && (
        <details>
          <summary>{tr("Worker traceback")}</summary>
          <pre>{String(job.error.traceback)}</pre>
        </details>
      )}
    </>
  )
}
export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>
}
export function Drawer({
  title,
  open,
  set,
  children,
}: {
  title: string
  open: boolean
  set: (v: boolean) => void
  children: ReactNode
}) {
  return (
    <Dialog.Root open={open} onOpenChange={set}>
      <Dialog.Portal>
        <Dialog.Overlay className="veil" />
        <Dialog.Content className="drawer" aria-describedby={undefined}>
          <div className="row between">
            <Dialog.Title asChild>
              <h2>{title}</h2>
            </Dialog.Title>
            <Dialog.Close className="icon" aria-label={tr("Close")}>
              <X size={18} />
            </Dialog.Close>
          </div>
          {children}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}
export function Stat({ name, children }: { name: string; children: ReactNode }) {
  return (
    <div className="stat">
      <span>{name}</span>
      <strong>{children}</strong>
    </div>
  )
}
export function Sparking({
  values,
  stroke = "var(--accent)",
  width = 160,
}: {
  values: number[]
  stroke?: string
  width?: number
}) {
  if (values.length < 2) return <span className="muted">—</span>
  const min = Math.min(...values),
    max = Math.max(...values)
  const pts = values
    .map((v, i) => [(i * width) / (values.length - 1), 28 - (25 * (v - min)) / (max - min || 1)].join(","))
    .join(" ")
  return (
    <svg
      className="spark"
      viewBox={"0 0 " + width + " 32"}
      width={width}
      height={32}
      aria-label={tr("Latest ") + human(values.at(-1))}
    >
      <polyline points={pts} fill="none" stroke={stroke} strokeWidth="1.3" strokeLinejoin="round" />
    </svg>
  )
}
