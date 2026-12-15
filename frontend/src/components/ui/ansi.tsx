import { ansiRuns } from "./ansiRuns"
export default function Ansi({ children }: { children: string }) {
  if (!children.includes("\x1b")) return <span>{children}</span>
  return (
    <>
      {ansiRuns(children).map((part, i) => (
        <span key={i} style={part.style}>
          {part.text}
        </span>
      ))}
    </>
  )
}
