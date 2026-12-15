import { tr } from "../../i18n"
import Editor, { loader } from "@monaco-editor/react"
import * as monaco from "monaco-editor/esm/vs/editor/editor.api"
import "monaco-editor/esm/vs/basic-languages/python/python.contribution"
import "monaco-editor/esm/vs/basic-languages/yaml/yaml.contribution"
import Worker from "monaco-editor/esm/vs/editor/editor.worker?worker"
import { useApp } from "../../api"

self.MonacoEnvironment = { getWorker: () => new Worker() }
loader.config({ monaco })
for (const dark of [true, false]) {
  monaco.editor.defineTheme(dark ? "flora-night" : "flora-paper", {
    base: dark ? "vs-dark" : "vs",
    inherit: true,
    rules: [
      { token: "keyword", foreground: dark ? "c59fdc" : "7a429e" },
      { token: "comment", foreground: dark ? "92909a" : "86748c", fontStyle: "italic" },
    ],
    colors: {
      "editor.background": dark ? "#12151b" : "#f4f0f5",
      "editor.lineHighlightBackground": dark ? "#181c24" : "#eee9f0",
    },
  })
}
export default function CodeEditor({
  language,
  code,
  set,
  height = "480px",
  readOnly = false,
}: {
  language: "python" | "yaml"
  code: string
  set?: (s: string) => void
  height?: string
  readOnly?: boolean
}) {
  const theme = useApp((s) => s.theme)
  return (
    <div className="code-editor">
      <Editor
        height={height}
        language={language}
        value={code}
        onChange={(x) => set?.(x || "")}
        theme={theme === "dark" ? "flora-night" : "flora-paper"}
        loading={<span>{tr("Loading local editor…")}</span>}
        options={{
          minimap: { enabled: false },
          scrollBeyondLastLine: false,
          automaticLayout: true,
          readOnly,
          wordWrap: "on",
          lineNumbersMinChars: 3,
          padding: { top: 18, bottom: 18 },
          fontFamily: "JetBrains Mono Variable,monospace",
          fontSize: 13.5,
          lineHeight: 23,
          tabSize: 4,
          folding: false,
          accessibilitySupport: "auto",
          ariaLabel: language === "python" ? tr("Model source") : tr("YAML configuration"),
        }}
      />
    </div>
  )
}
