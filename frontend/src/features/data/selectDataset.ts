import { useApp, type Entry } from "../../api"

/** Dataset changes use one policy in the library and the composer.
 * Reset shape-specific transforms. Never run a stale dataset hook on new files. */
export function selectDataset(d: Entry) {
  const { cfg, setConfig, setTrust, session } = useApp.getState()
  if (d.id === cfg.dataset) return
  const name = { image: "PetalNet", segmentation: "IrisMask", tabular: "MeadowMLP", text: "ByteBloom" }[d.kind]
  const model = cfg.model.provider === "native" ? { ...session.defaults.model, name } : cfg.model
  setConfig({
    dataset: d.id,
    model,
    input_shape: null,
    augment: {
      ...session.defaults.augment,
      channels: (d.kind === "image" || d.kind === "segmentation") && d.id !== "digits" ? 3 : 1,
    },
  })
  setTrust(false)
}
