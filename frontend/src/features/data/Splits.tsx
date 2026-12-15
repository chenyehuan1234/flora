import { tr, optionLabel } from "../../i18n"
import { human, type Entry, type Schema } from "../../api"
import { Check, Field, NumberField } from "../../components/ui"

export function FixedSplitFields({
  source: s,
  change: patch,
}: {
  source: Schema["Source"]
  change: (value: Partial<Schema["Source"]>) => void
}) {
  return (
    <div className="stack compact">
      <Check
        label={tr("Use existing split column")}
        value={s.split_column != null}
        set={(fixed) =>
          patch({ split_column: fixed ? "split" : null, split_id_column: null, holdout_validation: null })
        }
      />
      {s.split_column != null && (
        <>
          <div className="fields">
            <Field label={tr("Split column")}>
              <input
                aria-label={tr("Split column")}
                value={s.split_column}
                onChange={(e) => patch({ split_column: e.target.value })}
              />
            </Field>
            <Field label={tr("Unique row ID column (optional)")}>
              <input
                value={s.split_id_column ?? ""}
                onChange={(e) => patch({ split_id_column: e.target.value || null })}
              />
            </Field>
          </div>
          <p className="caption">
            {tr(
              "Keep the table’s train, val and test rows as supplied. Use an ID column to reject repeated IDs across partitions.",
            )}
          </p>
          <Check
            label={tr("Take validation only from train")}
            value={s.holdout_validation != null}
            set={(flag) => patch({ holdout_validation: flag ? 0.1 : null })}
          />
          {s.holdout_validation != null && (
            <div className="fields">
              <NumberField
                label={tr("Validation % of train")}
                min={0.1}
                max={99.9}
                value={s.holdout_validation * 100}
                set={(p) => patch({ holdout_validation: p / 100 })}
              />
              <NumberField label={tr("Seed")} min={0} value={s.seed} set={(seed) => patch({ seed })} />
              <Check label={tr("Stratify")} value={s.stratified} set={(stratified) => patch({ stratified })} />
            </div>
          )}
        </>
      )}
    </div>
  )
}

export function SplitSummary({ entry }: { entry: Entry }) {
  return (
    <div className="stack compact">
      <span className="caption">
        {entry.source.split_column ? tr("Source split locked") : tr("Stored split")}
      </span>
      <div className="split-counts" aria-label={tr("Split counts")}>
        {(["train", "val", "test"] as const).map((k) => (
          <span key={k}>
            <span>{optionLabel(k)}</span>
            <strong className="num">{human(entry.splits[k])}</strong>
          </span>
        ))}
      </div>
    </div>
  )
}
