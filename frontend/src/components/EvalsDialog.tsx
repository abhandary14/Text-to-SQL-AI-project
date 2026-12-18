"use client";

import { useEffect, useRef, useState } from "react";

import { fetchEvals } from "@/lib/api";
import type { EvalRun } from "@/lib/types";

export function EvalsDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const [runs, setRuns] = useState<EvalRun[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    else if (!open && d.open) d.close();
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const ctl = new AbortController();
    fetchEvals(ctl.signal)
      .then((r) => {
        setRuns(r.runs);
        setError(null);
      })
      .catch((e: Error) => {
        if (e.name !== "AbortError") setError(e.message);
      });
    return () => ctl.abort();
  }, [open]);

  return (
    <dialog
      ref={ref}
      onClose={onClose}
      className="m-auto w-[min(94vw,56rem)] rounded-xl border border-border bg-surface p-0 text-text"
    >
      <div className="space-y-3 p-5">
        <h2 className="text-base font-semibold">Evaluation runs</h2>
        <p className="text-sm text-muted">
          Execution accuracy on questions derived from TPC-DS queries. Accuracy only counts cases that were
          scored; cases lost to provider limits are shown separately.
        </p>
        {error && <p className="text-sm text-danger">{error}</p>}
        {!runs && !error && <p className="text-sm text-muted">Loading…</p>}
        {runs && runs.length === 0 && <p className="text-sm text-muted">No evaluation runs found.</p>}
        {runs && runs.length > 0 && (
          <div className="max-h-[60vh] overflow-auto rounded-md border border-border">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-surface-2 text-muted">
                <tr>
                  <th className="px-3 py-2 font-medium">Run</th>
                  <th className="px-3 py-2 font-medium">SQL model</th>
                  <th className="px-3 py-2 font-medium">Accuracy</th>
                  <th className="px-3 py-2 font-medium">Infra failures</th>
                  <th className="px-3 py-2 font-medium">Cost / case</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => (
                  <tr key={r.name} className="border-t border-border align-top">
                    <td className="px-3 py-2">
                      <div className="font-mono">{r.name}</div>
                      <div className="text-muted">
                        {r.gold_set ?? "unknown set"}
                        {r.date ? ` · ${r.date.slice(0, 10)}` : ""}
                      </div>
                      {r.dev_set && (
                        <span className="mt-1 inline-block rounded bg-surface-2 px-1.5 py-0.5 text-[10px] text-muted">
                          Development set — not a final result
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2 font-mono">{r.sql_models ?? "-"}</td>
                    <td className="px-3 py-2">
                      <span className="font-medium">
                        {r.execution_accuracy == null ? "-" : `${Math.round(r.execution_accuracy * 100)}%`}
                      </span>
                      <span className="ml-1 text-muted">
                        ({r.cases_scored ?? "?"}/{r.cases_total ?? "?"} scored)
                      </span>
                    </td>
                    <td className="px-3 py-2">{r.infra_failures ?? "-"}</td>
                    <td className="px-3 py-2">
                      {r.cost_per_case_usd == null ? "-" : `$${r.cost_per_case_usd.toFixed(4)}`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <div className="flex justify-end pt-1">
          <button type="button" onClick={onClose} className="rounded-md px-3 py-1.5 text-sm hover:bg-surface-2">
            Close
          </button>
        </div>
      </div>
    </dialog>
  );
}
