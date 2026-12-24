import { useEffect, useState } from "react";
import { get, post } from "../api";
import { progressText, usePoll } from "../hooks";
import { Panel, stageHref } from "../shell";
import type { Job, ProjectDetail, VoiceCloneInfo } from "../types";

// A cloned voice as the source: the speech server reads a sentence list and
// the clips arrive with their exact text, so prepare and transcribe drop
// out. Hidden unless the launcher configured a server.

interface CloneStats {
  clips?: number;
  mismatches?: number;
  skipped_sentences?: number;
  total_seconds?: number;
}

export function VoiceClonePanel({
  name,
  hasSources,
}: {
  name: string;
  hasSources: boolean;
}) {
  const [info, setInfo] = useState<VoiceCloneInfo | null>(null);
  const [family, setFamily] = useState("");
  const [voice, setVoice] = useState("");
  const [own, setOwn] = useState(false);
  const [text, setText] = useState("");
  const [limit, setLimit] = useState("");
  const [check, setCheck] = useState(true);
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState("");

  function loadInfo(): void {
    get<VoiceCloneInfo>("/voice-clone")
      .then(setInfo)
      .catch(() => setInfo(null));
  }
  useEffect(loadInfo, []);

  useEffect(() => {
    get<ProjectDetail>(`/projects/${encodeURIComponent(name)}`)
      .then((d) => {
        setFamily((d.config.espeak_voice ?? "en-us").split("-")[0]);
        const used = d.definition?.voice_clone as
          | { voice_id?: string }
          | undefined;
        if (used?.voice_id) setVoice(used.voice_id);
      })
      .catch(() => setFamily("en"));
  }, [name]);

  async function loadJob(): Promise<void> {
    try {
      const jobs = await get<Job[]>(
        `/projects/${encodeURIComponent(name)}/jobs`,
      );
      setJob(jobs.find((j) => j.kind === "voice-clone") ?? null);
    } catch {
      // transient; the next tick retries
    }
  }
  useEffect(() => {
    void loadJob();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [name]);
  usePoll(loadJob, 2000);

  if (!info?.configured) return null;

  const bundled = info.sentence_lists[family] ?? 0;
  const useOwn = own || bundled === 0;
  const running = job?.state === "running" || job?.state === "queued";
  const stats = job?.result?.stats as CloneStats | undefined;

  async function run(): Promise<void> {
    setError("");
    const n = parseInt(limit, 10);
    try {
      await post<Job>(`/projects/${name}/jobs`, {
        kind: "voice-clone",
        params: {
          voice_id: voice,
          voice_name: info?.voices.find((v) => v.id === voice)?.name,
          sentences: useOwn ? text : undefined,
          limit: n > 0 ? n : undefined,
          check,
        },
      });
      await loadJob();
    } catch (ex) {
      setError(ex instanceof Error ? ex.message : String(ex));
    }
  }

  return (
    <Panel
      title="use a cloned voice"
      help="The voice server reads a list of sentences in the cloned voice. The clips arrive cut and with their exact text, so you can go straight on to training."
    >
      {info.error && (
        <p className="error">
          {info.error}{" "}
          <button type="button" className="ghost" onClick={loadInfo}>
            try again
          </button>
        </p>
      )}
      {hasSources && (
        <p className="muted">
          this project already has recordings; use a new project for a cloned
          voice
        </p>
      )}
      <div className="row">
        <select
          aria-label="cloned voice"
          value={voice}
          onChange={(e) => setVoice(e.target.value)}
        >
          <option value="">choose a voice…</option>
          {info.voices.map((v) => (
            <option key={v.id} value={v.id} translate="no">
              {v.name}
            </option>
          ))}
        </select>
        <select
          aria-label="sentences"
          value={useOwn ? "own" : "bundled"}
          onChange={(e) => setOwn(e.target.value === "own")}
        >
          {bundled > 0 && (
            <option value="bundled">
              built-in list ({bundled} sentences, {family})
            </option>
          )}
          <option value="own">my own sentences</option>
        </select>
        <input
          type="number"
          min="1"
          value={limit}
          onChange={(e) => setLimit(e.target.value)}
          placeholder="limit (all)"
          aria-label="number of sentences"
          style={{ width: "8em" }}
        />
        <label className="inline">
          <input
            type="checkbox"
            checked={check}
            onChange={(e) => setCheck(e.target.checked)}
          />{" "}
          sort out garbled clips
        </label>
      </div>
      {useOwn && (
        <textarea
          rows={8}
          style={{ width: "100%" }}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="one sentence per line, numbers written out as words"
        />
      )}
      <p className="row">
        <button
          disabled={
            running || hasSources || !voice || (useOwn && text.trim() === "")
          }
          onClick={() => void run()}
        >
          {running ? "generating…" : "generate dataset"}
        </button>
        {running && (
          <span className="muted">
            {progressText(job?.progress)
              ? `${progressText(job?.progress)}`
              : "starting…"}
          </span>
        )}
        {error && <span className="error">{error}</span>}
      </p>
      {!running && job?.state === "failed" && (
        <p className="error">{job.error}</p>
      )}
      {!running && job?.state === "succeeded" && stats && (
        <p>
          {stats.clips} clips ·{" "}
          {Math.round((stats.total_seconds ?? 0) / 60)} min
          {stats.mismatches
            ? ` · ${stats.mismatches} garbled clips set aside`
            : ""}
          {stats.skipped_sentences
            ? ` · ${stats.skipped_sentences} sentences skipped`
            : ""}{" "}
          — <a href={stageHref("train", name)}>go to training</a>
        </p>
      )}
    </Panel>
  );
}
