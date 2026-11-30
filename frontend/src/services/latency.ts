/**
 * Client-side latency helpers. The API reports how long the server worked (inference_time_ms,
 * analysis_time_ms); these measure the same request from the browser, so the difference between
 * the two is the network transfer plus serialization.
 */

/** Run an API call and return its result with the elapsed wall time as seen by the browser. */
export async function timed<T>(call: () => Promise<T>, now: () => number = () => performance.now()):
  Promise<{ value: T; ms: number }> {
  const started = now();
  const value = await call();
  return { value, ms: now() - started };
}

export const formatMs = (ms: number | null | undefined) =>
  ms === null || ms === undefined ? '—' : `${ms.toFixed(1)} ms`;

interface PlaybackMark { time: number; at: number }

const MAX_MARKS = 200;
const marks: PlaybackMark[] = [];

/** Remember the instant the player reported reaching `time` (in video seconds) to the server. */
export function markPlayback(time: number, at: number = performance.now()) {
  marks.push({ time, at });
  if (marks.length > MAX_MARKS) marks.shift();
}

export function resetPlaybackMarks() {
  marks.length = 0;
}

/**
 * Delay between the player reaching a video timestamp and the analysis of that frame reaching the
 * browser. The API only analyzes a frame once playback has reached it, so the first report at or
 * after the timestamp is when the work could start. Returns null when no report matches or the match
 * is too old to be meaningful (for example after seeking).
 */
export function frameDelayMs(timestamp: number, arrivedAt: number = performance.now(),
  { tolerance = 0.1, maxAgeMs = 10_000 }: { tolerance?: number; maxAgeMs?: number } = {}): number | null {
  const mark = marks.find((candidate) => candidate.time >= timestamp - tolerance
    && candidate.at <= arrivedAt && arrivedAt - candidate.at <= maxAgeMs);
  return mark ? arrivedAt - mark.at : null;
}
