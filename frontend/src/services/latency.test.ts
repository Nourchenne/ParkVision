import { beforeEach, describe, expect, it } from 'vitest';
import { formatMs, frameDelayMs, markPlayback, resetPlaybackMarks, timed } from './latency';

beforeEach(() => resetPlaybackMarks());

describe('timed', () => {
  it('returns the call result with the elapsed time measured around it', async () => {
    const clock = [1000, 1250];
    const { value, ms } = await timed(async () => 'ok', () => clock.shift()!);
    expect(value).toBe('ok');
    expect(ms).toBe(250);
  });

  it('propagates the failure of the wrapped call', async () => {
    await expect(timed(async () => { throw new Error('boom'); })).rejects.toThrow('boom');
  });
});

describe('formatMs', () => {
  it('formats one decimal and shows a dash when there is no measure', () => {
    expect(formatMs(12.34)).toBe('12.3 ms');
    expect(formatMs(0)).toBe('0.0 ms');
    expect(formatMs(null)).toBe('—');
    expect(formatMs(undefined)).toBe('—');
  });
});

describe('frameDelayMs', () => {
  it('is the time from the player reaching the frame to its result arriving', () => {
    markPlayback(5.0, 1000);
    expect(frameDelayMs(5, 1180)).toBe(180);
  });

  it('uses the first report that reaches the frame, within the tolerance', () => {
    markPlayback(3.2, 900);
    markPlayback(4.95, 1000); // within 0.1 s of the 5 s frame
    markPlayback(5.4, 1400);
    expect(frameDelayMs(5, 1500)).toBe(500);
  });

  it('is unknown when no report reached the frame', () => {
    markPlayback(2.0, 1000);
    expect(frameDelayMs(5, 1200)).toBeNull();
  });

  it('is unknown when the matching report is too old, as after a seek', () => {
    markPlayback(5.0, 1000);
    expect(frameDelayMs(5, 20_000)).toBeNull();
    expect(frameDelayMs(5, 20_000, { maxAgeMs: 30_000 })).toBe(19_000);
  });

  it('ignores reports from the future', () => {
    markPlayback(5.0, 2000);
    expect(frameDelayMs(5, 1500)).toBeNull();
  });

  it('keeps a bounded number of reports', () => {
    for (let index = 0; index < 500; index += 1) markPlayback(index, 1000 + index);
    // only the newest 200 reports are kept: the first one left is number 300, recorded at 1300
    expect(frameDelayMs(0, 1600, { maxAgeMs: 5000 })).toBe(300);
    expect(frameDelayMs(499, 1600)).toBe(101);
  });

  it('forgets everything on reset', () => {
    markPlayback(5.0, 1000);
    resetPlaybackMarks();
    expect(frameDelayMs(5, 1100)).toBeNull();
  });
});
