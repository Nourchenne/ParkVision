// @vitest-environment jsdom
import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { markPlayback, resetPlaybackMarks } from '../services/latency';
import { useMonitoring } from './useMonitoring';

class FakeSocket {
  static instances: FakeSocket[] = [];
  readyState = 1;
  onopen: (() => void) | null = null;
  onmessage: ((event: { data: string }) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: (() => void) | null = null;
  constructor(public url: string) { FakeSocket.instances.push(this); }
  close() { this.readyState = 3; }
}

const frame = (timestamp: number) => ({
  timestamp_seconds: timestamp, source_width: 32, source_height: 24,
  model: { name: 'ParkVision-Detector', version: '2', architecture: 'yolov8s' },
  counts: { empty: 1, occupied: 0, total: 1 }, detections: [], decode_time_ms: 1,
  inference_time_ms: 2, analysis_time_ms: 3, session_elapsed_ms: 4,
});

const snapshot = (revision: number, latest: ReturnType<typeof frame> | null) => ({
  id: 'saved-session', source_type: 'upload', status: 'processing', revision, created_at: '', updated_at: '',
  duration_seconds: 10, source_width: 32, source_height: 24, current_timestamp_seconds: null,
  analyzed_frontier_seconds: null, frames_processed: latest ? 1 : 0, sample_fps: 1, latest, error: null,
  youtube_video_id: null,
});

const json = (body: unknown) => new Response(JSON.stringify(body), { status: 200, headers: { 'content-type': 'application/json' } });

beforeEach(() => {
  resetPlaybackMarks();
  const storage = new Map([['parkvision.video.session', 'saved-session']]);
  vi.stubGlobal('sessionStorage', {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, v: string) => storage.set(key, v),
    removeItem: (key: string) => storage.delete(key),
  });
  vi.stubGlobal('WebSocket', FakeSocket);
  vi.stubGlobal('fetch', vi.fn().mockImplementation((path: string) => Promise.resolve(json(
    path === '/video/sessions/saved-session' ? snapshot(1, null)
      : path.includes('/frames') ? { items: [], offset: 0, limit: 100, total: 0 }
        : path === '/model-info' ? { name: 'ParkVision-Detector', version: '2', status: 'loaded' } : { status: 'ok' }))));
});

afterEach(() => { vi.unstubAllGlobals(); FakeSocket.instances = []; resetPlaybackMarks(); });

describe('client frame delay', () => {
  it('measures the delay between the player reaching a frame and its result arriving', async () => {
    const view = renderHook(() => useMonitoring());
    await waitFor(() => expect(FakeSocket.instances).toHaveLength(1));
    expect(view.result.current.frameDelay).toBeNull();
    markPlayback(5.0, performance.now() - 200); // the player reached 5 s about 200 ms ago
    act(() => {
      FakeSocket.instances[0].onmessage!({ data: JSON.stringify({ session: snapshot(2, frame(5)) }) });
    });
    const delay = view.result.current.frameDelay;
    expect(delay).not.toBeNull();
    expect(delay!).toBeGreaterThanOrEqual(190);
    expect(delay!).toBeLessThan(2000);
    view.unmount();
  });

  it('keeps the measure of a frame it has already seen instead of recomputing it', async () => {
    const view = renderHook(() => useMonitoring());
    await waitFor(() => expect(FakeSocket.instances).toHaveLength(1));
    markPlayback(5.0, performance.now() - 200);
    act(() => { FakeSocket.instances[0].onmessage!({ data: JSON.stringify({ session: snapshot(2, frame(5)) }) }); });
    const first = view.result.current.frameDelay;
    await new Promise((resolve) => setTimeout(resolve, 30));
    act(() => { FakeSocket.instances[0].onmessage!({ data: JSON.stringify({ session: snapshot(3, frame(5)) }) }); });
    expect(view.result.current.frameDelay).toBe(first); // same frame, later snapshot
    view.unmount();
  });

  it('has no measure when the player never reported reaching the frame', async () => {
    const view = renderHook(() => useMonitoring());
    await waitFor(() => expect(FakeSocket.instances).toHaveLength(1));
    act(() => { FakeSocket.instances[0].onmessage!({ data: JSON.stringify({ session: snapshot(2, frame(7)) }) }); });
    expect(view.result.current.frameDelay).toBeNull();
    view.unmount();
  });
});
