// @vitest-environment jsdom
import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { useWebcam, webcamErrorMessage } from './useWebcam';

const makeStream = () => {
  const tracks = [{ stop: vi.fn() }, { stop: vi.fn() }];
  return { stream: { getTracks: () => tracks } as unknown as MediaStream, tracks };
};

const stubCamera = (getUserMedia: ReturnType<typeof vi.fn>) =>
  Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: { getUserMedia } });

afterEach(() => {
  Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: undefined });
  vi.restoreAllMocks();
});

describe('useWebcam permission and cleanup', () => {
  it('never asks for the camera until start() is called', () => {
    const getUserMedia = vi.fn();
    stubCamera(getUserMedia);
    const view = renderHook(() => useWebcam());
    expect(getUserMedia).not.toHaveBeenCalled();
    expect(view.result.current.status).toBe('off');
    view.unmount();
    expect(getUserMedia).not.toHaveBeenCalled();
  });

  it('requests video only, then goes live', async () => {
    const { stream } = makeStream();
    const getUserMedia = vi.fn().mockResolvedValue(stream);
    stubCamera(getUserMedia);
    const view = renderHook(() => useWebcam());
    await act(async () => { await view.result.current.start(); });
    expect(getUserMedia).toHaveBeenCalledTimes(1);
    expect(getUserMedia.mock.calls[0][0]).toMatchObject({ audio: false, video: expect.anything() });
    expect(view.result.current.status).toBe('live');
  });

  it('stop() stops every track', async () => {
    const { stream, tracks } = makeStream();
    stubCamera(vi.fn().mockResolvedValue(stream));
    const view = renderHook(() => useWebcam());
    await act(async () => { await view.result.current.start(); });
    act(() => view.result.current.stop());
    expect(tracks.every((track) => track.stop.mock.calls.length === 1)).toBe(true);
    expect(view.result.current.status).toBe('off');
  });

  it('stops every track when the component unmounts', async () => {
    const { stream, tracks } = makeStream();
    stubCamera(vi.fn().mockResolvedValue(stream));
    const view = renderHook(() => useWebcam());
    await act(async () => { await view.result.current.start(); });
    view.unmount();
    expect(tracks.every((track) => track.stop.mock.calls.length === 1)).toBe(true);
  });

  it('stops a stream that arrives after the user already left', async () => {
    const { stream, tracks } = makeStream();
    let grant: (value: MediaStream) => void = () => undefined;
    stubCamera(vi.fn().mockReturnValue(new Promise<MediaStream>((resolve) => { grant = resolve; })));
    const view = renderHook(() => useWebcam());
    let started: Promise<void> = Promise.resolve();
    act(() => { started = view.result.current.start(); });
    expect(view.result.current.status).toBe('starting');
    view.unmount(); // left the page while the permission prompt was open
    await act(async () => { grant(stream); await started; });
    expect(tracks.every((track) => track.stop.mock.calls.length === 1)).toBe(true);
  });

  it('stops a stream that arrives after switching back to upload', async () => {
    const { stream, tracks } = makeStream();
    let grant: (value: MediaStream) => void = () => undefined;
    stubCamera(vi.fn().mockReturnValue(new Promise<MediaStream>((resolve) => { grant = resolve; })));
    const view = renderHook(() => useWebcam());
    let started: Promise<void> = Promise.resolve();
    act(() => { started = view.result.current.start(); });
    act(() => view.result.current.stop());
    await act(async () => { grant(stream); await started; });
    expect(tracks.every((track) => track.stop.mock.calls.length === 1)).toBe(true);
    expect(view.result.current.status).toBe('off');
  });
});

describe('useWebcam failures', () => {
  it.each([
    ['NotAllowedError', /denied/],
    ['SecurityError', /denied/],
    ['NotFoundError', /No camera was found/],
    ['NotReadableError', /Another application/],
    ['SomethingElse', /could not be started/],
  ])('%s gives a clear message and leaves the camera off', async (name, message) => {
    const error = Object.assign(new Error('boom'), { name });
    stubCamera(vi.fn().mockRejectedValue(error));
    const view = renderHook(() => useWebcam());
    await act(async () => { await view.result.current.start(); });
    await waitFor(() => expect(view.result.current.error).toMatch(message));
    expect(view.result.current.status).toBe('off');
  });

  it('explains that the browser has no camera support', async () => {
    const view = renderHook(() => useWebcam());
    await act(async () => { await view.result.current.start(); });
    expect(view.result.current.error).toBe('This browser cannot access a camera.');
    expect(view.result.current.status).toBe('off');
  });

  it('refuses to capture before the preview is ready', async () => {
    const view = renderHook(() => useWebcam());
    let photo: File | null = null;
    await act(async () => { photo = await view.result.current.capture(); });
    expect(photo).toBeNull();
    expect(view.result.current.error).toMatch(/not ready/);
  });

  it('maps unknown errors to the generic message', () => {
    expect(webcamErrorMessage('nope')).toBe('The camera could not be started.');
    expect(webcamErrorMessage(new DOMException('x', 'NotAllowedError'))).toMatch(/denied/);
  });
});
