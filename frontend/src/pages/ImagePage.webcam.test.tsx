// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { api } from '../services/api';
import type { Prediction } from '../types/api';
import { ImagePage } from './ImagePage';

const prediction: Prediction = {
  model: { name: 'ParkVision-Detector', version: '2', architecture: 'yolov8s' },
  counts: { empty: 7, occupied: 93, total: 100 },
  detections: [{ class_id: 0, class_name: 'space-empty', confidence: 0.912, bbox: [10, 20, 60, 90] }],
  inference_time_ms: 42.37,
};

const makeStream = () => {
  const tracks = [{ stop: vi.fn() }, { stop: vi.fn() }];
  return { stream: { getTracks: () => tracks } as unknown as MediaStream, tracks };
};

const stubCamera = (getUserMedia: ReturnType<typeof vi.fn>) =>
  Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: { getUserMedia } });

const stubMediaElements = () => {
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined);
  vi.spyOn(HTMLVideoElement.prototype, 'videoWidth', 'get').mockReturnValue(1280);
  vi.spyOn(HTMLVideoElement.prototype, 'videoHeight', 'get').mockReturnValue(720);
  const drawImage = vi.fn();
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext')
    .mockReturnValue({ drawImage } as unknown as CanvasRenderingContext2D);
  vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((callback, type) =>
    callback(new Blob(['frame'], { type: type ?? 'image/jpeg' })));
  return drawImage;
};

const openWebcam = () => {
  fireEvent.click(screen.getByRole('button', { name: /Webcam/ }));
  fireEvent.click(screen.getByRole('button', { name: /Start camera/ }));
};

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: undefined });
});

describe('ImagePage webcam', () => {
  it('does not touch the camera on page load or when the Webcam tab is chosen', () => {
    const getUserMedia = vi.fn();
    stubCamera(getUserMedia);
    render(<ImagePage />);
    expect(getUserMedia).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: /Webcam/ }));
    expect(getUserMedia).not.toHaveBeenCalled(); // only "Start camera" asks for permission
  });

  it('captures a frame as a JPEG File and analyzes it like any other image', async () => {
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: vi.fn(() => 'blob:fake'), revokeObjectURL: vi.fn() }));
    stubCamera(vi.fn().mockResolvedValue(makeStream().stream));
    const drawImage = stubMediaElements();
    const predict = vi.spyOn(api, 'predict').mockResolvedValue(prediction);
    const visualize = vi.spyOn(api, 'predictVisualize').mockResolvedValue('blob:annotated');
    render(<ImagePage />);
    openWebcam();
    fireEvent.click(await screen.findByRole('button', { name: /Capture & analyze/ }));
    await waitFor(() => expect(screen.getByText('93')).toBeTruthy());
    expect(drawImage).toHaveBeenCalledTimes(1);
    const sent = predict.mock.calls[0][0];
    expect(sent).toBeInstanceOf(File);
    expect(sent.type).toBe('image/jpeg');
    expect(sent.name).toMatch(/^webcam-\d+\.jpg$/);
    expect(visualize).toHaveBeenCalledWith(sent);
    expect(screen.getByAltText('Selected parking lot')).toBeTruthy(); // preview goes through selectFile
    expect(screen.getByText('91.2%')).toBeTruthy();
  });

  it('switching back to Upload stops every camera track', async () => {
    const { stream, tracks } = makeStream();
    stubCamera(vi.fn().mockResolvedValue(stream));
    stubMediaElements();
    render(<ImagePage />);
    openWebcam();
    await screen.findByRole('button', { name: /Capture & analyze/ });
    fireEvent.click(screen.getByRole('button', { name: /Upload/ }));
    expect(tracks.every((track) => track.stop.mock.calls.length === 1)).toBe(true);
    expect(screen.getByText('Drop a JPG or PNG here')).toBeTruthy();
  });

  it('the Stop camera button stops every track', async () => {
    const { stream, tracks } = makeStream();
    stubCamera(vi.fn().mockResolvedValue(stream));
    stubMediaElements();
    render(<ImagePage />);
    openWebcam();
    fireEvent.click(await screen.findByRole('button', { name: 'Stop camera' }));
    expect(tracks.every((track) => track.stop.mock.calls.length === 1)).toBe(true);
    expect(screen.getByRole('button', { name: /Start camera/ })).toBeTruthy();
  });

  it('leaving the page stops every camera track', async () => {
    const { stream, tracks } = makeStream();
    stubCamera(vi.fn().mockResolvedValue(stream));
    stubMediaElements();
    const view = render(<ImagePage />);
    openWebcam();
    await screen.findByRole('button', { name: /Capture & analyze/ });
    view.unmount();
    expect(tracks.every((track) => track.stop.mock.calls.length === 1)).toBe(true);
  });

  it('shows the inline error when the camera permission is denied', async () => {
    stubCamera(vi.fn().mockRejectedValue(Object.assign(new Error('x'), { name: 'NotAllowedError' })));
    render(<ImagePage />);
    openWebcam();
    const message = await screen.findByText(/Camera access was denied/);
    expect(message.closest('.inline-error')).toBeTruthy();
    expect(screen.getByRole('button', { name: /Start camera/ })).toBeTruthy();
  });

  it('shows the inline error when there is no camera', async () => {
    stubCamera(vi.fn().mockRejectedValue(Object.assign(new Error('x'), { name: 'NotFoundError' })));
    render(<ImagePage />);
    openWebcam();
    const message = await screen.findByText('No camera was found on this device.');
    expect(message.closest('.inline-error')).toBeTruthy();
  });

  it('keeps the drop zone and the example gallery next to the webcam tab', () => {
    render(<ImagePage />);
    expect(screen.getByText('Drop a JPG or PNG here')).toBeTruthy();
    expect(screen.getAllByRole('button', { name: /^Analyze example:/ })).toHaveLength(8);
  });
});
