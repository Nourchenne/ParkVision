// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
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

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const stubUrl = () => vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: vi.fn(() => 'blob:x'), revokeObjectURL: vi.fn() }));
const latencyCard = () => screen.getByLabelText('Latency, server and client');
const value = (card: HTMLElement, who: 'Server' | 'Client') =>
  card.querySelector(`.latency-pair > div:nth-child(${who === 'Server' ? 1 : 2}) strong`)!.textContent!;

describe('ImagePage latency', () => {
  it('labels the server and the client measure and shows neither before an analysis', () => {
    render(<ImagePage />);
    const card = latencyCard();
    expect(within(card).getByText('Server')).toBeTruthy();
    expect(within(card).getByText('Client')).toBeTruthy();
    expect(value(card, 'Server')).toBe('—');
    expect(value(card, 'Client')).toBe('—');
  });

  it('shows both measures side by side, the client one including the network wait', async () => {
    stubUrl();
    vi.spyOn(api, 'predict').mockImplementation(() => new Promise((resolve) => setTimeout(() => resolve(prediction), 60)));
    vi.spyOn(api, 'predictVisualize').mockResolvedValue('blob:annotated');
    render(<ImagePage />);
    fireEvent.change(screen.getByLabelText('Choose image file'),
      { target: { files: [new File(['x'], 'lot.jpg', { type: 'image/jpeg' })] } });
    fireEvent.click(screen.getByRole('button', { name: /Analyze image/ }));
    await waitFor(() => expect(value(latencyCard(), 'Server')).toBe('42.4 ms'));
    const client = parseFloat(value(latencyCard(), 'Client'));
    expect(client).toBeGreaterThanOrEqual(55); // the mocked call took about 60 ms
    expect(within(latencyCard()).getByText(/Outside the model \(network and serialization\): \d+\.\d ms/)).toBeTruthy();
  });

  it('times the /predict call only, not the parallel visualization', async () => {
    stubUrl();
    vi.spyOn(api, 'predict').mockResolvedValue(prediction);
    vi.spyOn(api, 'predictVisualize').mockImplementation(() => new Promise((resolve) => setTimeout(() => resolve('blob:annotated'), 250)));
    render(<ImagePage />);
    fireEvent.change(screen.getByLabelText('Choose image file'),
      { target: { files: [new File(['x'], 'lot.jpg', { type: 'image/jpeg' })] } });
    fireEvent.click(screen.getByRole('button', { name: /Analyze image/ }));
    await waitFor(() => expect(value(latencyCard(), 'Client')).not.toBe('—'), { timeout: 2000 });
    expect(parseFloat(value(latencyCard(), 'Client'))).toBeLessThan(150);
  });
});
