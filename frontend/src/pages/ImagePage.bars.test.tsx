// @vitest-environment jsdom
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ConfidenceBar } from '../components/UI';
import { api } from '../services/api';
import type { Prediction } from '../types/api';
import { ImagePage } from './ImagePage';

const prediction: Prediction = {
  model: { name: 'ParkVision-Detector', version: '2', architecture: 'yolov8s' },
  counts: { empty: 1, occupied: 2, total: 3 },
  detections: [
    { class_id: 0, class_name: 'space-empty', confidence: 0.912, bbox: [10, 20, 60, 90] },
    { class_id: 1, class_name: 'space-occupied', confidence: 0.55, bbox: [100, 120, 160, 190] },
    { class_id: 1, class_name: 'space-occupied', confidence: 0.2504, bbox: [200, 120, 260, 190] },
  ],
  inference_time_ms: 42.37,
};

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const analyze = async (annotated = 'blob:annotated-1') => {
  vi.spyOn(api, 'predictVisualize').mockResolvedValue(annotated);
  fireEvent.change(screen.getByLabelText('Choose image file'),
    { target: { files: [new File(['x'], 'lot.jpg', { type: 'image/jpeg' })] } });
  fireEvent.click(screen.getByRole('button', { name: /Analyze image/ }));
  await waitFor(() => expect(screen.getAllByRole('progressbar')).toHaveLength(3));
};

describe('confidence bars in the detections table', () => {
  it('gives every detection a bar whose width follows the confidence shown next to it', async () => {
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: vi.fn(() => 'blob:x'), revokeObjectURL: vi.fn() }));
    vi.spyOn(api, 'predict').mockResolvedValue(prediction);
    render(<ImagePage />);
    await analyze();
    const rows = screen.getAllByRole('row').slice(1); // skip the header
    expect(rows).toHaveLength(3);
    const expected = [['91.2%', 91.2, 'conf-empty'], ['55.0%', 55, 'conf-occupied'], ['25.0%', 25, 'conf-occupied']] as const;
    rows.forEach((row, index) => {
      const [text, percent, fillClass] = expected[index];
      expect(within(row).getByText(text)).toBeTruthy();
      const bar = within(row).getByRole('progressbar');
      expect(bar.getAttribute('aria-valuenow')).toBe(String(percent));
      expect(bar.getAttribute('aria-valuemin')).toBe('0');
      expect(bar.getAttribute('aria-valuemax')).toBe('100');
      const fill = bar.querySelector('.conf-fill') as HTMLElement;
      expect(fill.classList.contains(fillClass)).toBe(true);
      expect(fill.style.getPropertyValue('--conf')).toBe(`${percent}%`);
    });
  });

  it('shows no bar before any analysis', () => {
    render(<ImagePage />);
    expect(screen.queryAllByRole('progressbar')).toHaveLength(0);
  });

  it('replays the animation for a new result by mounting fresh bars', async () => {
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: vi.fn(() => 'blob:x'), revokeObjectURL: vi.fn() }));
    vi.spyOn(api, 'predict').mockResolvedValue(prediction);
    render(<ImagePage />);
    await analyze('blob:annotated-1');
    const firstBar = screen.getAllByRole('progressbar')[0];
    vi.spyOn(api, 'predictVisualize').mockResolvedValue('blob:annotated-2');
    fireEvent.click(screen.getByRole('button', { name: /Analyze image/ }));
    await waitFor(() => expect(screen.getAllByRole('progressbar')[0]).not.toBe(firstBar));
    expect(firstBar.isConnected).toBe(false); // the old bar was replaced, not reused, so the CSS animation restarts
  });
});

describe('ConfidenceBar', () => {
  it('clamps out-of-range values into 0 to 100', () => {
    const { rerender } = render(<ConfidenceBar value={1.4} kind="empty" />);
    expect(screen.getByRole('progressbar').getAttribute('aria-valuenow')).toBe('100');
    rerender(<ConfidenceBar value={-0.2} kind="empty" />);
    expect(screen.getByRole('progressbar').getAttribute('aria-valuenow')).toBe('0');
    expect(screen.getByText('0.0%')).toBeTruthy();
  });

  it('names the class in its accessible label', () => {
    render(<ConfidenceBar value={0.5} kind="occupied" />);
    expect(screen.getByRole('progressbar', { name: 'occupied confidence 50.0%' })).toBeTruthy();
  });
});

describe('bar styles', () => {
  const css = readFileSync(resolve(process.cwd(), 'src', 'styles.css'), 'utf-8');

  it('animate the width from zero to the value, and respect reduced motion', () => {
    expect(css).toMatch(/@keyframes conf-grow \{ from \{ width: 0; \} to \{ width: var\(--conf\); \} \}/);
    expect(css).toMatch(/\.conf-fill \{[^}]*animation: conf-grow/);
    expect(css).toMatch(/prefers-reduced-motion: reduce\) \{ \.conf-fill \{ animation: none; \} \}/);
  });

  it('do not reuse the video progress classes', () => {
    const source = readFileSync(resolve(process.cwd(), 'src', 'components', 'UI.tsx'), 'utf-8');
    const bar = source.slice(source.indexOf('export function ConfidenceBar'), source.indexOf('export function LatencyCard'));
    expect(bar).not.toMatch(/progress-track|progress-top/);
  });
});
