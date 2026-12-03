// @vitest-environment jsdom
import { cleanup, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { FrameResult, VideoSession } from '../types/api';
import { VideoPage } from './VideoPage';

let state: Record<string, unknown>;
vi.mock('../App', () => ({ useApp: () => state }));
vi.mock('../components/VideoPlayer', () => ({ VideoPlayer: () => null }));

const latest: FrameResult = {
  timestamp_seconds: 12, source_width: 1280, source_height: 720,
  model: { name: 'ParkVision-Detector', version: '2', architecture: 'yolov8s' },
  counts: { empty: 7, occupied: 33, total: 40 }, detections: [],
  decode_time_ms: 9.5, inference_time_ms: 80.2, analysis_time_ms: 123.4, session_elapsed_ms: 5000,
};

const session = {
  id: 's1', source_type: 'upload', status: 'processing', revision: 3, created_at: '', updated_at: '',
  duration_seconds: 36, source_width: 1280, source_height: 720, current_timestamp_seconds: 12,
  analyzed_frontier_seconds: 12, frames_processed: 12, sample_fps: 1, latest, error: null, youtube_video_id: null,
} as VideoSession;

const base = {
  sessionId: 's1', frames: [], connection: 'live', busy: false,
  start: vi.fn(), stop: vi.fn(), reset: vi.fn(), reconnect: vi.fn(),
};

const card = () => screen.getByLabelText('Latency, server and client');
const cell = (who: 'Server' | 'Client') =>
  card().querySelector(`.latency-pair > div:nth-child(${who === 'Server' ? 1 : 2}) strong`)!.textContent;

afterEach(cleanup);

const renderPage = () => render(<MemoryRouter><VideoPage /></MemoryRouter>);

describe('VideoPage latency', () => {
  it('shows the server analysis time and the client delay side by side, each labelled', () => {
    state = { ...base, session, frameDelay: 187.46 };
    renderPage();
    expect(within(card()).getByText('Server')).toBeTruthy();
    expect(within(card()).getByText('Client')).toBeTruthy();
    expect(cell('Server')).toBe('123.4 ms');
    expect(cell('Client')).toBe('187.5 ms');
    expect(within(card()).getByText(/model inference 80\.2 ms/)).toBeTruthy();
    expect(within(card()).getByText(/Analysis on the API/)).toBeTruthy();
    expect(within(card()).getByText(/Browser delay/)).toBeTruthy();
  });

  it('says so when the client delay cannot be measured for a frame', () => {
    state = { ...base, session, frameDelay: null };
    renderPage();
    expect(cell('Server')).toBe('123.4 ms');
    expect(cell('Client')).toBe('—');
    expect(within(card()).getByText(/client delay unavailable for this frame/)).toBeTruthy();
  });

  it('shows no measure before the first frame', () => {
    state = { ...base, session: { ...session, latest: null, frames_processed: 0 }, frameDelay: null };
    renderPage();
    expect(cell('Server')).toBe('—');
    expect(cell('Client')).toBe('—');
    expect(within(card()).getByText('Play the video to measure both.')).toBeTruthy();
  });
});
