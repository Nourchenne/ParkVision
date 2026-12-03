import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import { loadSample, SAMPLES } from './samples';

const demoDir = resolve(process.cwd(), '..', 'reports', 'demo', 'images');
const publicDir = resolve(process.cwd(), 'public', 'samples');

// "2012-10-13 06:58" -> "2012-10-13_06_58" (the start of the original file name)
const prefix = (time: string) => time.replace(' ', '_').replace(':', '_');

describe('example catalogue', () => {
  // minimal CSV split: the "scene" column is quoted and contains commas
  const cells = (line: string) => [...line.matchAll(/("([^"]*)"|[^,]*)(,|$)/g)]
    .slice(0, -1).map((match) => match[2] ?? match[1]);
  const rows = readFileSync(resolve(demoDir, 'selection.csv'), 'utf-8').trim().split(/\r?\n/).slice(1).map(cells);

  it('has eight uniquely named examples', () => {
    expect(SAMPLES).toHaveLength(8);
    expect(new Set(SAMPLES.map((s) => s.id)).size).toBe(8);
    expect(new Set(SAMPLES.map((s) => s.file)).size).toBe(8);
  });

  it.each(SAMPLES.map((sample) => [sample.id, sample] as const))('%s matches reports/demo/images', (_id, sample) => {
    const row = rows.find((fields) => fields[0].startsWith(prefix(sample.time)));
    expect(row, `no selection.csv row for ${sample.time}`).toBeTruthy();
    const [name, , , , , empty, occupied] = row!;
    expect(sample.expected).toEqual({ empty: Number(empty), occupied: Number(occupied) });
    // the file served to the browser is byte-identical to the documented demo photo
    expect(readFileSync(resolve(publicDir, sample.file)).equals(readFileSync(resolve(demoDir, name)))).toBe(true);
  });
});

describe('loadSample', () => {
  it('turns the served image into a File named after the example', async () => {
    const fetcher = vi.fn().mockResolvedValue(new Response(new Uint8Array([1, 2, 3]), {
      status: 200, headers: { 'content-type': 'image/jpeg' },
    }));
    const file = await loadSample(SAMPLES[0], fetcher);
    expect(fetcher).toHaveBeenCalledWith('/samples/sample-1.jpg');
    expect(file.name).toBe('sample-1.jpg');
    expect(file.type).toBe('image/jpeg');
    expect(file.size).toBe(3);
  });

  it('does not depend on Response.blob() returning a Blob this DOM understands', async () => {
    // CI (Node 22) returns a Blob from another realm that File() turns into "[object Blob]".
    const foreignBlob = { size: 3, type: 'image/jpeg' };
    const fetcher = vi.fn().mockResolvedValue({
      ok: true, status: 200, headers: new Headers({ 'content-type': 'image/jpeg' }),
      blob: async () => foreignBlob, arrayBuffer: async () => new Uint8Array([1, 2, 3]).buffer,
    });
    const file = await loadSample(SAMPLES[1], fetcher);
    expect(file.size).toBe(3);
    expect(file.type).toBe('image/jpeg');
  });

  it('falls back to image/jpeg when the server sends no usable content type', async () => {
    const fetcher = vi.fn().mockResolvedValue(new Response(new Uint8Array([1]), {
      status: 200, headers: { 'content-type': 'text/html; charset=utf-8' },
    }));
    expect((await loadSample(SAMPLES[2], fetcher)).type).toBe('image/jpeg');
  });

  it('rejects with a readable message when the image is missing', async () => {
    const fetcher = vi.fn().mockResolvedValue(new Response('', { status: 404 }));
    await expect(loadSample(SAMPLES[0], fetcher)).rejects.toThrow('Example image unavailable (404).');
  });
});
