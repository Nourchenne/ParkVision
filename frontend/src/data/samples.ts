/**
 * Example images served from /samples (frontend/public/samples). They are the 8 in-domain demo
 * photos from the PKLot test split, copied from reports/demo/images; `expected` is the annotated
 * count from reports/demo/images/selection.csv, in the same order as docs/demo.md.
 */
export interface SampleImage {
  id: string;
  file: string;
  label: string;
  time: string;
  expected: { empty: number; occupied: number };
}

export const SAMPLES: SampleImage[] = [
  { id: 'sample-1', file: 'sample-1.jpg', label: 'Nearly empty, early morning', time: '2012-10-13 06:58', expected: { empty: 100, occupied: 0 } },
  { id: 'sample-2', file: 'sample-2.jpg', label: 'Almost full, bright sun', time: '2012-09-14 09:31', expected: { empty: 7, occupied: 93 } },
  { id: 'sample-3', file: 'sample-3.jpg', label: 'Mid-day, medium occupancy', time: '2012-09-14 13:01', expected: { empty: 59, occupied: 41 } },
  { id: 'sample-4', file: 'sample-4.jpg', label: 'Overexposed, harsh light', time: '2012-09-14 13:16', expected: { empty: 61, occupied: 39 } },
  { id: 'sample-5', file: 'sample-5.jpg', label: 'Late afternoon, low light', time: '2012-09-14 18:06', expected: { empty: 43, occupied: 57 } },
  { id: 'sample-6', file: 'sample-6.jpg', label: '40-space lot, almost full', time: '2013-03-15 12:00', expected: { empty: 7, occupied: 33 } },
  { id: 'sample-7', file: 'sample-7.jpg', label: '40-space lot, overcast', time: '2013-04-13 13:30', expected: { empty: 23, occupied: 17 } },
  { id: 'sample-8', file: 'sample-8.jpg', label: 'Dusk, lamps on', time: '2013-03-15 18:30', expected: { empty: 12, occupied: 28 } },
];

/** Fetch an example image and turn it into a File, exactly like a file chosen by the user. */
export async function loadSample(sample: SampleImage, fetcher: typeof fetch = fetch): Promise<File> {
  const response = await fetcher(`/samples/${sample.file}`);
  if (!response.ok) throw new Error(`Example image unavailable (${response.status}).`);
  // Read raw bytes rather than a Blob: a File built from another realm's Blob is stringified
  // ("[object Blob]") by some DOM implementations, which broke the tests on Node 22 in CI.
  const bytes = await response.arrayBuffer();
  const type = (response.headers.get('content-type') ?? '').split(';')[0].trim();
  return new File([bytes], sample.file, { type: type.startsWith('image/') ? type : 'image/jpeg' });
}
