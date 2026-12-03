import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Camera, CircleAlert, CloudUpload, ImageOff, ParkingSquare,
  ScanLine, Square, VideoOff } from 'lucide-react';
import { ConfidenceBar, LatencyCard, MetricCard, PageIntro, Panel } from '../components/UI';
import { SAMPLES, loadSample, type SampleImage } from '../data/samples';
import { useWebcam } from '../hooks/useWebcam';
import { api, ApiError } from '../services/api';
import { formatMs, timed } from '../services/latency';
import type { Prediction } from '../types/api';

export function ImagePage() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [activeSample, setActiveSample] = useState<SampleImage | null>(null);
  const [mode, setMode] = useState<'upload' | 'webcam'>('upload');
  const webcam = useWebcam();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{ prediction: Prediction; annotatedUrl: string; clientMs: number } | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    if (result) URL.revokeObjectURL(result.annotatedUrl);
  }, [previewUrl, result]);

  const selectFile = (value?: File, sample: SampleImage | null = null) => {
    if (!value) return;
    setActiveSample(sample);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    if (result) { URL.revokeObjectURL(result.annotatedUrl); setResult(null); }
    setError(null);
    setFile(value);
    setPreviewUrl(URL.createObjectURL(value));
  };

  const analyze = async (target: File | null = file) => {
    if (!target) return;
    setLoading(true);
    setError(null);
    try {
      // Time the /predict call itself (the visualization runs in parallel): this is the client-side
      // counterpart of the inference_time_ms that the server reports for the same request.
      const [{ value: prediction, ms: clientMs }, annotatedUrl] = await Promise.all([
        timed(() => api.predict(target)), api.predictVisualize(target)]);
      if (result) URL.revokeObjectURL(result.annotatedUrl);
      setResult({ prediction, annotatedUrl, clientMs });
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Image analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  // One click on an example: load it like a dropped file, then run the same analysis.
  const analyzeSample = async (sample: SampleImage) => {
    if (loading) return;
    setError(null);
    let sampleFile: File;
    try {
      sampleFile = await loadSample(sample);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Example image unavailable.');
      return;
    }
    selectFile(sampleFile, sample);
    await analyze(sampleFile);
  };

  // Back to upload turns the camera off; capturing goes through the same selectFile + analyze path.
  const chooseMode = (next: 'upload' | 'webcam') => {
    if (next === 'upload') webcam.stop();
    setMode(next);
  };

  const captureAndAnalyze = async () => {
    if (loading) return;
    const photo = await webcam.capture();
    if (!photo) return;
    selectFile(photo);
    await analyze(photo);
  };

  const counts = result?.prediction.counts;
  const detections = result?.prediction.detections ?? [];

  return <>
    <PageIntro eyebrow="IMAGE ANALYSIS" title="Analyze a single image"
      text="Upload a parking lot photo to run detection once, outside of a video session. Useful for a quick check, or for testing a shot from a gallery or a webcam." />
    <div className="image-page-grid">
      <div className="image-main">
        <Panel title="Source image" eyebrow="ORIGINAL">
          <div className="image-stage">{previewUrl ?
            <img src={previewUrl} alt="Selected parking lot" /> :
            <div className="image-empty"><ImageOff size={32} /><strong>No image selected</strong>
              <p>Choose a photo to preview it here.</p></div>}</div>
        </Panel>
        <Panel title="Résultats" eyebrow="LIVE METRICS" tone="red">
          <div className="metric-grid">
            <MetricCard label="Empty spaces" value={counts?.empty ?? '—'} detail={activeSample ? `Annotated: ${activeSample.expected.empty}` : 'This image'} tone="green" icon={<ParkingSquare size={19} />} />
            <MetricCard label="Occupied spaces" value={counts?.occupied ?? '—'} detail={activeSample ? `Annotated: ${activeSample.expected.occupied}` : 'This image'} tone="red" icon={<Square size={19} />} />
            <MetricCard label="Total detected" value={counts?.total ?? '—'} detail="Empty + occupied" tone="amber" icon={<ScanLine size={19} />} />
            <LatencyCard server={formatMs(result?.prediction.inference_time_ms)} serverNote="Model inference, measured by the API"
              client={formatMs(result?.clientMs)} clientNote="Browser round trip: upload, server work and response"
              footnote={result ? `Outside the model (network and serialization): ${formatMs(Math.max(0, result.clientMs - result.prediction.inference_time_ms))}`
                : 'Run an analysis to measure both.'} />
          </div>
        </Panel>
        <Panel title="Annotated result" eyebrow="DETECTION OUTPUT">
          <div className="image-stage">{result ?
            <img src={result.annotatedUrl} alt="Annotated parking lot with detected spaces" /> :
            <div className="image-empty"><ScanLine size={32} /><p>Run an analysis to see the annotated image here.</p></div>}</div>
        </Panel>
        <Panel title="Detected spaces" eyebrow="DETECTIONS" tone="blue">
          {detections.length > 0 ? <table className="detections-table">
            <thead><tr><th>Class</th><th>Confidence</th><th>Box (x1, y1, x2, y2)</th></tr></thead>
            <tbody>{detections.map((detection, index) => <tr key={`${result?.annotatedUrl}-${index}`}>
              <td><span className={`tag ${detection.class_name === 'space-empty' ? 'tag-empty' : 'tag-occupied'}`}>{detection.class_name}</span></td>
              <td><ConfidenceBar value={detection.confidence} kind={detection.class_name === 'space-empty' ? 'empty' : 'occupied'} /></td>
              <td>{detection.bbox.map((value) => value.toFixed(0)).join(', ')}</td>
            </tr>)}</tbody>
          </table> : <div className="empty-panel"><ScanLine size={30} /><strong>No detections yet</strong>
            <p>Analyze an image to list every detected parking space here.</p></div>}
        </Panel>
      </div>
      <div className="image-side">
        <Panel title="Image source" eyebrow="UPLOAD OR WEBCAM">
          <div className="source-tabs" role="group" aria-label="Image source">
            <button type="button" className={mode === 'upload' ? 'active' : ''} aria-pressed={mode === 'upload'}
              onClick={() => chooseMode('upload')}><CloudUpload size={14} /> Upload</button>
            <button type="button" className={mode === 'webcam' ? 'active' : ''} aria-pressed={mode === 'webcam'}
              onClick={() => chooseMode('webcam')}><Camera size={14} /> Webcam</button>
          </div>
          {mode === 'upload' ? (
            <div className={`drop-zone ${dragging ? 'dragging' : ''}`} role="button" tabIndex={0}
              onClick={() => fileInput.current?.click()} onKeyDown={(event) => {
                if (event.key === 'Enter' || event.key === ' ') fileInput.current?.click();
              }} onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)} onDrop={(event) => {
                event.preventDefault(); setDragging(false); selectFile(event.dataTransfer.files[0]);
              }}>
              <span className="drop-icon"><CloudUpload size={25} /></span>
              <strong>{file?.name ?? 'Drop a JPG or PNG here'}</strong>
              <span>{file ? `${(file.size / 1048576).toFixed(1)} MB · Click to change` : 'or click to browse your files'}</span>
              <input ref={fileInput} type="file" accept="image/jpeg,image/png,.jpg,.jpeg,.png" aria-label="Choose image file"
                onChange={(event) => selectFile(event.target.files?.[0])} hidden />
            </div>
          ) : (
            <div className="webcam-box">
              <div className="webcam-stage">
                <video ref={webcam.videoRef} muted playsInline aria-label="Webcam preview"
                  className={webcam.status === 'live' ? '' : 'hidden-video'} />
                {webcam.status !== 'live' && <div className="webcam-placeholder">
                  <VideoOff size={26} />
                  <span>{webcam.status === 'starting' ? 'Waiting for camera permission…' : 'The camera is off'}</span>
                </div>}
              </div>
              {webcam.status === 'live' ? <div className="webcam-actions">
                <button type="button" className="button button-primary" disabled={loading}
                  onClick={() => void captureAndAnalyze()}><Camera size={16} /> Capture &amp; analyze</button>
                <button type="button" className="button" onClick={webcam.stop}>Stop camera</button>
              </div> : <button type="button" className="button button-primary button-wide"
                disabled={webcam.status === 'starting'} onClick={() => void webcam.start()}>
                <Camera size={16} /> {webcam.status === 'starting' ? 'Starting…' : 'Start camera'}</button>}
              {webcam.error && <p className="inline-error"><CircleAlert size={17} />{webcam.error}</p>}
            </div>
          )}
          <button className="button button-primary button-wide" disabled={!file || loading} onClick={() => void analyze()}>
            {loading ? 'Analyzing…' : 'Analyze image'} <ArrowRight size={18} />
          </button>
          {error && <p className="inline-error"><CircleAlert size={17} />{error}</p>}
        </Panel>
        <Panel title="Example images" eyebrow="ONE-CLICK GALLERY">
          <p className="form-hint gallery-hint">Photos from the held-out PKLot test split. Click one to analyze it; the annotated count is shown below each photo.</p>
          <div className="sample-grid">
            {SAMPLES.map((sample) => <button key={sample.id} type="button" disabled={loading}
              className={`sample-card ${activeSample?.id === sample.id ? 'active' : ''}`}
              aria-pressed={activeSample?.id === sample.id} aria-label={`Analyze example: ${sample.label}`}
              onClick={() => void analyzeSample(sample)}>
              <img src={`/samples/${sample.file}`} alt="" loading="lazy" />
              <span className="sample-label">{sample.label}</span>
              <span className="sample-meta">{sample.time}</span>
              <span className="sample-expected">{sample.expected.empty} empty · {sample.expected.occupied} occupied</span>
            </button>)}
          </div>
        </Panel>
      </div>
    </div>
  </>;
}
