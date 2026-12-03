import { useCallback, useEffect, useRef, useState } from 'react';

export type WebcamStatus = 'off' | 'starting' | 'live';

/** Turn a getUserMedia failure into a message the user can act on. */
export function webcamErrorMessage(error: unknown): string {
  const name = error instanceof DOMException || error instanceof Error ? error.name : '';
  if (name === 'NotAllowedError' || name === 'SecurityError') {
    return 'Camera access was denied. Allow the camera for this site in your browser settings, then try again.';
  }
  if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'No camera was found on this device.';
  if (name === 'NotReadableError' || name === 'AbortError') {
    return 'The camera is unavailable. Another application may be using it.';
  }
  return 'The camera could not be started.';
}

/**
 * Webcam capture. The camera permission is requested only when start() is called (never on load),
 * and every track is stopped by stop(), when the component unmounts, or if the permission prompt is
 * answered after the user has already left; otherwise the camera light would stay on.
 */
export function useWebcam() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const attempt = useRef(0);
  const [status, setStatus] = useState<WebcamStatus>('off');
  const [error, setError] = useState<string | null>(null);

  const release = useCallback(() => {
    attempt.current += 1; // invalidates a start() still waiting for the permission prompt
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  }, []);

  const stop = useCallback(() => {
    release();
    setStatus('off');
  }, [release]);

  const start = useCallback(async () => {
    if (streamRef.current) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('This browser cannot access a camera.');
      return;
    }
    const current = ++attempt.current;
    setError(null);
    setStatus('starting');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
      });
      if (attempt.current !== current) { // left the page or switched back while the prompt was open
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = stream;
      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        void Promise.resolve(video.play?.()).catch(() => undefined);
      }
      setStatus('live');
    } catch (err) {
      if (attempt.current !== current) return;
      setError(webcamErrorMessage(err));
      setStatus('off');
    }
  }, []);

  /** Draw the current video frame to a canvas and return it as a JPEG File. */
  const capture = useCallback(async (): Promise<File | null> => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) {
      setError('The camera is not ready yet. Wait for the preview, then try again.');
      return null;
    }
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext('2d');
    if (!context) {
      setError('The photo could not be captured.');
      return null;
    }
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.92));
    if (!blob) {
      setError('The photo could not be captured.');
      return null;
    }
    setError(null);
    return new File([blob], `webcam-${Date.now()}.jpg`, { type: 'image/jpeg' });
  }, []);

  useEffect(() => release, [release]);

  return { videoRef, status, error, start, stop, capture };
}
