/**
 * AI Object Detection Studio — Backend API Client
 *
 * Modular REST adapter connecting the frontend to the Flask + OpenCV + YOLO26n
 * backend while allowing graceful fallback to Phase 1 preview mode when offline.
 */

const HEALTH_TIMEOUT_MS = 2500;

export async function checkBackendHealth() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);

  try {
    const response = await fetch('/api/health', {
      method: 'GET',
      signal: controller.signal,
      headers: { Accept: 'application/json' }
    });
    if (!response.ok) {
      return { online: false };
    }
    const data = await response.json();
    return {
      online: data.status === 'ok',
      ...data
    };
  } catch {
    return { online: false };
  } finally {
    clearTimeout(timer);
  }
}

export async function detectImageFile(file, baseConf = 0.25) {
  const formData = new FormData();
  formData.append('image', file);
  formData.append('conf', String(baseConf));

  let response;
  try {
    response = await fetch('/api/detect/image', {
      method: 'POST',
      body: formData
    });
  } catch {
    const err = new Error('Backend server is unreachable. Start Flask via python app.py.');
    err.isNetworkError = true;
    throw err;
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const msg = payload?.error || `Detection request failed (HTTP ${response.status}).`;
    const err = new Error(msg);
    err.status = response.status;
    err.isApiError = true;
    throw err;
  }

  return payload;
}

export async function detectWebcamFrame(frameBlob, baseConf = 0.25, signal = null) {
  const formData = new FormData();
  formData.append('frame', frameBlob, 'frame.jpg');
  formData.append('conf', String(baseConf));

  let response;
  try {
    response = await fetch('/api/detect/frame', {
      method: 'POST',
      body: formData,
      signal
    });
  } catch (err) {
    if (err?.name === 'AbortError') {
      const abortErr = new Error('Frame detection aborted');
      abortErr.isAbort = true;
      throw abortErr;
    }
    const netErr = new Error('Backend server is unreachable. Start Flask via python app.py.');
    netErr.isNetworkError = true;
    throw netErr;
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const msg = payload?.error || `Frame detection failed (HTTP ${response.status}).`;
    const apiErr = new Error(msg);
    apiErr.status = response.status;
    apiErr.isApiError = true;
    throw apiErr;
  }

  return payload;
}
