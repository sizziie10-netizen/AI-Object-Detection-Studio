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

export async function detectWebcamFrame(
  frameBlob,
  { baseConf = 0.25, track = false, signal = null } = {}
) {
  const formData = new FormData();
  formData.append('frame', frameBlob, 'frame.jpg');
  formData.append('conf', String(track ? 0.1 : baseConf));
  formData.append('track', track ? 'true' : 'false');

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

export async function resetTrackingSession() {
  try {
    const response = await fetch('/api/tracking/reset', {
      method: 'POST',
      headers: { Accept: 'application/json' }
    });
    if (!response.ok) {
      return { status: 'error' };
    }
    return await response.json();
  } catch {
    return { status: 'error' };
  }
}

export async function fetchSessions({ search = '', type = 'all', minConf = 0 } = {}) {
  const params = new URLSearchParams();
  if (search) params.set('search', search);
  if (type && type !== 'all') params.set('type', type);
  if (minConf > 0) params.set('min_conf', String(minConf));

  const response = await fetch(`/api/sessions?${params.toString()}`, {
    method: 'GET',
    headers: { Accept: 'application/json' }
  });
  if (!response.ok) {
    throw new Error(`Failed to fetch detection sessions (HTTP ${response.status}).`);
  }
  return await response.json();
}

export async function createSession(sessionPayload, { keepalive = false } = {}) {
  const response = await fetch('/api/sessions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(sessionPayload),
    keepalive
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(payload?.error || `Failed to save session (HTTP ${response.status}).`);
  }
  return payload;
}

export async function fetchSessionDetail(sessionUid) {
  const response = await fetch(`/api/sessions/${encodeURIComponent(sessionUid)}`, {
    method: 'GET',
    headers: { Accept: 'application/json' }
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(payload?.error || `Failed to load session details (HTTP ${response.status}).`);
  }
  return payload;
}

export async function deleteSessionById(sessionUid) {
  const response = await fetch(`/api/sessions/${encodeURIComponent(sessionUid)}`, {
    method: 'DELETE',
    headers: { Accept: 'application/json' }
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(payload?.error || `Failed to delete session (HTTP ${response.status}).`);
  }
  return payload;
}

export async function fetchAnalytics() {
  const response = await fetch('/api/analytics', {
    method: 'GET',
    headers: { Accept: 'application/json' }
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(payload?.error || `Failed to load analytics (HTTP ${response.status}).`);
  }
  return payload;
}

export function getSessionExportUrl(sessionUid, format = 'json') {
  return `/api/sessions/${encodeURIComponent(sessionUid)}/export?format=${encodeURIComponent(format)}`;
}
