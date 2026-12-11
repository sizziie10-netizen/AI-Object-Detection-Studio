/**
 * AI Object Detection Studio — Application State & Interactive Controllers
 *
 * Modular architecture: swap `DEMO_SCENES` / simulated inference handlers
 * with Flask REST / WebSocket endpoints in Phase 2 without changing UI views.
 */

import {
  DEMO_SCENES,
  DEMO_UPLOAD_FALLBACK_DETECTIONS,
  DEMO_FPS_SERIES,
  DEMO_HISTORY_RECORDS
} from './mockData.js';
import { DetectionViewport } from './viewport.js';
import { initNavigation } from './navigation.js';
import { checkBackendHealth, detectImageFile, detectWebcamFrame } from './apiService.js';

class StudioApp {
  constructor() {
    this.state = {
      activeView: 'dashboard',
      activeSceneId: 'cam-01',
      liveSceneId: 'cam-01',
      threshold: 0.50,
      showBoxes: true,
      showLabels: true,
      showHudGrid: true,
      isStreaming: true,
      motionPhase: 0,
      fpsSeries: [...DEMO_FPS_SERIES],
      history: [...DEMO_HISTORY_RECORDS],
      uploadedImage: {
        name: 'Sample · Urban Crosswalk Frame',
        sizeLabel: 'Demo Preset',
        dimensions: '1600×900',
        src: null,
        isDemo: true,
        inferenceMs: null,
        model: 'yolo26n',
        device: 'demo',
        detections: DEMO_SCENES['sample-crosswalk'].detections
      },
      backend: {
        online: false,
        modelLoaded: false,
        device: 'cpu'
      },
      webcamStream: null,
      liveMode: 'simulated', // 'simulated' | 'webcam'
      webcamState: 'stopped', // 'stopped' | 'starting' | 'running' | 'paused'
      webcamIntervalMs: 500,
      webcamMetrics: {
        cameraFps: 0,
        processingFps: 0,
        inferenceMs: null,
        frameRes: '--',
        fpsSeries: []
      }
    };

    this.toastTimer = null;
    this.streamTimer = null;
    this.webcamLoopTimer = null;
    this.webcamAbortController = null;
    this.isFrameInFlight = false;
    this.webcamCompletedTimes = [];
    this.camFrameTimes = [];
    this.camFrameCallbackId = null;
    this.camLastVideoTime = -1;
    this.consecutiveWebcamErrors = 0;
    this.captureCanvas = document.createElement('canvas');
    this.captureCtx = this.captureCanvas.getContext('2d');
  }

  init() {
    this.initViewports();
    this.nav = initNavigation({
      onViewChange: (viewId) => {
        const previousView = this.state.activeView;
        this.state.activeView = viewId;
        if (previousView === 'live-camera' && viewId !== 'live-camera' && this.state.webcamState !== 'stopped') {
          this.stopWebcamSession({ quiet: true });
        }
        this.syncCurrentView();
      }
    });

    if (typeof window !== 'undefined') {
      window.addEventListener('beforeunload', () => this.stopWebcamSession({ quiet: true }));
    }

    this.bindDashboardControls();
    this.bindImageDetectionControls();
    this.bindLiveCameraControls();
    this.bindHistoryControls();
    this.bindModalControls();

    // Initial render across all views
    this.renderDashboardScene();
    this.renderImageSample('sample-crosswalk');
    this.renderLiveScene();
    this.renderRecentActivity();
    this.renderHistoryTable();
    this.startClockAndSimulation();
    this.refreshBackendStatus();
  }

  async refreshBackendStatus() {
    const health = await checkBackendHealth();
    this.state.backend = {
      online: Boolean(health.online),
      modelLoaded: Boolean(health.model_loaded),
      device: health.device || 'cpu'
    };
    this.updateBackendStatusUI();
  }

  updateBackendStatusUI() {
    const { online, modelLoaded, device } = this.state.backend;
    const sidebarVal = document.getElementById('sidebar-backend-status');
    const topbarText = document.getElementById('topbar-backend-text');
    const topbarDot = document.getElementById('topbar-backend-dot');
    const dropSub = document.getElementById('upload-dropzone-sub');

    if (online) {
      const stateWord = modelLoaded ? 'Model Loaded' : 'Lazy Ready';
      if (sidebarVal) sidebarVal.textContent = `Online · ${device.toUpperCase()} (${stateWord})`;
      if (topbarText) {
        topbarText.innerHTML = `<span class="topbar-status-prefix">Backend Online · </span>${modelLoaded ? 'YOLO26n Loaded' : 'YOLO26n Ready'}`;
      }
      if (topbarDot) topbarDot.classList.remove('status-dot--amber');
      if (dropSub) {
        dropSub.textContent = 'Supports PNG, JPG, WEBP (max 10 MB). Runs real YOLO26n CPU inference via Flask + OpenCV.';
      }
    } else {
      if (sidebarVal) sidebarVal.textContent = 'Offline (Demo Fallback)';
      if (topbarText) {
        topbarText.innerHTML = '<span class="topbar-status-prefix">Preview Mode · </span>Demo';
      }
      if (topbarDot) topbarDot.classList.add('status-dot--amber');
      if (dropSub) {
        dropSub.textContent = 'Flask backend offline — uploads preview locally with simulated DEMO DATA.';
      }
    }
  }

  initViewports() {
    this.dashboardViewport = new DetectionViewport({
      frameEl: document.getElementById('dash-viewport-frame'),
      canvasEl: document.getElementById('dash-canvas'),
      imageEl: document.getElementById('dash-image'),
      videoEl: document.getElementById('dash-video'),
      bboxLayerEl: document.getElementById('dash-bbox-layer'),
      hudGridEl: document.getElementById('dash-hud-grid'),
      scanlineEl: document.getElementById('dash-scanline')
    });

    this.dashboardViewport.onHoverDetection = (detId) => {
      this.highlightDetectionRow('dash-detection-list', detId);
    };

    this.imageViewport = new DetectionViewport({
      frameEl: document.getElementById('img-viewport-frame'),
      canvasEl: document.getElementById('img-canvas'),
      imageEl: document.getElementById('img-preview'),
      videoEl: null,
      bboxLayerEl: document.getElementById('img-bbox-layer'),
      hudGridEl: document.getElementById('img-hud-grid'),
      scanlineEl: null
    });

    this.imageViewport.onHoverDetection = (detId) => {
      this.highlightDetectionRow('img-detection-list', detId);
    };

    this.liveViewport = new DetectionViewport({
      frameEl: document.getElementById('live-viewport-frame'),
      canvasEl: document.getElementById('live-canvas'),
      imageEl: null,
      videoEl: document.getElementById('live-video'),
      bboxLayerEl: document.getElementById('live-bbox-layer'),
      hudGridEl: document.getElementById('live-hud-grid'),
      scanlineEl: document.getElementById('live-scanline')
    });

    this.liveViewport.onHoverDetection = (detId) => {
      this.highlightDetectionRow('live-detection-list', detId);
    };
  }

  bindDashboardControls() {
    const sceneSelect = document.getElementById('dash-scene-select');
    const playBtn = document.getElementById('dash-play-btn');
    const boxesBtn = document.getElementById('dash-boxes-btn');
    const labelsBtn = document.getElementById('dash-labels-btn');
    const gridBtn = document.getElementById('dash-grid-btn');
    const thresholdInput = document.getElementById('dash-threshold');
    const viewAllHistoryBtn = document.getElementById('dash-view-history-btn');

    if (sceneSelect) {
      sceneSelect.addEventListener('change', (e) => {
        this.state.activeSceneId = e.target.value;
        this.renderDashboardScene();
      });
    }

    if (playBtn) {
      playBtn.addEventListener('click', () => {
        this.state.isStreaming = !this.state.isStreaming;
        this.updateStreamButtons();
      });
    }

    if (boxesBtn) {
      boxesBtn.addEventListener('click', () => {
        this.setShowBoxes(!this.state.showBoxes);
      });
    }

    if (labelsBtn) {
      labelsBtn.addEventListener('click', () => {
        this.setShowLabels(!this.state.showLabels);
      });
    }

    if (gridBtn) {
      gridBtn.addEventListener('click', () => {
        this.state.showHudGrid = !this.state.showHudGrid;
        this.dashboardViewport.setShowHudGrid(this.state.showHudGrid);
        gridBtn.classList.toggle('is-toggled', this.state.showHudGrid);
      });
    }

    if (thresholdInput) {
      thresholdInput.addEventListener('input', (e) => {
        this.setThreshold(parseFloat(e.target.value));
      });
    }

    if (viewAllHistoryBtn) {
      viewAllHistoryBtn.addEventListener('click', () => {
        this.nav.navigateTo('history');
      });
    }
  }

  bindImageDetectionControls() {
    const dropzone = document.getElementById('upload-dropzone');
    const fileInput = document.getElementById('image-file-input');
    const browseBtn = document.getElementById('upload-browse-btn');
    const loadCrosswalkBtn = document.getElementById('load-sample-crosswalk');
    const loadPerimeterBtn = document.getElementById('load-sample-perimeter');
    const clearBtn = document.getElementById('clear-upload-btn');
    const boxesBtn = document.getElementById('img-boxes-btn');
    const labelsBtn = document.getElementById('img-labels-btn');
    const thresholdInput = document.getElementById('img-threshold');
    const copyJsonBtn = document.getElementById('img-copy-json-btn');

    const triggerPicker = () => {
      if (fileInput) fileInput.click();
    };

    if (browseBtn) {
      browseBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        triggerPicker();
      });
    }

    if (dropzone) {
      dropzone.addEventListener('click', triggerPicker);
      dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('is-dragover');
      });
      dropzone.addEventListener('dragleave', () => {
        dropzone.classList.remove('is-dragover');
      });
      dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('is-dragover');
        const file = e.dataTransfer?.files?.[0];
        if (file) this.handleImageFile(file);
      });
    }

    if (fileInput) {
      fileInput.addEventListener('change', (e) => {
        const file = e.target.files?.[0];
        if (file) this.handleImageFile(file);
        fileInput.value = '';
      });
    }

    if (loadCrosswalkBtn) {
      loadCrosswalkBtn.addEventListener('click', () => this.renderImageSample('sample-crosswalk'));
    }
    if (loadPerimeterBtn) {
      loadPerimeterBtn.addEventListener('click', () => this.renderImageSample('cam-01'));
    }
    if (clearBtn) {
      clearBtn.addEventListener('click', () => this.renderImageSample('sample-crosswalk'));
    }

    if (boxesBtn) {
      boxesBtn.addEventListener('click', () => this.setShowBoxes(!this.state.showBoxes));
    }
    if (labelsBtn) {
      labelsBtn.addEventListener('click', () => this.setShowLabels(!this.state.showLabels));
    }
    if (thresholdInput) {
      thresholdInput.addEventListener('input', (e) => this.setThreshold(parseFloat(e.target.value)));
    }
    if (copyJsonBtn) {
      copyJsonBtn.addEventListener('click', () => this.copyDetectionJson());
    }
    const errCloseBtn = document.getElementById('img-error-close');
    if (errCloseBtn) {
      errCloseBtn.addEventListener('click', () => this.hideImageError());
    }
  }

  bindLiveCameraControls() {
    const simModeBtn = document.getElementById('live-mode-sim');
    const webcamModeBtn = document.getElementById('live-mode-webcam');
    const playBtn = document.getElementById('live-play-btn');
    const camStartBtn = document.getElementById('live-cam-start-btn');
    const camPauseBtn = document.getElementById('live-cam-pause-btn');
    const camStopBtn = document.getElementById('live-cam-stop-btn');
    const intervalSelect = document.getElementById('live-interval-select');
    const snapshotBtn = document.getElementById('live-snapshot-btn');
    const boxesBtn = document.getElementById('live-boxes-btn');
    const labelsBtn = document.getElementById('live-labels-btn');
    const thresholdInput = document.getElementById('live-threshold');
    const liveSceneSelect = document.getElementById('live-scene-select');
    const errCloseBtn = document.getElementById('live-error-close');

    if (simModeBtn) {
      simModeBtn.addEventListener('click', () => this.switchLiveMode('simulated'));
    }
    if (webcamModeBtn) {
      webcamModeBtn.addEventListener('click', () => this.switchLiveMode('webcam'));
    }
    if (playBtn) {
      playBtn.addEventListener('click', () => {
        this.state.isStreaming = !this.state.isStreaming;
        this.updateStreamButtons();
      });
    }
    if (camStartBtn) {
      camStartBtn.addEventListener('click', () => this.startWebcamSession());
    }
    if (camPauseBtn) {
      camPauseBtn.addEventListener('click', () => this.toggleWebcamPause());
    }
    if (camStopBtn) {
      camStopBtn.addEventListener('click', () => this.stopWebcamSession());
    }
    if (intervalSelect) {
      intervalSelect.addEventListener('change', (e) => {
        const parsed = parseInt(e.target.value, 10);
        if (!Number.isNaN(parsed)) {
          this.state.webcamIntervalMs = parsed;
          this.showToast(`Webcam inference interval set to ${parsed}ms`);
        }
      });
    }
    if (snapshotBtn) {
      snapshotBtn.addEventListener('click', () => this.captureLiveSnapshot());
    }
    if (boxesBtn) {
      boxesBtn.addEventListener('click', () => this.setShowBoxes(!this.state.showBoxes));
    }
    if (labelsBtn) {
      labelsBtn.addEventListener('click', () => this.setShowLabels(!this.state.showLabels));
    }
    if (thresholdInput) {
      thresholdInput.addEventListener('input', (e) => this.setThreshold(parseFloat(e.target.value)));
    }
    if (liveSceneSelect) {
      liveSceneSelect.addEventListener('change', (e) => {
        this.state.liveSceneId = e.target.value;
        this.renderLiveScene();
      });
    }
    if (errCloseBtn) {
      errCloseBtn.addEventListener('click', () => this.hideLiveError());
    }
  }

  bindHistoryControls() {
    const searchInput = document.getElementById('history-search');
    const typeSelect = document.getElementById('history-type-filter');
    const confSelect = document.getElementById('history-conf-filter');
    const resetBtn = document.getElementById('history-reset-btn');

    const rerender = () => this.renderHistoryTable();

    if (searchInput) searchInput.addEventListener('input', rerender);
    if (typeSelect) typeSelect.addEventListener('change', rerender);
    if (confSelect) confSelect.addEventListener('change', rerender);
    if (resetBtn) {
      resetBtn.addEventListener('click', () => {
        if (searchInput) searchInput.value = '';
        if (typeSelect) typeSelect.value = 'all';
        if (confSelect) confSelect.value = '0';
        rerender();
      });
    }
  }

  bindModalControls() {
    const modal = document.getElementById('event-modal');
    const closeBtn = document.getElementById('modal-close-btn');
    const loadSceneBtn = document.getElementById('modal-load-scene-btn');

    const closeModal = () => {
      if (modal) modal.classList.remove('is-open');
    };

    if (closeBtn) closeBtn.addEventListener('click', closeModal);
    if (modal) {
      modal.addEventListener('click', (e) => {
        if (e.target === modal) closeModal();
      });
    }
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') closeModal();
    });

    if (loadSceneBtn) {
      loadSceneBtn.addEventListener('click', () => {
        const sceneId = loadSceneBtn.dataset.sceneId || 'cam-01';
        this.state.activeSceneId = sceneId;
        const dashSelect = document.getElementById('dash-scene-select');
        if (dashSelect) dashSelect.value = sceneId;
        closeModal();
        this.nav.navigateTo('dashboard');
        this.renderDashboardScene();
        this.showToast(`Loaded ${DEMO_SCENES[sceneId]?.name || sceneId} into Dashboard`);
      });
    }
  }

  setThreshold(val) {
    this.state.threshold = val;
    const formatted = `${Math.round(val * 100)}%`;

    ['dash-threshold', 'img-threshold', 'live-threshold'].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.value = String(val);
    });
    ['dash-threshold-val', 'img-threshold-val', 'live-threshold-val'].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.textContent = formatted;
    });

    this.dashboardViewport.setThreshold(val);
    this.imageViewport.setThreshold(val);
    this.liveViewport.setThreshold(val);

    this.updateDashboardMetrics();
    this.updateImageInspector();
    this.updateLiveInspector();
  }

  setShowBoxes(visible) {
    this.state.showBoxes = visible;
    this.dashboardViewport.setShowBoxes(visible);
    this.imageViewport.setShowBoxes(visible);
    this.liveViewport.setShowBoxes(visible);

    ['dash-boxes-btn', 'img-boxes-btn', 'live-boxes-btn'].forEach((id) => {
      const btn = document.getElementById(id);
      if (btn) {
        btn.classList.toggle('is-toggled', visible);
        btn.textContent = visible ? 'Boxes: On' : 'Boxes: Off';
      }
    });
  }

  setShowLabels(visible) {
    this.state.showLabels = visible;
    this.dashboardViewport.setShowLabels(visible);
    this.imageViewport.setShowLabels(visible);
    this.liveViewport.setShowLabels(visible);

    ['dash-labels-btn', 'img-labels-btn', 'live-labels-btn'].forEach((id) => {
      const btn = document.getElementById(id);
      if (btn) {
        btn.classList.toggle('is-toggled', visible);
        btn.textContent = visible ? 'Labels: On' : 'Labels: Off';
      }
    });
  }

  updateStreamButtons() {
    const running = this.state.isStreaming;
    ['dash-play-btn', 'live-play-btn'].forEach((id) => {
      const btn = document.getElementById(id);
      if (btn) btn.textContent = running ? 'Pause Stream' : 'Resume Stream';
    });

    const dashScan = document.getElementById('dash-scanline');
    const liveScan = document.getElementById('live-scanline');
    if (dashScan) dashScan.classList.toggle('is-paused', !running);
    if (liveScan && this.state.liveMode === 'simulated') {
      liveScan.classList.toggle('is-paused', !running);
    }

    const statusText = document.getElementById('dash-pipeline-status');
    if (statusText) {
      statusText.textContent = running ? 'Streaming (Demo)' : 'Paused (Demo)';
    }
  }

  syncCurrentView() {
    if (this.state.activeView === 'dashboard') {
      this.renderDashboardScene();
    } else if (this.state.activeView === 'live-camera') {
      this.renderLiveScene();
    }
  }

  renderDashboardScene() {
    const scene = DEMO_SCENES[this.state.activeSceneId] || DEMO_SCENES['cam-01'];
    this.dashboardViewport.showScene(scene, this.state.motionPhase);

    const hudSource = document.getElementById('dash-hud-source');
    const hudRes = document.getElementById('dash-hud-res');
    if (hudSource) hudSource.textContent = scene.name;
    if (hudRes) hudRes.textContent = scene.resolution;

    this.updateDashboardMetrics();
  }

  updateDashboardMetrics() {
    const scene = DEMO_SCENES[this.state.activeSceneId] || DEMO_SCENES['cam-01'];
    const filtered = this.dashboardViewport.getFilteredDetections();
    const total = filtered.length;
    const avgConf = total
      ? (filtered.reduce((sum, d) => sum + d.confidence, 0) / total) * 100
      : 0;

    const kpiCount = document.getElementById('kpi-total-objects');
    const kpiCountSub = document.getElementById('kpi-total-sub');
    const kpiFps = document.getElementById('kpi-fps');
    const kpiLatency = document.getElementById('kpi-latency');
    const kpiConf = document.getElementById('kpi-avg-conf');
    const kpiConfBar = document.getElementById('kpi-conf-bar');

    const latestFps = this.state.fpsSeries[this.state.fpsSeries.length - 1] || scene.fpsBase;
    const latency = (1000 / latestFps).toFixed(1);

    if (kpiCount) kpiCount.textContent = String(total);
    if (kpiCountSub) {
      kpiCountSub.textContent = `${scene.detections.length - total} filtered below ${Math.round(this.state.threshold * 100)}%`;
    }
    if (kpiFps) kpiFps.innerHTML = `${latestFps.toFixed(1)}<span class="kpi-unit">FPS</span>`;
    if (kpiLatency) kpiLatency.textContent = `${latency} ms / frame`;
    if (kpiConf) kpiConf.innerHTML = `${avgConf.toFixed(1)}<span class="kpi-unit">%</span>`;
    if (kpiConfBar) kpiConfBar.style.width = `${Math.min(100, avgConf)}%`;

    this.renderDetectionList('dash-detection-list', filtered, this.dashboardViewport);
    this.renderClassBreakdown('dash-class-bars', filtered);
    this.renderSparkline('dash-fps-sparkline', this.state.fpsSeries);
  }

  renderImageSample(sceneId) {
    this.hideImageError();
    this.setImageLoading(false);
    const scene = DEMO_SCENES[sceneId] || DEMO_SCENES['sample-crosswalk'];
    this.state.uploadedImage = {
      name: scene.name,
      sizeLabel: 'Demo Frame',
      dimensions: scene.resolution,
      src: null,
      sceneId,
      isDemo: true,
      inferenceMs: null,
      model: 'yolo26n',
      device: 'demo',
      detections: scene.detections
    };
    this.imageViewport.showScene(scene, 0);
    this.updateImageInspector();
  }

  setImageLoading(loading, message = 'Running YOLO26n inference on CPU...') {
    const overlay = document.getElementById('img-loading-overlay');
    const textEl = document.getElementById('img-loading-text');
    if (textEl) textEl.textContent = message;
    if (overlay) overlay.classList.toggle('is-active', loading);
  }

  showImageError(message) {
    const banner = document.getElementById('img-error-banner');
    const textEl = document.getElementById('img-error-text');
    if (textEl) textEl.textContent = message;
    if (banner) banner.classList.add('is-visible');
  }

  hideImageError() {
    const banner = document.getElementById('img-error-banner');
    if (banner) banner.classList.remove('is-visible');
  }

  handleImageFile(file) {
    this.hideImageError();
    const allowedTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/webp'];
    const ext = file.name.includes('.') ? file.name.split('.').pop().toLowerCase() : '';
    const allowedExts = ['png', 'jpg', 'jpeg', 'webp'];

    if (!allowedTypes.includes(file.type) && !allowedExts.includes(ext)) {
      const msg = `Unsupported file "${file.name}". Please choose a PNG, JPG, JPEG, or WEBP image.`;
      this.showImageError(msg);
      this.showToast(msg);
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      const msg = `"${file.name}" exceeds the 10 MB upload limit.`;
      this.showImageError(msg);
      this.showToast(msg);
      return;
    }

    const reader = new FileReader();
    reader.onload = async (e) => {
      const dataUrl = e.target?.result;
      if (!dataUrl) return;

      const sizeKb = (file.size / 1024).toFixed(1);

      // Show immediate image preview while waiting for backend inference
      this.state.uploadedImage = {
        name: file.name,
        sizeLabel: `${sizeKb} KB`,
        dimensions: 'Detecting...',
        src: dataUrl,
        sceneId: null,
        isDemo: false,
        inferenceMs: null,
        model: 'yolo26n',
        device: 'cpu',
        detections: []
      };
      this.imageViewport.showUploadedImage(dataUrl, []);
      this.updateImageInspector();

      const loadingMsg = this.state.backend.modelLoaded
        ? 'Running YOLO26n inference on CPU...'
        : 'Running YOLO26n inference on CPU (first request loads model)...';
      this.setImageLoading(true, loadingMsg);

      try {
        const result = await detectImageFile(file, 0.25);
        this.state.backend.online = true;
        this.state.backend.modelLoaded = true;
        this.state.backend.device = result.device || 'cpu';
        this.updateBackendStatusUI();

        const dims = `${result.image?.width || 0}×${result.image?.height || 0}`;
        this.state.uploadedImage = {
          name: file.name,
          sizeLabel: `${sizeKb} KB`,
          dimensions: dims,
          src: dataUrl,
          sceneId: null,
          isDemo: false,
          inferenceMs: result.inference_ms,
          model: result.model || 'yolo26n',
          device: result.device || 'cpu',
          detections: result.detections || []
        };

        this.imageViewport.showUploadedImage(dataUrl, result.detections || []);
        this.updateImageInspector();
        this.recordRealImageDetection(file.name, result);
        this.showToast(
          `YOLO26n detected ${result.count} object${result.count === 1 ? '' : 's'} in ${result.inference_ms} ms`
        );
      } catch (err) {
        if (err.isNetworkError) {
          this.state.backend.online = false;
          this.updateBackendStatusUI();
          this.showImageError(
            'Flask backend is offline. Showing local preview with simulated DEMO DATA.'
          );
          const probe = new Image();
          probe.onload = () => {
            this.state.uploadedImage = {
              name: file.name,
              sizeLabel: `${sizeKb} KB`,
              dimensions: `${probe.naturalWidth}×${probe.naturalHeight}`,
              src: dataUrl,
              sceneId: null,
              isDemo: true,
              inferenceMs: null,
              model: 'yolo26n',
              device: 'demo',
              detections: DEMO_UPLOAD_FALLBACK_DETECTIONS
            };
            this.imageViewport.showUploadedImage(dataUrl, DEMO_UPLOAD_FALLBACK_DETECTIONS);
            this.updateImageInspector();
          };
          probe.src = dataUrl;
        } else {
          this.showImageError(err.message || 'Image detection failed.');
          this.showToast(err.message || 'Image detection failed.');
        }
      } finally {
        this.setImageLoading(false);
      }
    };
    reader.readAsDataURL(file);
  }

  recordRealImageDetection(filename, result) {
    const now = new Date();
    const ts = now.toISOString().replace('T', ' ').slice(0, 19);
    const counts = result.class_counts || {};
    const objects = Object.entries(counts).map(([label, count]) => ({ label, count }));

    const record = {
      id: `EVT-${Math.floor(9100 + Math.random() * 899)}`,
      timestamp: ts,
      source: filename,
      sourceType: 'Image Upload',
      sceneId: null,
      isDemo: false,
      objects: objects.length ? objects : [{ label: 'none', count: 0 }],
      totalCount: result.count || 0,
      avgConfidence: result.avg_confidence || 0,
      latencyMs: result.inference_ms || 0,
      status: 'YOLO26n (CPU)'
    };

    this.state.history.unshift(record);
    this.renderRecentActivity();
    this.renderHistoryTable();
  }

  updateImageInspector() {
    const meta = this.state.uploadedImage;
    const filtered = this.imageViewport.getFilteredDetections();
    const filteredCount = filtered.length;
    const avgConf = filteredCount
      ? (filtered.reduce((sum, d) => sum + d.confidence, 0) / filteredCount) * 100
      : 0;

    const elName = document.getElementById('img-meta-name');
    const elDim = document.getElementById('img-meta-dim');
    const elSize = document.getElementById('img-meta-size');
    const elCount = document.getElementById('img-meta-count');
    const elAvgConf = document.getElementById('img-meta-avg-conf');
    const elLatency = document.getElementById('img-meta-latency');

    const hudSource = document.getElementById('img-hud-source');
    const hudRes = document.getElementById('img-hud-res');
    const hudMode = document.getElementById('img-hud-mode');
    const hudPipeline = document.getElementById('img-hud-pipeline');
    const stageBadge = document.getElementById('img-stage-badge');
    const detBadge = document.getElementById('img-detections-badge');

    if (elName) elName.textContent = meta.name;
    if (elDim) elDim.textContent = meta.dimensions;
    if (elSize) elSize.textContent = meta.sizeLabel;
    if (elCount) {
      elCount.textContent = `${filteredCount} object${filteredCount === 1 ? '' : 's'}${meta.isDemo ? ' (Demo)' : ''}`;
    }
    if (elAvgConf) {
      elAvgConf.textContent = filteredCount ? `${avgConf.toFixed(1)}%` : '0.0%';
    }
    if (elLatency) {
      elLatency.textContent = meta.inferenceMs !== null ? `${meta.inferenceMs.toFixed(1)} ms (CPU)` : 'Demo Preset';
    }

    if (hudSource) hudSource.textContent = meta.name;
    if (hudRes) hudRes.textContent = meta.dimensions;

    const badgeText = meta.isDemo ? 'DEMO DATA' : 'LIVE INFERENCE';
    const badgeClass = meta.isDemo ? 'demo-badge' : 'live-badge';
    if (stageBadge) {
      stageBadge.textContent = badgeText;
      stageBadge.className = badgeClass;
    }
    if (detBadge) {
      detBadge.textContent = badgeText;
      detBadge.className = badgeClass;
    }
    if (hudMode) {
      hudMode.textContent = meta.isDemo
        ? 'SIMULATED BBOX OVERLAY · DEMO DATA'
        : 'YOLO26n CPU INFERENCE · LIVE';
    }
    if (hudPipeline) {
      hudPipeline.textContent = meta.isDemo
        ? 'YOLO26n · Demo Preset'
        : `YOLO26n · CPU (${meta.inferenceMs ?? '--'} ms)`;
    }

    this.renderDetectionList('img-detection-list', filtered, this.imageViewport);
  }

  copyDetectionJson() {
    const filtered = this.imageViewport.getFilteredDetections();
    const meta = this.state.uploadedImage;
    const payload = {
      model: meta.isDemo ? 'yolo26n (demo-mode)' : meta.model || 'yolo26n',
      device: meta.device || 'cpu',
      inference_ms: meta.inferenceMs,
      source: meta.name,
      dimensions: meta.dimensions,
      confidence_threshold: this.state.threshold,
      count: filtered.length,
      detections: filtered
    };
    const jsonStr = JSON.stringify(payload, null, 2);
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(jsonStr).then(() => {
        this.showToast(`${meta.isDemo ? 'Demo' : 'Detection'} JSON copied to clipboard`);
      }).catch(() => {
        this.showToast('JSON preview prepared (clipboard unavailable)');
      });
    } else {
      this.showToast('Clipboard API unavailable in this browser context');
    }
  }

  showLiveError(message) {
    const banner = document.getElementById('live-error-banner');
    const textEl = document.getElementById('live-error-text');
    if (textEl) textEl.textContent = message;
    if (banner) banner.classList.add('is-visible');
  }

  hideLiveError() {
    const banner = document.getElementById('live-error-banner');
    if (banner) banner.classList.remove('is-visible');
  }

  switchLiveMode(mode) {
    this.hideLiveError();
    const simBtn = document.getElementById('live-mode-sim');
    const camBtn = document.getElementById('live-mode-webcam');

    if (mode === 'simulated') {
      this.stopWebcamSession({ quiet: true });
      this.state.liveMode = 'simulated';
      if (simBtn) simBtn.classList.add('is-toggled');
      if (camBtn) camBtn.classList.remove('is-toggled');
      this.syncLiveModeUI();
      this.renderLiveScene();
      return;
    }

    this.state.liveMode = 'webcam';
    if (simBtn) simBtn.classList.remove('is-toggled');
    if (camBtn) camBtn.classList.add('is-toggled');
    this.liveViewport.clearWebcamStream();
    if (this.liveViewport.canvasEl) {
      this.liveViewport.canvasEl.style.display = 'none';
    }
    this.syncLiveModeUI();
    this.updateLiveInspector();
  }

  syncLiveModeUI() {
    const isWebcam = this.state.liveMode === 'webcam';
    const running = this.state.webcamState === 'running';
    const paused = this.state.webcamState === 'paused';
    const starting = this.state.webcamState === 'starting';
    const active = running || paused;

    const sceneSelect = document.getElementById('live-scene-select');
    const simPlayBtn = document.getElementById('live-play-btn');
    const camStartBtn = document.getElementById('live-cam-start-btn');
    const camPauseBtn = document.getElementById('live-cam-pause-btn');
    const camStopBtn = document.getElementById('live-cam-stop-btn');
    const intervalWrap = document.getElementById('live-interval-wrap');
    const idleOverlay = document.getElementById('live-idle-overlay');
    const snapshotBtn = document.getElementById('live-snapshot-btn');
    const liveScan = document.getElementById('live-scanline');

    if (sceneSelect) sceneSelect.style.display = isWebcam ? 'none' : 'inline-flex';
    if (simPlayBtn) simPlayBtn.style.display = isWebcam ? 'none' : 'inline-flex';
    if (camStartBtn) {
      camStartBtn.style.display = isWebcam ? 'inline-flex' : 'none';
      camStartBtn.disabled = active || starting;
      camStartBtn.textContent = starting ? 'Starting...' : 'Start';
    }
    if (camPauseBtn) {
      camPauseBtn.style.display = isWebcam ? 'inline-flex' : 'none';
      camPauseBtn.disabled = !active;
      camPauseBtn.textContent = paused ? 'Resume' : 'Pause';
    }
    if (camStopBtn) {
      camStopBtn.style.display = isWebcam ? 'inline-flex' : 'none';
      camStopBtn.disabled = !active && !starting;
    }
    if (intervalWrap) intervalWrap.style.display = isWebcam ? 'flex' : 'none';
    if (idleOverlay) idleOverlay.classList.toggle('is-active', isWebcam && !active && !starting);
    if (snapshotBtn) snapshotBtn.disabled = isWebcam && !active;
    if (liveScan) {
      const scanActive = isWebcam ? running : this.state.isStreaming;
      liveScan.classList.toggle('is-paused', !scanActive);
    }

    const badgeText = isWebcam ? 'LIVE INFERENCE' : 'DEMO DATA';
    const badgeClass = isWebcam ? 'live-badge' : 'demo-badge';
    ['live-stage-badge', 'live-telemetry-badge', 'live-detections-badge'].forEach((id) => {
      const el = document.getElementById(id);
      if (el) {
        el.textContent = badgeText;
        el.className = badgeClass;
      }
    });
  }

  async startWebcamSession() {
    if (this.state.webcamState === 'running' || this.state.webcamState === 'starting') return;

    this.hideLiveError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const msg = 'Browser camera API (getUserMedia) is unavailable in this context.';
      this.showLiveError(msg);
      this.showToast(msg);
      return;
    }

    this.state.webcamState = 'starting';
    this.syncLiveModeUI();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 }
        },
        audio: false
      });

      // Handle user navigating away or hitting Stop while getUserMedia prompt was open
      if (this.state.liveMode !== 'webcam' || this.state.activeView !== 'live-camera' || this.state.webcamState !== 'starting') {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }

      this.state.webcamStream = stream;
      this.state.webcamState = 'running';
      this.consecutiveWebcamErrors = 0;
      this.webcamCompletedTimes = [];
      this.camFrameTimes = [];
      this.state.webcamMetrics = {
        cameraFps: 0,
        processingFps: 0,
        inferenceMs: null,
        frameRes: 'Starting...',
        fpsSeries: []
      };

      const videoTrack = stream.getVideoTracks()[0];
      if (videoTrack) {
        videoTrack.onended = () => {
          if (this.state.webcamState !== 'stopped') {
            this.stopWebcamSession({ quiet: true });
            this.showLiveError('Webcam disconnected unexpectedly. Check camera connection and click Start.');
          }
        };
      }

      this.liveViewport.showWebcamStream(stream, []);
      await this.waitForVideoReady();

      const videoEl = this.liveViewport.videoEl;
      if (videoEl && videoEl.videoWidth && videoEl.videoHeight) {
        this.state.webcamMetrics.frameRes = `${videoEl.videoWidth}×${videoEl.videoHeight}`;
      }

      this.syncLiveModeUI();
      this.startCameraFpsMonitor();
      this.updateLiveInspector();
      this.showToast('Webcam started — running YOLO26n CPU detection');
      this.scheduleNextWebcamFrame(80);
    } catch (err) {
      this.state.webcamState = 'stopped';
      this.stopWebcamStream();
      this.syncLiveModeUI();

      let msg = 'Unable to access webcam.';
      if (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError') {
        msg = 'Camera permission was denied. Allow camera access in your browser settings and click Start.';
      } else if (err?.name === 'NotFoundError' || err?.name === 'DevicesNotFoundError') {
        msg = 'No webcam device was detected on this computer.';
      } else if (err?.name === 'NotReadableError' || err?.name === 'TrackStartError') {
        msg = 'Webcam is currently in use by another application.';
      }
      this.showLiveError(msg);
      this.showToast(msg);
    }
  }

  waitForVideoReady() {
    const videoEl = this.liveViewport.videoEl;
    if (!videoEl) return Promise.resolve();
    if (videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
      return videoEl.play().catch(() => {});
    }
    return new Promise((resolve) => {
      const onReady = () => {
        videoEl.removeEventListener('loadeddata', onReady);
        videoEl.play().catch(() => {}).finally(resolve);
      };
      videoEl.addEventListener('loadeddata', onReady, { once: true });
      setTimeout(resolve, 1500);
    });
  }

  toggleWebcamPause() {
    if (this.state.webcamState === 'running') {
      this.state.webcamState = 'paused';
      clearTimeout(this.webcamLoopTimer);
      this.webcamLoopTimer = null;
      if (this.webcamAbortController) {
        this.webcamAbortController.abort();
        this.webcamAbortController = null;
      }
      this.isFrameInFlight = false;
      this.syncLiveModeUI();
      this.updateLiveInspector();
      this.showToast('Webcam inference paused');
    } else if (this.state.webcamState === 'paused') {
      this.hideLiveError();
      this.state.webcamState = 'running';
      this.consecutiveWebcamErrors = 0;
      this.syncLiveModeUI();
      this.updateLiveInspector();
      this.showToast('Webcam inference resumed');
      this.scheduleNextWebcamFrame(50);
    }
  }

  stopWebcamSession({ quiet = false } = {}) {
    clearTimeout(this.webcamLoopTimer);
    this.webcamLoopTimer = null;

    if (this.webcamAbortController) {
      this.webcamAbortController.abort();
      this.webcamAbortController = null;
    }
    this.isFrameInFlight = false;
    this.stopCameraFpsMonitor();
    this.stopWebcamStream();

    const wasActive = this.state.webcamState !== 'stopped';
    this.state.webcamState = 'stopped';
    this.webcamCompletedTimes = [];
    this.state.webcamMetrics = {
      cameraFps: 0,
      processingFps: 0,
      inferenceMs: null,
      frameRes: '--',
      fpsSeries: []
    };

    if (this.state.liveMode === 'webcam') {
      this.liveViewport.clearWebcamStream();
      this.syncLiveModeUI();
      this.updateLiveInspector();
    } else {
      this.syncLiveModeUI();
    }

    if (wasActive && !quiet) {
      this.showToast('Webcam stopped and camera released');
    }
  }

  stopWebcamStream() {
    if (this.state.webcamStream) {
      this.state.webcamStream.getTracks().forEach((t) => t.stop());
      this.state.webcamStream = null;
    }
  }

  startCameraFpsMonitor() {
    this.stopCameraFpsMonitor();
    const videoEl = this.liveViewport.videoEl;
    if (!videoEl) return;

    const recordFrameTime = (now) => {
      this.camFrameTimes.push(now);
      const cutoff = now - 2000;
      while (this.camFrameTimes.length > 0 && this.camFrameTimes[0] < cutoff) {
        this.camFrameTimes.shift();
      }
      if (this.camFrameTimes.length >= 2) {
        const span = this.camFrameTimes[this.camFrameTimes.length - 1] - this.camFrameTimes[0];
        if (span > 0) {
          this.state.webcamMetrics.cameraFps = Number((((this.camFrameTimes.length - 1) * 1000) / span).toFixed(1));
          const liveCamFpsCard = document.getElementById('live-stat-cam-fps');
          if (liveCamFpsCard && this.state.liveMode === 'webcam') {
            liveCamFpsCard.textContent = `${this.state.webcamMetrics.cameraFps.toFixed(1)} FPS`;
          }
        }
      }
    };

    if (typeof videoEl.requestVideoFrameCallback === 'function') {
      const onVideoFrame = (now) => {
        if (this.state.webcamState === 'stopped' || !this.state.webcamStream) return;
        recordFrameTime(now);
        this.camFrameCallbackId = videoEl.requestVideoFrameCallback(onVideoFrame);
      };
      this.camFrameCallbackId = videoEl.requestVideoFrameCallback(onVideoFrame);
    } else {
      const onAnimFrame = (now) => {
        if (this.state.webcamState === 'stopped' || !this.state.webcamStream) return;
        if (videoEl.currentTime !== this.camLastVideoTime) {
          this.camLastVideoTime = videoEl.currentTime;
          recordFrameTime(now);
        }
        this.camFrameCallbackId = requestAnimationFrame(onAnimFrame);
      };
      this.camFrameCallbackId = requestAnimationFrame(onAnimFrame);
    }
  }

  stopCameraFpsMonitor() {
    const videoEl = this.liveViewport.videoEl;
    if (this.camFrameCallbackId !== null) {
      if (videoEl && typeof videoEl.cancelVideoFrameCallback === 'function') {
        try {
          videoEl.cancelVideoFrameCallback(this.camFrameCallbackId);
        } catch {
          // Ignore cleanup errors if element detached
        }
      } else {
        cancelAnimationFrame(this.camFrameCallbackId);
      }
      this.camFrameCallbackId = null;
    }
    this.camFrameTimes = [];
    this.camLastVideoTime = -1;
  }

  scheduleNextWebcamFrame(delayMs = this.state.webcamIntervalMs) {
    clearTimeout(this.webcamLoopTimer);
    if (
      this.state.liveMode !== 'webcam' ||
      this.state.webcamState !== 'running' ||
      this.state.activeView !== 'live-camera'
    ) {
      return;
    }
    this.webcamLoopTimer = setTimeout(() => {
      this.captureAndDetectWebcamFrame();
    }, delayMs);
  }

  async captureAndDetectWebcamFrame() {
    if (
      this.isFrameInFlight ||
      this.state.liveMode !== 'webcam' ||
      this.state.webcamState !== 'running' ||
      this.state.activeView !== 'live-camera'
    ) {
      return;
    }

    const videoEl = this.liveViewport.videoEl;
    if (!videoEl || videoEl.readyState < 2 || !videoEl.videoWidth || !videoEl.videoHeight) {
      this.scheduleNextWebcamFrame(150);
      return;
    }

    // Resize captured frame so longest side <= 640px before upload
    const srcW = videoEl.videoWidth;
    const srcH = videoEl.videoHeight;
    const maxDim = 640;
    const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
    const dstW = Math.max(1, Math.round(srcW * scale));
    const dstH = Math.max(1, Math.round(srcH * scale));

    this.captureCanvas.width = dstW;
    this.captureCanvas.height = dstH;
    this.captureCtx.drawImage(videoEl, 0, 0, dstW, dstH);

    const frameBlob = await new Promise((resolve) => {
      this.captureCanvas.toBlob(resolve, 'image/jpeg', 0.78);
    });

    if (!frameBlob || this.state.webcamState !== 'running') {
      return;
    }

    this.isFrameInFlight = true;
    this.webcamAbortController = new AbortController();

    try {
      const result = await detectWebcamFrame(
        frameBlob,
        0.25,
        this.webcamAbortController.signal
      );

      if (this.state.webcamState !== 'running' || this.state.liveMode !== 'webcam') {
        return;
      }

      this.consecutiveWebcamErrors = 0;
      this.state.backend.online = true;
      this.state.backend.modelLoaded = true;
      this.state.backend.device = result.device || 'cpu';
      this.updateBackendStatusUI();

      const now = performance.now();
      this.webcamCompletedTimes.push(now);
      const windowCutoff = now - 5000;
      while (this.webcamCompletedTimes.length > 0 && this.webcamCompletedTimes[0] < windowCutoff) {
        this.webcamCompletedTimes.shift();
      }

      let procFps = 0;
      if (this.webcamCompletedTimes.length >= 2) {
        const span = this.webcamCompletedTimes[this.webcamCompletedTimes.length - 1] - this.webcamCompletedTimes[0];
        if (span > 0) {
          procFps = ((this.webcamCompletedTimes.length - 1) * 1000) / span;
        }
      } else if (result.inference_ms > 0) {
        procFps = Math.min(1000 / Math.max(result.inference_ms, this.state.webcamIntervalMs), 60);
      }

      procFps = Number(procFps.toFixed(2));
      this.state.webcamMetrics.processingFps = procFps;
      this.state.webcamMetrics.inferenceMs = result.inference_ms;
      this.state.webcamMetrics.frameRes = `${srcW}×${srcH} → ${result.frame?.width || dstW}×${result.frame?.height || dstH}`;
      this.state.webcamMetrics.fpsSeries.push(procFps);
      if (this.state.webcamMetrics.fpsSeries.length > 14) {
        this.state.webcamMetrics.fpsSeries.shift();
      }

      this.liveViewport.setDetections(result.detections || []);
      this.updateLiveInspector();
    } catch (err) {
      if (err?.isAbort) return;

      this.consecutiveWebcamErrors += 1;
      if (err?.isNetworkError) {
        this.state.backend.online = false;
        this.updateBackendStatusUI();
      }

      if (this.consecutiveWebcamErrors >= 3) {
        this.showLiveError(err.message || 'Repeated live frame inference failures. Stopping webcam.');
        this.stopWebcamSession({ quiet: true });
        return;
      }
      this.showLiveError(err.message || 'Live frame detection error.');
    } finally {
      this.isFrameInFlight = false;
      this.webcamAbortController = null;
      if (
        this.state.liveMode === 'webcam' &&
        this.state.webcamState === 'running' &&
        this.state.activeView === 'live-camera'
      ) {
        this.scheduleNextWebcamFrame(this.state.webcamIntervalMs);
      }
    }
  }

  renderLiveScene() {
    if (this.state.liveMode === 'webcam') {
      this.syncLiveModeUI();
      this.updateLiveInspector();
      return;
    }
    const scene = DEMO_SCENES[this.state.liveSceneId] || DEMO_SCENES['cam-01'];
    this.liveViewport.showScene(scene, this.state.motionPhase);

    const hudSource = document.getElementById('live-hud-source');
    const hudRes = document.getElementById('live-hud-res');
    if (hudSource) hudSource.textContent = scene.name;
    if (hudRes) hudRes.textContent = scene.resolution;
    this.syncLiveModeUI();
    this.updateLiveInspector();
  }

  updateLiveInspector() {
    const filtered = this.liveViewport.getFilteredDetections();
    const filteredCount = filtered.length;
    const avgConf = filteredCount
      ? (filtered.reduce((sum, d) => sum + d.confidence, 0) / filteredCount) * 100
      : 0;

    const hudSource = document.getElementById('live-hud-source');
    const hudRes = document.getElementById('live-hud-res');
    const liveFpsEl = document.getElementById('live-hud-fps');
    const liveCamFpsCard = document.getElementById('live-stat-cam-fps');
    const liveFpsCard = document.getElementById('live-stat-fps');
    const liveLatCard = document.getElementById('live-stat-latency');
    const liveCountCard = document.getElementById('live-stat-count');
    const liveAvgConfCard = document.getElementById('live-stat-avg-conf');

    if (this.state.liveMode === 'webcam') {
      const m = this.state.webcamMetrics;
      const stateLabel = this.state.webcamState.toUpperCase();
      if (hudSource) hudSource.textContent = `WEBCAM · YOLO26n CPU (${stateLabel})`;
      if (hudRes) hudRes.textContent = m.frameRes || '--';
      if (liveFpsEl) {
        const procTxt = m.processingFps ? `${m.processingFps.toFixed(1)} proc FPS` : stateLabel;
        liveFpsEl.textContent = `${procTxt} · LIVE`;
      }
      if (liveCamFpsCard) {
        liveCamFpsCard.textContent = m.cameraFps ? `${m.cameraFps.toFixed(1)} FPS` : '--';
      }
      if (liveFpsCard) {
        liveFpsCard.textContent = m.processingFps ? `${m.processingFps.toFixed(1)} FPS` : '--';
      }
      if (liveLatCard) {
        liveLatCard.textContent = m.inferenceMs !== null ? `${m.inferenceMs.toFixed(1)} ms` : '--';
      }
      if (liveCountCard) liveCountCard.textContent = String(filteredCount);
      if (liveAvgConfCard) {
        liveAvgConfCard.textContent = filteredCount ? `${avgConf.toFixed(1)}%` : '0.0%';
      }

      this.renderDetectionList('live-detection-list', filtered, this.liveViewport);
      const sparkSeries = m.fpsSeries.length >= 2 ? m.fpsSeries : [0, m.processingFps || 0];
      this.renderSparkline('live-fps-sparkline', sparkSeries);
      return;
    }

    const latestFps = this.state.fpsSeries[this.state.fpsSeries.length - 1] || 43.2;
    if (liveFpsEl) liveFpsEl.textContent = `${latestFps.toFixed(1)} FPS · DEMO DATA`;
    if (liveCamFpsCard) liveCamFpsCard.textContent = 'Simulated';
    if (liveFpsCard) liveFpsCard.textContent = `${latestFps.toFixed(1)} FPS`;
    if (liveLatCard) liveLatCard.textContent = `${(1000 / latestFps).toFixed(1)} ms`;
    if (liveCountCard) liveCountCard.textContent = String(filteredCount);
    if (liveAvgConfCard) {
      liveAvgConfCard.textContent = filteredCount ? `${avgConf.toFixed(1)}%` : '0.0%';
    }

    this.renderDetectionList('live-detection-list', filtered, this.liveViewport);
    this.renderSparkline('live-fps-sparkline', this.state.fpsSeries);
  }

  captureLiveSnapshot() {
    const filtered = this.liveViewport.getFilteredDetections();
    const isWebcam = this.state.liveMode === 'webcam';
    const scene = DEMO_SCENES[this.state.liveSceneId] || DEMO_SCENES['cam-01'];
    const now = new Date();
    const ts = now.toISOString().replace('T', ' ').slice(0, 19);

    const counts = {};
    filtered.forEach((d) => {
      counts[d.label] = (counts[d.label] || 0) + 1;
    });
    const objects = Object.entries(counts).map(([label, count]) => ({ label, count }));
    const avgConfidence = filtered.length
      ? filtered.reduce((s, d) => s + d.confidence, 0) / filtered.length
      : 0;

    const latencyMs = isWebcam
      ? Number((this.state.webcamMetrics.inferenceMs || 0).toFixed(1))
      : Number((1000 / (this.state.fpsSeries.at(-1) || 43)).toFixed(1));

    const newRecord = {
      id: `EVT-${Math.floor(9050 + Math.random() * 900)}`,
      timestamp: ts,
      source: isWebcam ? 'Live Webcam (YOLO26n)' : scene.name,
      sourceType: 'Live Stream',
      sceneId: isWebcam ? null : scene.id,
      isDemo: !isWebcam,
      objects: objects.length ? objects : [{ label: 'none', count: 0 }],
      totalCount: filtered.length,
      avgConfidence,
      latencyMs,
      status: isWebcam ? 'YOLO26n (Webcam)' : 'Snapshot (Demo)'
    };

    this.state.history.unshift(newRecord);
    this.renderRecentActivity();
    this.renderHistoryTable();
    this.showToast(
      `Captured ${isWebcam ? 'live' : 'demo'} snapshot ${newRecord.id} (${filtered.length} objects)`
    );
  }

  renderDetectionList(containerId, detections, viewportInstance) {
    const container = document.getElementById(containerId);
    if (!container) return;

    if (!detections.length) {
      container.innerHTML = '<div class="empty-state">No detections above current threshold.</div>';
      return;
    }

    container.innerHTML = '';
    detections.forEach((det) => {
      const row = document.createElement('div');
      row.className = 'detection-row';
      row.dataset.detId = det.id;

      const [x, y, w, h] = det.bbox.map((v) => Math.round(v));
      row.innerHTML = `
        <div class="detection-row-main">
          <div class="detection-row-title">
            <span class="class-dot"></span>
            <span>${det.label}</span>
            <span class="tag">${det.id}</span>
          </div>
          <div class="detection-coords">bbox [${x}%, ${y}%, ${w}%, ${h}%]</div>
        </div>
        <div class="detection-score">${(det.confidence * 100).toFixed(1)}%</div>
      `;

      row.addEventListener('mouseenter', () => {
        viewportInstance.setHighlighted(det.id);
        row.classList.add('is-highlighted');
      });
      row.addEventListener('mouseleave', () => {
        viewportInstance.setHighlighted(null);
        row.classList.remove('is-highlighted');
      });

      container.appendChild(row);
    });
  }

  highlightDetectionRow(containerId, detId) {
    const container = document.getElementById(containerId);
    if (!container) return;
    container.querySelectorAll('.detection-row').forEach((row) => {
      row.classList.toggle('is-highlighted', row.dataset.detId === detId);
    });
  }

  renderClassBreakdown(containerId, detections) {
    const container = document.getElementById(containerId);
    if (!container) return;

    if (!detections.length) {
      container.innerHTML = '<div class="empty-state">No class distribution available.</div>';
      return;
    }

    const counts = {};
    detections.forEach((d) => {
      counts[d.label] = (counts[d.label] || 0) + 1;
    });

    const sorted = Object.entries(counts).sort((a, b) => b[1] - a[1]);
    const maxCount = sorted[0][1] || 1;

    container.innerHTML = sorted
      .map(([label, count]) => {
        const pct = Math.round((count / maxCount) * 100);
        return `
          <div class="class-bar-item">
            <div class="class-bar-meta">
              <span class="class-bar-name">${label}</span>
              <span class="class-bar-count">${count}</span>
            </div>
            <div class="progress-track">
              <div class="progress-fill" style="width: ${pct}%"></div>
            </div>
          </div>
        `;
      })
      .join('');
  }

  renderSparkline(svgId, series) {
    const svg = document.getElementById(svgId);
    if (!svg || !series.length) return;

    const width = 320;
    const height = 72;
    const padY = 10;
    const min = Math.min(...series) - 1.5;
    const max = Math.max(...series) + 1.5;
    const range = max - min || 1;

    const pts = series.map((val, idx) => {
      const x = (idx / (series.length - 1)) * width;
      const y = height - padY - ((val - min) / range) * (height - padY * 2);
      return [x, y];
    });

    const linePath = pts.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
    const areaPath = `${linePath} L${width},${height} L0,${height} Z`;
    const last = pts[pts.length - 1];

    svg.innerHTML = `
      <defs>
        <linearGradient id="${svgId}-grad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#2eba6e" stop-opacity="0.25" />
          <stop offset="100%" stop-color="#2eba6e" stop-opacity="0.0" />
        </linearGradient>
      </defs>
      <path d="${areaPath}" fill="url(#${svgId}-grad)" />
      <path d="${linePath}" fill="none" stroke="#2eba6e" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" />
      <circle cx="${last[0].toFixed(1)}" cy="${last[1].toFixed(1)}" r="3.2" fill="#2eba6e" />
    `;
  }

  renderRecentActivity() {
    const tbody = document.getElementById('recent-activity-body');
    if (!tbody) return;

    const recent = this.state.history.slice(0, 4);
    tbody.innerHTML = recent.map((item) => this.buildHistoryRowHtml(item)).join('');
    this.attachInspectListeners(tbody);
  }

  renderHistoryTable() {
    const tbody = document.getElementById('history-table-body');
    if (!tbody) return;

    const query = (document.getElementById('history-search')?.value || '').trim().toLowerCase();
    const typeFilter = document.getElementById('history-type-filter')?.value || 'all';
    const minConf = parseFloat(document.getElementById('history-conf-filter')?.value || '0');

    const filtered = this.state.history.filter((rec) => {
      if (typeFilter !== 'all' && rec.sourceType !== typeFilter) return false;
      if (rec.avgConfidence < minConf) return false;
      if (!query) return true;

      const haystack = [
        rec.id,
        rec.source,
        rec.sourceType,
        rec.status,
        ...rec.objects.map((o) => o.label)
      ]
        .join(' ')
        .toLowerCase();

      return haystack.includes(query);
    });

    const countBadge = document.getElementById('history-count-label');
    if (countBadge) {
      countBadge.textContent = `${filtered.length} of ${this.state.history.length} records`;
    }

    if (!filtered.length) {
      tbody.innerHTML = `
        <tr>
          <td colspan="7" class="empty-state">No detection history records match your active filters.</td>
        </tr>
      `;
      return;
    }

    tbody.innerHTML = filtered.map((item) => this.buildHistoryRowHtml(item)).join('');
    this.attachInspectListeners(tbody);
  }

  buildHistoryRowHtml(item) {
    const tags = item.objects
      .map((o) => `<span class="tag">${o.label}: ${o.count}</span>`)
      .join('');
    const isReal = item.isDemo === false;
    const modeBadge = isReal
      ? '<span class="live-badge" style="margin-left: 6px;">YOLO26n</span>'
      : '<span class="demo-badge" style="margin-left: 6px;">DEMO</span>';
    return `
      <tr>
        <td class="mono-cell">${item.id}</td>
        <td class="mono-cell">${item.timestamp}</td>
        <td>
          <div style="color: var(--text-primary); font-weight: 500;">${item.source}${modeBadge}</div>
          <div style="font-size: 11px; color: var(--text-muted);">${item.sourceType}</div>
        </td>
        <td><div class="tag-list">${tags}</div></td>
        <td class="mono-cell">${(item.avgConfidence * 100).toFixed(1)}%</td>
        <td class="mono-cell">${item.latencyMs.toFixed(1)} ms</td>
        <td>
          <button class="btn btn--sm" data-inspect-id="${item.id}">Inspect</button>
        </td>
      </tr>
    `;
  }

  attachInspectListeners(rootEl) {
    rootEl.querySelectorAll('[data-inspect-id]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const record = this.state.history.find((r) => r.id === btn.dataset.inspectId);
        if (record) this.openEventModal(record);
      });
    });
  }

  openEventModal(record) {
    const modal = document.getElementById('event-modal');
    const body = document.getElementById('modal-event-details');
    const loadBtn = document.getElementById('modal-load-scene-btn');
    if (!modal || !body) return;

    const isReal = record.isDemo === false;
    const typeBadge = isReal
      ? '<span class="live-badge">YOLO26n · CPU</span>'
      : '<span class="demo-badge">DEMO DATA</span>';

    const tags = record.objects.map((o) => `<span class="tag tag--green">${o.label} ×${o.count}</span>`).join('');
    body.innerHTML = `
      <div class="meta-list">
        <div class="meta-row"><span class="meta-key">Event ID</span><span class="meta-val">${record.id}</span></div>
        <div class="meta-row"><span class="meta-key">Timestamp</span><span class="meta-val">${record.timestamp}</span></div>
        <div class="meta-row"><span class="meta-key">Source</span><span class="meta-val">${record.source}</span></div>
        <div class="meta-row"><span class="meta-key">Input Type</span><span class="meta-val">${record.sourceType}</span></div>
        <div class="meta-row"><span class="meta-key">Objects Detected</span><span class="meta-val">${record.totalCount}</span></div>
        <div class="meta-row"><span class="meta-key">Avg Confidence</span><span class="meta-val">${(record.avgConfidence * 100).toFixed(1)}%</span></div>
        <div class="meta-row"><span class="meta-key">Inference Latency</span><span class="meta-val">${record.latencyMs.toFixed(1)} ms</span></div>
        <div class="meta-row"><span class="meta-key">Record Type</span><span class="meta-val">${typeBadge}</span></div>
      </div>
      <div>
        <div style="font-size: 12px; color: var(--text-muted); margin-bottom: 8px;">Class Summary</div>
        <div class="tag-list">${tags}</div>
      </div>
    `;

    if (loadBtn) {
      loadBtn.style.display = record.sceneId ? 'inline-flex' : 'none';
      loadBtn.dataset.sceneId = record.sceneId || 'cam-01';
    }
    modal.classList.add('is-open');
  }

  startClockAndSimulation() {
    const updateClock = () => {
      const nowStr = new Date().toLocaleTimeString([], { hour12: false });
      const dashClock = document.getElementById('dash-hud-clock');
      const liveClock = document.getElementById('live-hud-clock');
      if (dashClock) dashClock.textContent = nowStr;
      if (liveClock) liveClock.textContent = nowStr;
    };

    updateClock();
    setInterval(updateClock, 1000);

    // Gentle simulated CV stream update (FPS jitter + subtle motion)
    this.streamTimer = setInterval(() => {
      if (!this.state.isStreaming) return;
      this.state.motionPhase += 0.25;

      const currentId = this.state.activeView === 'live-camera'
        ? this.state.liveSceneId
        : this.state.activeSceneId;
      const scene = DEMO_SCENES[currentId] || DEMO_SCENES['cam-01'];
      const nextFps = Number((scene.fpsBase + (Math.random() - 0.5) * 1.8).toFixed(1));
      this.state.fpsSeries.push(nextFps);
      if (this.state.fpsSeries.length > 14) this.state.fpsSeries.shift();

      if (this.state.activeView === 'dashboard') {
        this.renderDashboardScene();
      } else if (this.state.activeView === 'live-camera' && this.state.liveMode === 'simulated') {
        this.renderLiveScene();
      }
    }, 900);
  }

  showToast(message) {
    const toast = document.getElementById('app-toast');
    if (!toast) return;
    toast.textContent = message;
    toast.classList.add('is-visible');
    clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => {
      toast.classList.remove('is-visible');
    }, 2600);
  }
}

document.addEventListener('DOMContentLoaded', () => {
  const app = new StudioApp();
  app.init();
});
