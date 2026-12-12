/**
 * AI Object Detection Studio — Modular Viewport & Bounding-Box Engine
 *
 * Renders simulated surveillance scenes (Canvas), uploaded images (<img>),
 * or live browser webcam streams (<video>), overlaid with interactive
 * normalized bounding boxes [xPct, yPct, wPct, hPct].
 */

export class DetectionViewport {
  constructor(elements) {
    this.frameEl = elements.frameEl;
    this.canvasEl = elements.canvasEl;
    this.imageEl = elements.imageEl;
    this.videoEl = elements.videoEl;
    this.bboxLayerEl = elements.bboxLayerEl;
    this.trajectoryLayerEl = elements.trajectoryLayerEl || null;
    this.hudGridEl = elements.hudGridEl;
    this.scanlineEl = elements.scanlineEl;

    this.ctx = this.canvasEl ? this.canvasEl.getContext('2d') : null;
    this.detections = [];
    this.threshold = 0.5;
    this.showBoxes = true;
    this.showLabels = true;
    this.showHudGrid = true;
    this.highlightedId = null;
    this.onHoverDetection = null;
    this.mode = 'scene'; // 'scene' | 'image' | 'webcam'
    this.currentScene = null;
    this.motionPhase = 0;
    this.trajectories = new Map();
    this.trajectoryFrameSeq = 0;

    if (typeof window !== 'undefined') {
      window.addEventListener('resize', () => this.syncBboxLayerBounds());
    }
    if (this.imageEl) {
      this.imageEl.addEventListener('load', () => this.syncBboxLayerBounds());
    }
    if (this.videoEl) {
      this.videoEl.addEventListener('loadedmetadata', () => this.syncBboxLayerBounds());
      this.videoEl.addEventListener('resize', () => this.syncBboxLayerBounds());
    }
  }

  syncBboxLayerBounds() {
    if (!this.bboxLayerEl || !this.frameEl) return;

    let nw = 0;
    let nh = 0;
    if (this.mode === 'image' && this.imageEl) {
      nw = this.imageEl.naturalWidth;
      nh = this.imageEl.naturalHeight;
    } else if (this.mode === 'webcam' && this.videoEl) {
      nw = this.videoEl.videoWidth;
      nh = this.videoEl.videoHeight;
    }

    const layers = [this.bboxLayerEl, this.trajectoryLayerEl].filter(Boolean);
    if (!nw || !nh) {
      layers.forEach((layer) => {
        layer.style.left = '0px';
        layer.style.top = '0px';
        layer.style.width = '100%';
        layer.style.height = '100%';
      });
      return;
    }

    const fw = this.frameEl.clientWidth;
    const fh = this.frameEl.clientHeight;
    if (!fw || !fh) return;

    const scale = Math.min(fw / nw, fh / nh);
    const rw = nw * scale;
    const rh = nh * scale;
    const ox = (fw - rw) / 2;
    const oy = (fh - rh) / 2;

    layers.forEach((layer) => {
      layer.style.left = `${ox}px`;
      layer.style.top = `${oy}px`;
      layer.style.width = `${rw}px`;
      layer.style.height = `${rh}px`;
    });
  }

  setThreshold(value) {
    this.threshold = value;
    this.renderDetections();
    this.renderTrajectories();
  }

  setShowBoxes(visible) {
    this.showBoxes = visible;
    if (this.bboxLayerEl) {
      this.bboxLayerEl.classList.toggle('is-hidden', !visible);
    }
    if (this.trajectoryLayerEl) {
      this.trajectoryLayerEl.classList.toggle('is-hidden', !visible);
    }
  }

  setShowLabels(visible) {
    this.showLabels = visible;
    this.renderDetections();
  }

  setShowHudGrid(visible) {
    this.showHudGrid = visible;
    if (this.hudGridEl) {
      this.hudGridEl.classList.toggle('is-hidden', !visible);
    }
  }

  setHighlighted(id) {
    this.highlightedId = id;
    if (!this.bboxLayerEl) return;
    const items = this.bboxLayerEl.querySelectorAll('.bbox-item');
    items.forEach((el) => {
      el.classList.toggle('is-highlighted', el.dataset.detId === id);
    });
  }

  setDetections(detections) {
    this.detections = detections || [];
    this.renderDetections();
  }

  getFilteredDetections() {
    return this.detections.filter((d) => d.confidence >= this.threshold);
  }

  showScene(scene, motionPhase = 0) {
    this.mode = 'scene';
    this.currentScene = scene;
    this.motionPhase = motionPhase;

    if (this.canvasEl) this.canvasEl.style.display = 'block';
    if (this.imageEl) this.imageEl.style.display = 'none';
    if (this.videoEl) this.videoEl.style.display = 'none';
    this.syncBboxLayerBounds();

    this.drawSyntheticScene(scene, motionPhase);

    // Apply gentle motion offset to simulated live objects when motionPhase > 0
    const animatedDetections = scene.detections.map((det, idx) => {
      if (!motionPhase) return det;
      const driftX = Math.sin(motionPhase * 0.9 + idx * 1.3) * 1.4;
      const driftY = Math.cos(motionPhase * 0.6 + idx * 0.8) * 0.5;
      const [x, y, w, h] = det.bbox;
      return {
        ...det,
        bbox: [
          Math.max(2, Math.min(96 - w, x + driftX)),
          Math.max(4, Math.min(96 - h, y + driftY)),
          w,
          h
        ]
      };
    });

    this.setDetections(animatedDetections);
  }

  showUploadedImage(src, detections) {
    this.mode = 'image';
    if (this.canvasEl) this.canvasEl.style.display = 'none';
    if (this.videoEl) this.videoEl.style.display = 'none';
    if (this.imageEl) {
      this.imageEl.src = src;
      this.imageEl.style.display = 'block';
      this.syncBboxLayerBounds();
    }
    this.setDetections(detections);
  }

  showWebcamStream(stream, detections = []) {
    this.mode = 'webcam';
    if (this.canvasEl) this.canvasEl.style.display = 'none';
    if (this.imageEl) this.imageEl.style.display = 'none';
    if (this.videoEl) {
      this.videoEl.srcObject = stream;
      this.videoEl.style.display = 'block';
    }
    this.syncBboxLayerBounds();
    this.setDetections(detections);
  }

  clearWebcamStream() {
    if (this.videoEl) {
      this.videoEl.pause();
      this.videoEl.srcObject = null;
      this.videoEl.style.display = 'none';
    }
    this.setDetections([]);
    this.clearTrajectories();
    this.syncBboxLayerBounds();
  }

  updateTrajectories(detections, maxPoints = 25) {
    this.trajectoryFrameSeq += 1;
    const activeIds = new Set();

    (detections || []).forEach((det) => {
      if (det.track_id === null || det.track_id === undefined) return;
      const key = String(det.track_id);
      activeIds.add(key);

      const [x, y, w, h] = det.bbox;
      const cx = Number((x + w / 2).toFixed(2));
      const cy = Number((y + h / 2).toFixed(2));

      let entry = this.trajectories.get(key);
      if (!entry) {
        entry = { points: [], lastSeenSeq: this.trajectoryFrameSeq };
        this.trajectories.set(key, entry);
      }
      entry.points.push({ x: cx, y: cy });
      if (entry.points.length > maxPoints) {
        entry.points.splice(0, entry.points.length - maxPoints);
      }
      entry.lastSeenSeq = this.trajectoryFrameSeq;
    });

    // Prune stale tracks not seen in the last 10 processed frames
    for (const [key, entry] of this.trajectories.entries()) {
      if (!activeIds.has(key) && this.trajectoryFrameSeq - entry.lastSeenSeq > 10) {
        this.trajectories.delete(key);
      }
    }

    this.renderTrajectories();
  }

  clearTrajectories() {
    this.trajectories.clear();
    this.trajectoryFrameSeq = 0;
    if (this.trajectoryLayerEl) {
      this.trajectoryLayerEl.innerHTML = '';
    }
  }

  renderTrajectories() {
    if (!this.trajectoryLayerEl) return;
    if (this.trajectories.size === 0) {
      this.trajectoryLayerEl.innerHTML = '';
      return;
    }

    const visibleIds = new Set(
      this.getFilteredDetections()
        .filter((d) => d.track_id !== null && d.track_id !== undefined)
        .map((d) => String(d.track_id))
    );

    const svgParts = [];
    for (const [trackKey, entry] of this.trajectories.entries()) {
      if (!visibleIds.has(trackKey) || entry.points.length === 0) continue;

      const last = entry.points[entry.points.length - 1];
      if (entry.points.length >= 2) {
        const ptsAttr = entry.points.map((p) => `${p.x},${p.y}`).join(' ');
        svgParts.push(
          `<polyline points="${ptsAttr}" fill="none" stroke="rgba(46, 186, 110, 0.72)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke" />`
        );
      }
      svgParts.push(
        `<line x1="${last.x}" y1="${last.y}" x2="${last.x}" y2="${last.y}" stroke="#5ee39a" stroke-width="6" stroke-linecap="round" vector-effect="non-scaling-stroke" />`
      );
    }

    this.trajectoryLayerEl.innerHTML = svgParts.join('');
  }

  renderDetections() {
    if (!this.bboxLayerEl) return;
    const filtered = this.getFilteredDetections();
    this.bboxLayerEl.innerHTML = '';

    filtered.forEach((det) => {
      const [x, y, w, h] = det.bbox;
      const box = document.createElement('div');
      box.className = 'bbox-item';
      box.dataset.detId = det.id;
      box.style.left = `${x}%`;
      box.style.top = `${y}%`;
      box.style.width = `${w}%`;
      box.style.height = `${h}%`;

      if (this.highlightedId === det.id) {
        box.classList.add('is-highlighted');
      }

      const label = document.createElement('div');
      label.className = `bbox-label${this.showLabels ? '' : ' is-hidden'}`;
      const pct = (det.confidence * 100).toFixed(1);
      const trackBadge =
        det.track_id !== null && det.track_id !== undefined
          ? `<span class="bbox-track-id">#${det.track_id}</span>`
          : '';
      label.innerHTML = `${trackBadge}<span>${det.label}</span><span class="bbox-conf">${pct}%</span>`;

      box.appendChild(label);

      box.addEventListener('mouseenter', () => {
        this.setHighlighted(det.id);
        if (this.onHoverDetection) this.onHoverDetection(det.id);
      });

      box.addEventListener('mouseleave', () => {
        this.setHighlighted(null);
        if (this.onHoverDetection) this.onHoverDetection(null);
      });

      this.bboxLayerEl.appendChild(box);
    });
  }

  /**
   * Draws an atmospheric technical surveillance scene on the 1280x720 canvas
   * so the dashboard looks sharp offline without external image dependencies.
   */
  drawSyntheticScene(scene, motionPhase = 0) {
    if (!this.ctx || !this.canvasEl) return;
    const w = (this.canvasEl.width = 1280);
    const h = (this.canvasEl.height = 720);
    const ctx = this.ctx;

    // Deep charcoal sky / backdrop gradient
    const bgGrad = ctx.createLinearGradient(0, 0, 0, h);
    bgGrad.addColorStop(0, '#090d12');
    bgGrad.addColorStop(0.45, '#10161e');
    bgGrad.addColorStop(1, '#080b0f');
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    // Horizon / architectural background structures
    ctx.fillStyle = '#0c1016';
    if (scene.theme === 'warehouse') {
      // Bay doors & concrete pillars
      ctx.fillRect(0, 90, w, 250);
      ctx.strokeStyle = 'rgba(255,255,255,0.05)';
      ctx.lineWidth = 2;
      for (let i = 0; i < 4; i++) {
        ctx.strokeRect(70 + i * 290, 120, 240, 210);
      }
      // Concrete floor
      ctx.fillStyle = '#0e1319';
      ctx.fillRect(0, 340, w, 380);
      ctx.strokeStyle = 'rgba(46, 186, 110, 0.08)';
      ctx.beginPath();
      ctx.moveTo(0, 340);
      ctx.lineTo(w, 340);
      ctx.stroke();
    } else {
      // Night urban skyline silhouettes
      const buildings = [
        [40, 120, 130, 210],
        [190, 80, 110, 250],
        [330, 140, 150, 190],
        [520, 95, 120, 235],
        [690, 130, 170, 200],
        [910, 75, 130, 255],
        [1070, 115, 160, 215]
      ];
      buildings.forEach(([bx, by, bw, bh]) => {
        ctx.fillStyle = '#0d1218';
        ctx.fillRect(bx, by, bw, bh);
        ctx.strokeStyle = 'rgba(255,255,255,0.035)';
        ctx.strokeRect(bx, by, bw, bh);
      });

      // Road & sidewalk plane
      ctx.fillStyle = '#11161d';
      ctx.fillRect(0, 330, w, 390);
      ctx.fillStyle = '#0b0e13';
      ctx.fillRect(0, 330, w, 65);

      // Lane markings
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
      ctx.setLineDash([28, 22]);
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(0, 520);
      ctx.lineTo(w, 520);
      ctx.stroke();
      ctx.setLineDash([]);

      // Crosswalk stripes if crosswalk theme
      if (scene.theme === 'crosswalk') {
        ctx.fillStyle = 'rgba(255, 255, 255, 0.09)';
        for (let i = 0; i < 6; i++) {
          ctx.fillRect(240 + i * 115, 455, 68, 120);
        }
      }
    }

    // Draw subtle ground perspective grid
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.03)';
    ctx.lineWidth = 1;
    for (let x = 0; x <= w; x += 128) {
      ctx.beginPath();
      ctx.moveTo(x, 340);
      ctx.lineTo(x + (x - w / 2) * 0.25, h);
      ctx.stroke();
    }

    // Draw stylized object silhouettes aligned with scene detections
    scene.detections.forEach((det, idx) => {
      const driftX = motionPhase ? Math.sin(motionPhase * 0.9 + idx * 1.3) * 1.4 : 0;
      const driftY = motionPhase ? Math.cos(motionPhase * 0.6 + idx * 0.8) * 0.5 : 0;
      const x = ((det.bbox[0] + driftX) / 100) * w;
      const y = ((det.bbox[1] + driftY) / 100) * h;
      const bw = (det.bbox[2] / 100) * w;
      const bh = (det.bbox[3] / 100) * h;

      this.drawObjectSilhouette(ctx, det.label, x, y, bw, bh);
    });

    // Subtle surveillance vignette
    const vig = ctx.createRadialGradient(w / 2, h / 2, w * 0.28, w / 2, h / 2, w * 0.68);
    vig.addColorStop(0, 'rgba(0,0,0,0)');
    vig.addColorStop(1, 'rgba(0,0,0,0.48)');
    ctx.fillStyle = vig;
    ctx.fillRect(0, 0, w, h);
  }

  drawObjectSilhouette(ctx, label, x, y, w, h) {
    ctx.save();
    // Soft ground shadow
    ctx.fillStyle = 'rgba(0, 0, 0, 0.45)';
    ctx.beginPath();
    ctx.ellipse(x + w / 2, y + h - 4, w * 0.44, 6, 0, 0, Math.PI * 2);
    ctx.fill();

    if (label === 'car' || label === 'truck') {
      // Vehicle body
      ctx.fillStyle = '#1f2833';
      ctx.strokeStyle = 'rgba(255,255,255,0.14)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(x + 4, y + h * 0.34, w - 8, h * 0.52, 8);
      ctx.fill();
      ctx.stroke();

      // Cabin / cargo top
      ctx.fillStyle = label === 'truck' ? '#25303d' : '#18202a';
      ctx.beginPath();
      if (label === 'truck') {
        ctx.roundRect(x + 6, y + 6, w * 0.68, h * 0.62, 6);
      } else {
        ctx.roundRect(x + w * 0.18, y + h * 0.08, w * 0.56, h * 0.32, 8);
      }
      ctx.fill();
      ctx.stroke();

      // Subtle headlights / taillights
      ctx.fillStyle = 'rgba(217, 155, 38, 0.55)';
      ctx.fillRect(x + w - 12, y + h * 0.48, 6, 8);
      ctx.fillStyle = 'rgba(224, 93, 93, 0.50)';
      ctx.fillRect(x + 6, y + h * 0.48, 5, 8);

      // Wheels
      ctx.fillStyle = '#090c10';
      ctx.beginPath();
      ctx.arc(x + w * 0.24, y + h * 0.86, Math.min(18, h * 0.14), 0, Math.PI * 2);
      ctx.arc(x + w * 0.76, y + h * 0.86, Math.min(18, h * 0.14), 0, Math.PI * 2);
      ctx.fill();
    } else if (label === 'person') {
      ctx.fillStyle = '#26313f';
      ctx.strokeStyle = 'rgba(255,255,255,0.14)';
      ctx.lineWidth = 1.2;
      // Head
      ctx.beginPath();
      ctx.arc(x + w * 0.5, y + h * 0.13, Math.min(13, w * 0.2), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      // Torso
      ctx.beginPath();
      ctx.roundRect(x + w * 0.24, y + h * 0.25, w * 0.52, h * 0.40, 6);
      ctx.fill();
      ctx.stroke();
      // Legs
      ctx.fillRect(x + w * 0.28, y + h * 0.65, w * 0.18, h * 0.32);
      ctx.fillRect(x + w * 0.54, y + h * 0.65, w * 0.18, h * 0.32);
    } else if (label === 'bicycle') {
      ctx.strokeStyle = '#39485a';
      ctx.lineWidth = 3;
      const r = Math.min(w, h) * 0.24;
      ctx.beginPath();
      ctx.arc(x + w * 0.25, y + h * 0.74, r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x + w * 0.75, y + h * 0.74, r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(x + w * 0.25, y + h * 0.74);
      ctx.lineTo(x + w * 0.5, y + h * 0.45);
      ctx.lineTo(x + w * 0.75, y + h * 0.74);
      ctx.stroke();
    } else if (label === 'traffic light') {
      ctx.fillStyle = '#182029';
      ctx.strokeStyle = 'rgba(255,255,255,0.14)';
      ctx.beginPath();
      ctx.roundRect(x + w * 0.15, y + 2, w * 0.7, h - 4, 6);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = 'rgba(46, 186, 110, 0.75)';
      ctx.beginPath();
      ctx.arc(x + w * 0.5, y + h * 0.74, Math.min(7, w * 0.18), 0, Math.PI * 2);
      ctx.fill();
    } else {
      // Backpack / handbag / suitcase
      ctx.fillStyle = '#222b36';
      ctx.strokeStyle = 'rgba(255,255,255,0.14)';
      ctx.beginPath();
      ctx.roundRect(x + 2, y + 2, w - 4, h - 4, 5);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();
  }
}
