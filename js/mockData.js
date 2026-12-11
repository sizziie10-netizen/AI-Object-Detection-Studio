/**
 * AI Object Detection Studio — Demo Telemetry & Placeholder Dataset
 *
 * All detection results, bounding boxes, and performance metrics below are
 * DEMO DATA used for Phase 1 frontend visualization. In Phase 2, these
 * structures map directly to Flask + OpenCV + Ultralytics YOLO26n JSON payloads.
 */

export const DEMO_SCENES = {
  'cam-01': {
    id: 'cam-01',
    name: 'CAM-01 · North Perimeter Gate',
    sourceType: 'Live Stream',
    resolution: '1920×1080',
    fpsBase: 43.2,
    latencyMs: 23.1,
    timestamp: '2026-12-12 01:08:14',
    theme: 'street',
    detections: [
      { id: 'trk-101', label: 'car', confidence: 0.96, bbox: [13, 47, 26, 23] },
      { id: 'trk-102', label: 'person', confidence: 0.94, bbox: [46, 44, 7.5, 25] },
      { id: 'trk-103', label: 'backpack', confidence: 0.84, bbox: [48.5, 49, 4.2, 9] },
      { id: 'trk-104', label: 'bicycle', confidence: 0.89, bbox: [61, 52, 12, 16] },
      { id: 'trk-105', label: 'person', confidence: 0.91, bbox: [64, 42, 7, 23] },
      { id: 'trk-106', label: 'traffic light', confidence: 0.78, bbox: [82, 16, 4.5, 13] },
      { id: 'trk-107', label: 'car', confidence: 0.62, bbox: [75, 45, 16, 15] }
    ]
  },
  'cam-02': {
    id: 'cam-02',
    name: 'CAM-02 · Loading Bay Dock B',
    sourceType: 'Live Stream',
    resolution: '1920×1080',
    fpsBase: 41.6,
    latencyMs: 24.0,
    timestamp: '2026-12-12 01:08:14',
    theme: 'warehouse',
    detections: [
      { id: 'trk-201', label: 'truck', confidence: 0.97, bbox: [12, 34, 34, 34] },
      { id: 'trk-202', label: 'person', confidence: 0.93, bbox: [54, 45, 7.5, 25] },
      { id: 'trk-203', label: 'person', confidence: 0.88, bbox: [64, 46, 7, 23] },
      { id: 'trk-204', label: 'suitcase', confidence: 0.76, bbox: [73, 56, 8, 12] },
      { id: 'trk-205', label: 'car', confidence: 0.54, bbox: [83, 47, 13, 14] }
    ]
  },
  'sample-crosswalk': {
    id: 'sample-crosswalk',
    name: 'Sample · Urban Crosswalk Frame',
    sourceType: 'Image Upload',
    resolution: '1600×900',
    fpsBase: 46.5,
    latencyMs: 21.5,
    timestamp: '2026-12-12 00:59:40',
    theme: 'crosswalk',
    detections: [
      { id: 'img-301', label: 'person', confidence: 0.95, bbox: [24, 43, 8, 27] },
      { id: 'img-302', label: 'person', confidence: 0.92, bbox: [34, 45, 7.5, 25] },
      { id: 'img-303', label: 'handbag', confidence: 0.71, bbox: [38, 54, 4, 8] },
      { id: 'img-304', label: 'car', confidence: 0.94, bbox: [52, 46, 24, 21] },
      { id: 'img-305', label: 'traffic light', confidence: 0.87, bbox: [15, 14, 4.5, 14] },
      { id: 'img-306', label: 'bicycle', confidence: 0.48, bbox: [80, 53, 11, 14] }
    ]
  }
};

export const DEMO_UPLOAD_FALLBACK_DETECTIONS = [
  { id: 'sim-401', label: 'person', confidence: 0.93, bbox: [22, 26, 18, 48] },
  { id: 'sim-402', label: 'car', confidence: 0.89, bbox: [48, 44, 34, 28] },
  { id: 'sim-403', label: 'backpack', confidence: 0.74, bbox: [29, 38, 8, 16] },
  { id: 'sim-404', label: 'traffic light', confidence: 0.58, bbox: [78, 14, 7, 19] }
];

export const DEMO_FPS_SERIES = [
  41.8, 42.4, 43.1, 42.7, 43.5, 44.0, 43.2, 42.9, 43.8, 44.2, 43.6, 43.2
];

export const DEMO_HISTORY_RECORDS = [
  {
    id: 'EVT-9048',
    timestamp: '2026-12-12 01:07:52',
    source: 'CAM-01 · North Perimeter Gate',
    sourceType: 'Live Stream',
    sceneId: 'cam-01',
    objects: [
      { label: 'car', count: 2 },
      { label: 'person', count: 2 },
      { label: 'bicycle', count: 1 }
    ],
    totalCount: 7,
    avgConfidence: 0.87,
    latencyMs: 23.1,
    status: 'Verified (Demo)'
  },
  {
    id: 'EVT-9047',
    timestamp: '2026-12-12 01:04:19',
    source: 'CAM-02 · Loading Bay Dock B',
    sourceType: 'Live Stream',
    sceneId: 'cam-02',
    objects: [
      { label: 'truck', count: 1 },
      { label: 'person', count: 2 },
      { label: 'suitcase', count: 1 }
    ],
    totalCount: 5,
    avgConfidence: 0.82,
    latencyMs: 24.0,
    status: 'Verified (Demo)'
  },
  {
    id: 'EVT-9046',
    timestamp: '2026-12-12 00:59:40',
    source: 'crosswalk_capture_04.jpg',
    sourceType: 'Image Upload',
    sceneId: 'sample-crosswalk',
    objects: [
      { label: 'person', count: 2 },
      { label: 'car', count: 1 },
      { label: 'traffic light', count: 1 }
    ],
    totalCount: 6,
    avgConfidence: 0.81,
    latencyMs: 21.5,
    status: 'Completed (Demo)'
  },
  {
    id: 'EVT-9045',
    timestamp: '2026-12-12 00:52:11',
    source: 'CAM-01 · North Perimeter Gate',
    sourceType: 'Live Stream',
    sceneId: 'cam-01',
    objects: [
      { label: 'car', count: 3 },
      { label: 'person', count: 1 }
    ],
    totalCount: 4,
    avgConfidence: 0.91,
    latencyMs: 22.4,
    status: 'Verified (Demo)'
  },
  {
    id: 'EVT-9044',
    timestamp: '2026-12-12 00:44:05',
    source: 'bay_inspection_night.png',
    sourceType: 'Image Upload',
    sceneId: 'cam-02',
    objects: [
      { label: 'truck', count: 1 },
      { label: 'person', count: 3 }
    ],
    totalCount: 4,
    avgConfidence: 0.88,
    latencyMs: 20.8,
    status: 'Completed (Demo)'
  },
  {
    id: 'EVT-9043',
    timestamp: '2026-12-12 00:31:27',
    source: 'CAM-02 · Loading Bay Dock B',
    sourceType: 'Live Stream',
    sceneId: 'cam-02',
    objects: [
      { label: 'person', count: 1 },
      { label: 'car', count: 1 }
    ],
    totalCount: 2,
    avgConfidence: 0.74,
    latencyMs: 23.7,
    status: 'Low Conf (Demo)'
  }
];
