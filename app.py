import sys
import cv2
import numpy as np
import csv
import math
from collections import deque
from datetime import timedelta
from PySide6.QtCore import Qt, QThread, Signal, QRectF, QPoint, QTimer
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QShortcut, QKeySequence
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QPushButton, QLabel, QFileDialog,
                               QSlider, QGroupBox, QFormLayout, QComboBox,
                               QCheckBox, QMessageBox, QTabWidget)
import pyqtgraph as pg
import pyqtgraph.opengl as gl


# ============================================================================
# Constants
# ============================================================================
VIZ_MODES_BLEND = {"Optical Flow", "Heatmap", "Speed Map", "Directional Trails"}
VIZ_MODES_REPLACE = {"Standard", "Constellation (LK)", "Echo Trails", "Neon Glow",
                     "Motion Grid", "Sparks", "Long Exposure", "Isolate (Black BG)",
                     "Vector Field", "Edge Wireframe"}
VIZ_MODES_NEED_FLOW = {"Optical Flow", "Speed Map", "Directional Trails", "Vector Field"}
MAX_MOTION_HISTORY = 1000


# ============================================================================
# Advanced Centroid Tracker (with Velocity Prediction)
# ============================================================================
class CentroidTracker:
    def __init__(self, max_disappeared=30, max_distance=50):
        self.next_id = 0
        self.objects = {}            # id -> [cx, cy, color, x, y, w, h, vx, vy]
        self.disappeared = {}        # id -> frames missing
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, rect):
        cx, cy, x, y, w, h = rect
        color = (int(np.random.randint(50, 255)),
                 int(np.random.randint(50, 255)),
                 int(np.random.randint(50, 255)))
        self.objects[self.next_id] = [cx, cy, color, x, y, w, h, 0.0, 0.0]
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def deregister(self, id):
        if id in self.objects: del self.objects[id]
        if id in self.disappeared: del self.disappeared[id]

    def update(self, rects):
        if len(rects) == 0:
            for id in list(self.disappeared.keys()):
                self.disappeared[id] += 1
                # Predict position while missing
                self.objects[id][0] += self.objects[id][7]
                self.objects[id][1] += self.objects[id][8]
                self.objects[id][3] += int(self.objects[id][7])
                self.objects[id][4] += int(self.objects[id][8])
                
                if self.disappeared[id] > self.max_disappeared:
                    self.deregister(id)
            return self.objects

        if len(self.objects) == 0:
            for r in rects:
                self.register(r)
        else:
            obj_ids = list(self.objects.keys())
            obj_pts = np.array([[self.objects[i][0], self.objects[i][1]] for i in obj_ids])
            rect_pts = np.array([[r[0], r[1]] for r in rects])
            dists = np.linalg.norm(obj_pts[:, None, :] - rect_pts[None, :, :], axis=2)

            used_ids = set()
            used_rects = set()

            order = np.argsort(dists, axis=None)
            for flat_idx in order:
                oi, ri = np.unravel_index(flat_idx, dists.shape)
                if oi in used_ids or ri in used_rects:
                    continue
                if dists[oi, ri] > self.max_distance:
                    break
                
                oid = obj_ids[oi]
                old_cx, old_cy = self.objects[oid][0], self.objects[oid][1]
                new_cx, new_cy = rects[ri][0], rects[ri][1]
                
                # Calculate velocity
                vx = new_cx - old_cx
                vy = new_cy - old_cy
                
                self.objects[oid][0] = new_cx
                self.objects[oid][1] = new_cy
                self.objects[oid][3] = rects[ri][2]
                self.objects[oid][4] = rects[ri][3]
                self.objects[oid][5] = rects[ri][4]
                self.objects[oid][6] = rects[ri][5]
                self.objects[oid][7] = vx
                self.objects[oid][8] = vy
                self.disappeared[oid] = 0
                
                used_ids.add(oid)
                used_rects.add(ri)

            for oid in obj_ids:
                if oid not in used_ids:
                    self.disappeared[oid] += 1
                    self.objects[oid][0] += self.objects[oid][7]
                    self.objects[oid][1] += self.objects[oid][8]
                    self.objects[oid][3] += int(self.objects[oid][7])
                    self.objects[oid][4] += int(self.objects[oid][8])
                    if self.disappeared[oid] > self.max_disappeared:
                        self.deregister(oid)

            for i, r in enumerate(rects):
                if i not in used_rects:
                    self.register(r)

        return self.objects


# ============================================================================
# Resizable Video Label
# ============================================================================
class ResizableVideoLabel(QLabel):
    roi_drawn = Signal(int, int, int, int)
    cleared = Signal()

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.drawing = False
        self.start_point = QPoint()
        self.end_point = QPoint()
        self.current_pixmap = None
        self.scale_factor = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.roi_active = False
        self.setMinimumSize(320, 240)

    def setPixmap(self, pixmap):
        self.current_pixmap = pixmap
        if pixmap is not None:
            super().setPixmap(pixmap)
        self.update()

    def paintEvent(self, event):
        if not self.current_pixmap:
            super().paintEvent(event)
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        scaled = self.current_pixmap.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.scale_factor = scaled.width() / self.current_pixmap.width()
        self.offset_x = (self.width() - scaled.width()) / 2
        self.offset_y = (self.height() - scaled.height()) / 2
        painter.drawPixmap(int(self.offset_x), int(self.offset_y), scaled)

        if self.drawing or self.roi_active:
            pen = QPen(QColor(0, 255, 255, 220), 2, Qt.DashLine)
            painter.setPen(pen)
            rect = QRectF(self.start_point, self.end_point).normalized()
            painter.drawRect(rect)
            if self.drawing and self.current_pixmap:
                w = abs(self.end_point.x() - self.start_point.x()) / self.scale_factor
                h = abs(self.end_point.y() - self.start_point.y()) / self.scale_factor
                painter.setPen(QColor(255, 255, 255))
                painter.drawText(rect.bottomRight() + QPoint(8, 8), f"{int(w)}x{int(h)}")

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = True
            self.start_point = event.pos()
            self.end_point = event.pos()
            self.roi_active = False
            self.update()

    def mouseMoveEvent(self, event):
        if self.drawing:
            self.end_point = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.drawing:
            self.drawing = False
            self.roi_active = True
            self.end_point = event.pos()
            x1 = int((min(self.start_point.x(), self.end_point.x()) - self.offset_x) / self.scale_factor)
            y1 = int((min(self.start_point.y(), self.end_point.y()) - self.offset_y) / self.scale_factor)
            x2 = int((max(self.start_point.x(), self.end_point.x()) - self.offset_x) / self.scale_factor)
            y2 = int((max(self.start_point.y(), self.end_point.y()) - self.offset_y) / self.scale_factor)

            if self.current_pixmap:
                w = self.current_pixmap.width()
                h = self.current_pixmap.height()
                x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
                y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
                if x2 > x1 and y2 > y1:
                    self.roi_drawn.emit(x1, y1, x2 - x1, y2 - y1)
            self.update()

    def clear_roi(self):
        self.roi_active = False
        self.drawing = False
        self.cleared.emit()
        self.update()


# ============================================================================
# Video Processing Worker
# ============================================================================
class VideoWorker(QThread):
    frame_ready = Signal(QImage, QImage, float, int, float, str)
    fft_ready = Signal(np.ndarray)
    terrain_ready = Signal(np.ndarray)
    slit_scan_ready = Signal(QImage)
    compass_ready = Signal(float, float)
    video_loaded = Signal(int, float)   
    finished_video = Signal()
    recording_status = Signal(bool)
    play_state_changed = Signal(bool)
    error_occurred = Signal(str)
    snapshot_saved = Signal(str)

    def __init__(self):
        super().__init__()
        self.cap = None
        self.prev_frame = None
        self.prev_frame_full = None
        self.is_running = True
        self.is_playing = False

        self.threshold = 25
        self.blur_val = 21
        self.min_area = 500
        self.alert_threshold = 10.0
        self.alpha_blend = 0.6

        self.method = "MOG2"
        self.viz_mode = "Standard"
        self.show_trails = False
        self.show_hud = False
        self.show_tracking = False
        self.loop_video = False
        self.mask_only = False

        self.roi = None
        self.fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)
        self.tracker = CentroidTracker()

        self.motion_history = []
        self.frame_counter = 0
        self.fps = 0.0
        self.source_fps = 20.0
        self.total_frames = 0

        self.fft_window = np.zeros(128)
        self.heatmap_accum = None
        self.trail_points = []
        self.contour_history = []
        self.lk_points = None
        self.exposure_frame = None
        self.particles = []
        self.slit_scan_accum = None

        self.writer = None
        self.recording_path = None
        self._pending_snapshot = None

        self.tab_visibility = {"data": True, "terrain": False, "compass": False}

        self.viz_handlers = {
            "Optical Flow": self._viz_optical_flow,
            "Vector Field": self._viz_vector_field,
            "Edge Wireframe": self._viz_edge_wireframe,
            "Speed Map": self._viz_speed_map,
            "Isolate (Black BG)": self._viz_isolate,
            "Long Exposure": self._viz_long_exposure,
            "Sparks": self._viz_sparks,
            "Constellation (LK)": self._viz_constellation,
            "Neon Glow": self._viz_neon_glow,
            "Motion Grid": self._viz_motion_grid,
            "Heatmap": self._viz_heatmap,
            "Echo Trails": self._viz_echo_trails,
            "Directional Trails": self._viz_standard,
            "Standard": self._viz_standard
        }

    # ---------------- Parameter / mode setters ----------------
    def set_parameters(self, threshold, blur, min_area, alert_thresh, alpha):
        self.threshold = threshold
        b = max(1, blur | 1)
        self.blur_val = b
        self.min_area = min_area
        self.alert_threshold = float(alert_thresh)
        self.alpha_blend = alpha

    def set_modes(self, method, viz_mode, show_trails, show_hud, show_tracking, mask_only):
        self.method = method
        if self.viz_mode != viz_mode:
            self.heatmap_accum = None
            self.trail_points.clear()
            self.contour_history.clear()
            self.lk_points = None
            self.exposure_frame = None
            self.particles.clear()
            self.slit_scan_accum = None
        self.viz_mode = viz_mode
        self.show_trails = show_trails
        self.show_hud = show_hud
        self.show_tracking = show_tracking
        self.mask_only = mask_only

    def set_roi(self, x, y, w, h):
        self.roi = (x, y, w, h)

    def clear_roi(self):
        self.roi = None

    def set_tab_visibility(self, key, visible):
        self.tab_visibility[key] = visible

    def set_loop(self, state):
        self.loop_video = state

    def reset_history(self):
        self.motion_history.clear()
        self.graph_data = np.zeros(200)
        self.heatmap_accum = None
        self.trail_points.clear()
        self.contour_history.clear()
        self.exposure_frame = None
        self.particles.clear()
        self.slit_scan_accum = None
        self.fft_window = np.zeros(128)
        self.tracker = CentroidTracker()

    def export_csv(self, file_path):
        try:
            with open(file_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Frame", "Motion_Score"])
                writer.writerows(self.motion_history)
        except Exception as e:
            self.error_occurred.emit(f"CSV Export Error: {e}")

    # ---------------- Load / seek / play ----------------
    def load_video(self, file_path):
        try:
            if file_path.isdigit():
                self.cap = cv2.VideoCapture(int(file_path))
                total = 10**9
                fps = 30.0
            else:
                self.cap = cv2.VideoCapture(file_path)
                if not self.cap.isOpened():
                    self.error_occurred.emit(f"Could not open: {file_path}")
                    return
                total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
                if fps <= 0 or fps > 240: fps = 25.0

            self.total_frames = total
            self.source_fps = fps
            self.video_loaded.emit(total, fps)
            self._reset_state()
            self.is_playing = True
            self.play_state_changed.emit(True)
        except Exception as e:
            self.error_occurred.emit(f"Load error: {e}")

    def _reset_state(self):
        self.prev_frame = None
        self.prev_frame_full = None
        self.motion_history.clear()
        self.frame_counter = 0
        self.heatmap_accum = None
        self.exposure_frame = None
        self.slit_scan_accum = None
        self.fft_window = np.zeros(128)
        self.tracker = CentroidTracker()

    def seek(self, frame_num):
        if self.cap and self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_num))
            self._reset_state()

    def step_frame(self, delta=1):
        if self.cap and self.cap.isOpened():
            if self.is_playing:
                self.toggle_play()
            curr = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            self.seek(curr + delta)
            self.is_playing = True
            self.process_one_frame()
            self.is_playing = False
            self.play_state_changed.emit(False)

    def toggle_play(self):
        self.is_playing = not self.is_playing
        self.play_state_changed.emit(self.is_playing)

    def toggle_record(self, file_path=None):
        if file_path:
            self.recording_path = file_path
        else:
            if self.writer:
                self.writer.release()
                self.writer = None
                self.recording_path = None
                self.recording_status.emit(False)

    def snapshot(self, file_path):
        self._pending_snapshot = file_path

    def stop(self):
        self.is_running = False
        self.is_playing = False
        if self.cap: self.cap.release()
        if self.writer: self.writer.release()
        self.quit()

    def process_one_frame(self):
        self.run(single_step=True)

    # ---------------- Visualization Handlers ----------------
    def _viz_optical_flow(self, frame, display_frame, flow, **kwargs):
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv = np.zeros_like(frame)
        hsv[..., 1] = 255
        hsv[..., 0] = ang * 90 / np.pi
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def _viz_vector_field(self, frame, display_frame, flow, h, w, **kwargs):
        viz_layer = display_frame.copy()
        step = 20
        for y in range(0, h, step):
            for x in range(0, w, step):
                fx, fy = flow[y, x]
                mag = math.hypot(fx, fy)
                if mag > 1.0:
                    cv2.arrowedLine(viz_layer, (x, y), (int(x + fx * 2), int(y + fy * 2)), (0, 255, 0), 1, tipLength=0.4)
        return viz_layer

    def _viz_edge_wireframe(self, frame, display_frame, thresh, rx, ry, rh, rw, **kwargs):
        viz_layer = display_frame.copy()
        edges = cv2.Canny(thresh, 50, 150)
        edges = cv2.dilate(edges, None, iterations=1)
        region = viz_layer[ry:ry+rh, rx:rx+rw]
        region[edges == 255] = (255, 255, 0)
        return viz_layer

    def _viz_speed_map(self, frame, display_frame, flow, **kwargs):
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return cv2.applyColorMap(mag_norm, cv2.COLORMAP_JET)

    def _viz_isolate(self, frame, display_frame, thresh, h, w, rx, ry, rh, rw, **kwargs):
        viz_layer = np.zeros_like(display_frame)
        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[ry:ry+rh, rx:rx+rw] = thresh
        full_mask = cv2.dilate(full_mask, None, iterations=2)
        viz_layer[full_mask == 255] = display_frame[full_mask == 255]
        return viz_layer

    def _viz_long_exposure(self, frame, **kwargs):
        if self.exposure_frame is None:
            self.exposure_frame = frame.copy().astype(np.float32)
        self.exposure_frame = cv2.addWeighted(self.exposure_frame, 0.95, frame.astype(np.float32), 0.05, 0)
        return self.exposure_frame.astype(np.uint8)

    def _viz_sparks(self, frame, display_frame, largest_contour, rx, ry, **kwargs):
        viz_layer = display_frame.copy()
        if largest_contour is not None:
            top_pt = tuple(largest_contour[largest_contour[:, :, 1].argmin()][0])
            if np.random.rand() > 0.3:
                self.particles.append([top_pt[0] + rx, top_pt[1] + ry, np.random.uniform(-1, 1), np.random.uniform(-2, 0), np.random.uniform(50, 100)])
        new_particles = []
        for p in self.particles:
            p[0] += p[2]; p[1] += p[3]; p[3] += 0.05; p[4] -= 1
            if p[4] > 0:
                a = p[4] / 100
                cv2.circle(viz_layer, (int(p[0]), int(p[1])), 2, (int(255 * a), int(150 * a), 0), -1)
                new_particles.append(p)
        self.particles = new_particles
        return viz_layer

    def _viz_constellation(self, frame, display_frame, **kwargs):
        viz_layer = display_frame.copy()
        full_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.prev_frame_full is None:
            self.prev_frame_full = full_gray.copy()
        if self.lk_points is None or len(self.lk_points) < 10 or self.frame_counter % 30 == 0:
            self.lk_points = cv2.goodFeaturesToTrack(self.prev_frame_full, maxCorners=150, qualityLevel=0.05, minDistance=10)
        if self.lk_points is not None and len(self.lk_points) > 0:
            new_points, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_frame_full, full_gray, self.lk_points, None)
            if new_points is not None:
                good_new = new_points[st == 1]
                good_old = self.lk_points[st == 1]
                for new, old in zip(good_new, good_old):
                    a, b = new.ravel(); c, d = old.ravel()
                    cv2.line(viz_layer, (int(c), int(d)), (int(a), int(b)), (0, 255, 255), 2)
                    cv2.circle(viz_layer, (int(a), int(b)), 3, (255, 0, 255), -1)
                self.lk_points = good_new.reshape(-1, 1, 2)
        self.prev_frame_full = full_gray.copy()
        return viz_layer

    def _viz_neon_glow(self, frame, display_frame, contours, rx, ry, rh, rw, **kwargs):
        viz_layer = display_frame.copy()
        glow_layer = np.zeros_like(frame)
        cv2.drawContours(glow_layer[ry:ry+rh, rx:rx+rw], contours, -1, (255, 255, 255), 2)
        glow_layer = cv2.GaussianBlur(glow_layer, (21, 21), 0)
        glow_layer[:, :, 1] = glow_layer[:, :, 0]
        viz_layer = cv2.addWeighted(viz_layer, 1.0, glow_layer, 0.8, 0)
        return viz_layer

    def _viz_motion_grid(self, frame, display_frame, thresh, h, w, rx, ry, rh, rw, **kwargs):
        viz_layer = display_frame.copy()
        grid_size = 40
        for gy in range(0, h, grid_size):
            for gx in range(0, w, grid_size):
                sub = thresh[max(0, gy - ry):min(rh, gy - ry + grid_size), max(0, gx - rx):min(rw, gx - rx + grid_size)]
                density = np.count_nonzero(sub) / (grid_size * grid_size)
                if density > 0.05:
                    r = min(255, int(density * 1000))
                    g = min(255, int(255 - density * 500))
                    cv2.rectangle(viz_layer, (gx, gy), (gx + grid_size, gy + grid_size), (0, g, r), -1)
        viz_layer = cv2.addWeighted(display_frame, 0.4, viz_layer, 0.6, 0)
        return viz_layer

    def _viz_heatmap(self, gray, display_frame, thresh, rx, ry, rh, rw, **kwargs):
        if self.heatmap_accum is None:
            self.heatmap_accum = np.zeros(gray.shape, dtype=np.float32)
        self.heatmap_accum += thresh.astype(np.float32)
        self.heatmap_accum *= 0.98
        heat_vis = cv2.normalize(self.heatmap_accum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heat_vis = cv2.applyColorMap(heat_vis, cv2.COLORMAP_JET)
        viz_layer = display_frame.copy()
        viz_layer[ry:ry+rh, rx:rx+rw] = heat_vis
        return viz_layer

    def _viz_echo_trails(self, display_frame, thresh, rx, ry, rh, rw, **kwargs):
        self.contour_history.append(thresh)
        if len(self.contour_history) > 6:
            self.contour_history.pop(0)
        viz_layer = display_frame.copy()
        for i, hist_mask in enumerate(self.contour_history):
            color_val = int((i / len(self.contour_history)) * 255)
            hist_contours, _ = cv2.findContours(hist_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in hist_contours:
                if cv2.contourArea(c) > self.min_area:
                    cv2.drawContours(viz_layer[ry:ry+rh, rx:rx+rw], [c], -1, (color_val, 0, 255 - color_val), 2)
        return viz_layer

    def _viz_standard(self, thresh, rx, ry, rh, rw, **kwargs):
        h, w = kwargs['h'], kwargs['w']
        viz_layer = np.zeros((h, w, 3), dtype=np.uint8)
        mask_rgb = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)
        viz_layer[ry:ry+rh, rx:rx+rw] = mask_rgb
        return viz_layer

    # ---------------- Main processing loop ----------------
    def run(self, single_step=False):
        while self.is_running:
            if (self.is_playing or single_step) and self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                
                if not ret:
                    if self.loop_video and not single_step:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self._reset_state()
                        continue
                    else:
                        self.is_playing = False
                        self.play_state_changed.emit(False)
                        self.finished_video.emit()
                        if self.writer:
                            self.toggle_record()
                        if single_step: return
                        continue

                try:
                    self.frame_counter += 1
                    start_time = cv2.getTickCount()

                    motion_score = 0.0
                    display_frame = frame.copy()
                    h, w = frame.shape[:2]

                    if self.roi:
                        rx, ry, rw, rh = self.roi
                        cv2.rectangle(display_frame, (rx, ry), (rx + rw, ry + rh), (255, 0, 255), 2)
                    else:
                        rx, ry, rw, rh = 0, 0, w, h

                    roi_frame = frame[ry:ry+rh, rx:rx+rw]
                    if roi_frame.size == 0:
                        if single_step: return
                        continue

                    gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
                    gray = cv2.GaussianBlur(gray, (self.blur_val, self.blur_val), 0)

                    if self.method == "MOG2":
                        fg_mask = self.fgbg.apply(gray)
                        _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
                    else:
                        if self.prev_frame is None:
                            self.prev_frame = gray
                        frame_diff = cv2.absdiff(self.prev_frame, gray)
                        _, thresh = cv2.threshold(frame_diff, self.threshold, 255, cv2.THRESH_BINARY)
                    
                    self.prev_frame = gray
                    thresh = cv2.dilate(thresh, None, iterations=2)

                    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    total_motion_area = 0
                    largest_contour = None
                    valid_rects = []

                    for c in contours:
                        area = cv2.contourArea(c)
                        if area < self.min_area: continue
                        total_motion_area += area
                        if largest_contour is None or area > cv2.contourArea(largest_contour):
                            largest_contour = c
                        x, y, cw, ch = cv2.boundingRect(c)
                        valid_rects.append((x + rx + cw // 2, y + ry + ch // 2, x + rx, y + ry, cw, ch))

                    total_pixels = rw * rh
                    if total_pixels > 0:
                        motion_score = (total_motion_area / total_pixels) * 100

                    self.fft_window = np.roll(self.fft_window, -1)
                    self.fft_window[-1] = motion_score
                    
                    end_time = cv2.getTickCount()
                    proc_time = (end_time - start_time) / cv2.getTickFrequency()
                    target_ms = 1000.0 / self.source_fps
                    skip_heavy = (proc_time * 1000.0 > target_ms) and not single_step

                    if not skip_heavy and self.frame_counter % 5 == 0 and self.tab_visibility.get("data", True):
                        fft_vals = np.abs(np.fft.rfft(self.fft_window - np.mean(self.fft_window)))
                        self.fft_ready.emit(fft_vals)

                    flow = None
                    need_flow = self.viz_mode in VIZ_MODES_NEED_FLOW
                    need_compass = (not skip_heavy and self.frame_counter % 5 == 0 and 
                                    self.tab_visibility.get("compass", False) and not single_step)
                    
                    if need_flow or need_compass:
                        if self.prev_frame_full is None:
                            self.prev_frame_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        curr_full_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        flow = cv2.calcOpticalFlowFarneback(self.prev_frame_full, curr_full_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                        self.prev_frame_full = curr_full_gray

                        if need_compass:
                            mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                            mask = mag > 1.0
                            if np.any(mask):
                                avg_fx = float(np.mean(flow[..., 0][mask]))
                                avg_fy = float(np.mean(flow[..., 1][mask]))
                            else:
                                avg_fx, avg_fy = 0.0, 0.0
                            self.compass_ready.emit(avg_fx, avg_fy)

                    # --- Visualization Dispatch ---
                    if not self.mask_only:
                        handler = self.viz_handlers.get(self.viz_mode, self._viz_standard)
                        kwargs = {
                            'frame': frame, 'display_frame': display_frame, 'gray': gray, 'thresh': thresh,
                            'flow': flow, 'h': h, 'w': w, 'rx': rx, 'ry': ry, 'rh': rh, 'rw': rw,
                            'contours': contours, 'largest_contour': largest_contour
                        }
                        viz_layer = handler(**kwargs)

                        if self.viz_mode in VIZ_MODES_BLEND:
                            display_frame = cv2.addWeighted(display_frame, 1.0 - self.alpha_blend, viz_layer, self.alpha_blend, 0)
                        else:
                            display_frame = viz_layer
                    else:
                        # Mask only view
                        display_frame = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)
                        display_frame[ry:ry+rh, rx:rx+rw] = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)

                    if not skip_heavy and self.tab_visibility.get("terrain", False):
                        if self.slit_scan_accum is None:
                            self.slit_scan_accum = np.zeros((h, w, 3), dtype=np.uint8)
                        slice_idx = (w // 2) & ~1
                        self.slit_scan_accum = np.roll(self.slit_scan_accum, -2, axis=1)
                        self.slit_scan_accum[:, -2:, :] = display_frame[:, slice_idx:slice_idx + 2, :]
                        ss_rgb = cv2.cvtColor(self.slit_scan_accum, cv2.COLOR_BGR2RGB)
                        q_ss = QImage(ss_rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()
                        self.slit_scan_ready.emit(q_ss)

                        if self.frame_counter % 3 == 0:
                            small_mask = cv2.resize(thresh, (40, 40))
                            self.terrain_ready.emit(small_mask.astype(np.float32))

                    if self.show_trails and largest_contour is not None:
                        M = cv2.moments(largest_contour)
                        if M["m00"] != 0:
                            cx = int(M["m10"] / M["m00"]) + rx
                            cy = int(M["m01"] / M["m00"]) + ry
                            self.trail_points.append((cx, cy))
                            if len(self.trail_points) > 40:
                                self.trail_points.pop(0)
                            for i in range(1, len(self.trail_points)):
                                pt1 = self.trail_points[i - 1]
                                pt2 = self.trail_points[i]
                                if self.viz_mode == "Directional Trails" and flow is not None:
                                    fx, fy = flow[pt2[1], pt2[0]]
                                    ang = math.atan2(fy, fx)
                                    hue = int((ang * 180 / math.pi) / 2) % 180
                                    hsv_color = np.array([[[hue, 255, 255]]], dtype=np.uint8)
                                    color_bgr = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0].tolist()
                                else:
                                    alpha = i / len(self.trail_points)
                                    color_bgr = (int(255 * alpha), 0, int(255 * (1 - alpha)))
                                cv2.line(display_frame, pt1, pt2, color_bgr, 3)

                    if self.show_tracking:
                        tracked = self.tracker.update(valid_rects)
                        for tid, obj_data in tracked.items():
                            cx, cy, color, bx, by, bw, bh = obj_data[:6]
                            cv2.rectangle(display_frame, (bx, by), (bx + bw, by + bh), color, 2)
                            cv2.putText(display_frame, f"ID:{tid}", (bx, by - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    else:
                        for r in valid_rects:
                            cv2.rectangle(display_frame, (r[2], r[3]), (r[2] + r[4], r[3] + r[5]), (0, 255, 0), 2)

                    if self.show_hud:
                        cv2.rectangle(display_frame, (0, 0), (320, 110), (0, 0, 0), -1)
                        cv2.putText(display_frame, f"FPS: {self.fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        cv2.putText(display_frame, f"Motion: {motion_score:.2f}%", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        cv2.putText(display_frame, f"Viz: {self.viz_mode}", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        cv2.putText(display_frame, f"Frame: {self.frame_counter}/{self.total_frames if self.total_frames < 10**9 else 'INF'}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                        if self.writer:
                            cv2.circle(display_frame, (300, 25), 8, (0, 0, 255), -1)
                            cv2.putText(display_frame, "REC", (275, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                    self.motion_history.append((self.frame_counter, motion_score))
                    if len(self.motion_history) > MAX_MOTION_HISTORY:
                        self.motion_history.pop(0)

                    end_time = cv2.getTickCount()
                    proc_time = (end_time - start_time) / cv2.getTickFrequency()
                    self.fps = 1.0 / max(0.001, proc_time)

                    if self.recording_path and not self.writer:
                        fourcc = cv2.VideoWriter_fourcc(*'XVID')
                        self.writer = cv2.VideoWriter(self.recording_path, fourcc, self.source_fps, (w, h))
                        self.recording_status.emit(True)
                    if self.writer:
                        self.writer.write(display_frame)

                    if self._pending_snapshot:
                        cv2.imwrite(self._pending_snapshot, cv2.cvtColor(display_frame, cv2.COLOR_RGB2BGR))
                        self.snapshot_saved.emit(self._pending_snapshot)
                        self._pending_snapshot = None

                    rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                    q_img = QImage(rgb_frame.data, w, h, w * 3, QImage.Format_RGB888).copy()

                    full_mask_ui = np.zeros((h, w, 3), dtype=np.uint8)
                    full_mask_ui[ry:ry+rh, rx:rx+rw] = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)
                    q_mask = QImage(full_mask_ui.data, w, h, w * 3, QImage.Format_RGB888).copy()

                    t_curr = self.frame_counter / max(1.0, self.source_fps)
                    t_total = (self.total_frames / max(1.0, self.source_fps) if self.total_frames < 10**9 else 0)
                    time_str = f"{timedelta(seconds=int(t_curr))} / {timedelta(seconds=int(t_total)) if t_total else '--:--:--'}"

                    self.frame_ready.emit(q_img, q_mask, motion_score, self.frame_counter, self.fps, time_str)

                    # --- Sync Playback FPS ---
                    if not single_step:
                        sleep_ms = max(1, target_ms - (proc_time * 1000))
                        self.msleep(int(sleep_ms))

                except Exception as e:
                    self.error_occurred.emit(f"Frame skipped: {e}")
                    continue

            if single_step:
                return
            self.msleep(10)


# ============================================================================
# Main Window
# ============================================================================
class MotionTrackingStudio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Motion Tracking & Viz Studio")
        self.resize(1500, 850)
        self.setStyleSheet("background-color: #121212; color: #e0e0e0;")

        self.worker = VideoWorker()
        self.worker.frame_ready.connect(self.update_frames)
        self.worker.fft_ready.connect(self.update_fft_graph)
        self.worker.terrain_ready.connect(self.update_3d_terrain)
        self.worker.slit_scan_ready.connect(self.update_slit_scan)
        self.worker.compass_ready.connect(self.update_compass)
        self.worker.video_loaded.connect(self.setup_seekbar)
        self.worker.finished_video.connect(self.on_video_end)
        self.worker.recording_status.connect(self.update_recording_ui)
        self.worker.play_state_changed.connect(self.update_play_btn)
        self.worker.error_occurred.connect(self.show_error)
        self.worker.snapshot_saved.connect(self.on_snapshot_saved)
        self.worker.start()
        
        self.compass_history = deque(maxlen=20)
        
        self.init_ui()
        self._setup_shortcuts()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        self.video_label = ResizableVideoLabel()
        self.video_label.setText("Load Video\n\nDraw ROI by clicking and dragging\n\nShortcuts: Space=Play/Pause, ←/→=Step, R=Record, S=Snapshot")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; color: #888; font-size: 14px; border: 2px solid #333;")
        self.video_label.roi_drawn.connect(self.worker.set_roi)

        self.seek_slider = QSlider(Qt.Horizontal)
        self.seek_slider.setEnabled(False)
        self.seek_slider.setToolTip("Seek through video")
        self.seek_slider.sliderMoved.connect(self.worker.seek)

        ctrl_layout1 = QHBoxLayout()
        self.load_btn = QPushButton("Load Video")
        self.load_btn.setToolTip("Open a video file from disk")
        self.load_btn.clicked.connect(self.load_video)
        
        self.webcam_btn = QPushButton("Webcam")
        self.webcam_btn.setToolTip("Connect to default webcam (index 0)")
        self.webcam_btn.clicked.connect(self.load_webcam)
        
        self.clear_roi_btn = QPushButton("Clear ROI")
        self.clear_roi_btn.setToolTip("Remove the Region of Interest")
        self.clear_roi_btn.clicked.connect(self.clear_roi)
        
        self.record_btn = QPushButton("Start Recording")
        self.record_btn.setToolTip("Start recording the visualized output to an AVI file")
        
        self.snapshot_btn = QPushButton("Snapshot")
        self.snapshot_btn.setToolTip("Save the current frame as a PNG")
        self.snapshot_btn.clicked.connect(self.save_snapshot)
        
        self.export_btn = QPushButton("Export CSV")
        self.export_btn.setToolTip("Export historical motion score data to CSV")
        self.export_btn.clicked.connect(self.export_csv)
        
        self.reset_btn = QPushButton("Reset History")
        self.reset_btn.setToolTip("Clear graphs, trails, and tracking data")
        self.reset_btn.clicked.connect(self.reset_history)
        
        for btn in [self.load_btn, self.webcam_btn, self.clear_roi_btn, self.record_btn, self.snapshot_btn, self.export_btn, self.reset_btn]:
            btn.setStyleSheet("padding: 10px; background-color: #007acc; font-weight: bold;")
            ctrl_layout1.addWidget(btn)
        self.record_btn.setStyleSheet("padding: 10px; background-color: #aa0000; font-weight: bold;")

        ctrl_layout2 = QHBoxLayout()
        self.step_back_btn = QPushButton("◀ Step")
        self.step_back_btn.setToolTip("Step backward 1 frame")
        self.step_back_btn.clicked.connect(lambda: self.worker.step_frame(-1))
        
        self.play_btn = QPushButton("Play")
        self.play_btn.setToolTip("Play / Pause video")
        self.play_btn.clicked.connect(self.worker.toggle_play)
        
        self.step_fwd_btn = QPushButton("Step ▶")
        self.step_fwd_btn.setToolTip("Step forward 1 frame")
        self.step_fwd_btn.clicked.connect(lambda: self.worker.step_frame(1))
        
        self.loop_check = QCheckBox("Loop")
        self.loop_check.setToolTip("Loop video continuously")
        self.loop_check.stateChanged.connect(self.worker.set_loop)

        for btn in [self.step_back_btn, self.play_btn, self.step_fwd_btn]:
            btn.setStyleSheet("padding: 10px; background-color: #333; font-weight: bold;")
            ctrl_layout2.addWidget(btn)
        ctrl_layout2.addWidget(self.loop_check)

        viz_group = QGroupBox("Visualization Options")
        viz_layout = QHBoxLayout(viz_group)

        self.viz_combo = QComboBox()
        self.viz_combo.setToolTip("Select visualization overlay mode")
        self.viz_combo.addItems([
            "Standard", "Heatmap", "Optical Flow", "Speed Map", "Vector Field",
            "Edge Wireframe", "Constellation (LK)", "Neon Glow", "Motion Grid",
            "Echo Trails", "Long Exposure", "Sparks", "Isolate (Black BG)", "Directional Trails"
        ])
        self.viz_combo.currentTextChanged.connect(self.update_modes)

        self.trails_check = QCheckBox("Trails")
        self.trails_check.setToolTip("Draw a trail following the largest contour")
        self.hud_check = QCheckBox("HUD"); self.hud_check.setChecked(True)
        self.hud_check.setToolTip("Toggle Heads-Up Display text")
        self.track_check = QCheckBox("Tracking"); self.track_check.setChecked(True)
        self.track_check.setToolTip("Enable bounding box object tracking")
        self.mask_check = QCheckBox("Mask Only")
        self.mask_check.setToolTip("View only the raw binary motion mask (ignores viz mode)")
        
        for chk in (self.trails_check, self.track_check, self.hud_check, self.mask_check):
            chk.stateChanged.connect(self.update_modes)

        viz_layout.addWidget(QLabel("Mode:"))
        viz_layout.addWidget(self.viz_combo, 1)
        viz_layout.addWidget(self.trails_check)
        viz_layout.addWidget(self.track_check)
        viz_layout.addWidget(self.hud_check)
        viz_layout.addWidget(self.mask_check)

        left_layout.addWidget(self.video_label, 4)
        left_layout.addWidget(self.seek_slider, 1)
        left_layout.addLayout(ctrl_layout1, 1)
        left_layout.addLayout(ctrl_layout2, 1)
        left_layout.addWidget(viz_group, 1)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self._on_tab_changed)

        # Tab 1: Data & FFT
        tab1 = QWidget()
        tab1_layout = QVBoxLayout(tab1)
        self.mask_label = QLabel("Raw Motion Mask")
        self.mask_label.setAlignment(Qt.AlignCenter)
        self.mask_label.setStyleSheet("background-color: black; min-height: 100px; border: 1px solid #333;")

        pg.setConfigOption('background', '#1e1e1e')
        pg.setConfigOption('foreground', 'w')

        self.graph_widget = pg.PlotWidget()
        self.graph_widget.setTitle("Motion Amplitude (Time Domain)")
        self.graph_widget.showGrid(x=True, y=True, alpha=0.3)
        self.graph_data = np.zeros(200)
        self.curve = self.graph_widget.plot(self.graph_data, fillLevel=0, pen=pg.mkPen(color='c', width=2), brush=pg.mkBrush(0, 255, 255, 50))
        self.alert_line = pg.InfiniteLine(pos=10, angle=0, pen=pg.mkPen(color='r', style=Qt.DashLine, width=2))
        self.graph_widget.addItem(self.alert_line)

        self.fft_widget = pg.PlotWidget()
        self.fft_widget.setTitle("Motion Frequency (FFT)")
        self.fft_widget.showGrid(x=True, y=True, alpha=0.3)
        self.fft_curve = self.fft_widget.plot(pen=pg.mkPen(color='m', width=2))
        self.fft_widget.setXRange(0, 64)

        tab1_layout.addWidget(self.mask_label, 2)
        tab1_layout.addWidget(self.graph_widget, 2)
        tab1_layout.addWidget(self.fft_widget, 2)
        self.tabs.addTab(tab1, "Data & FFT")

        # Tab 2: 3D & Temporal
        tab2 = QWidget()
        tab2_layout = QVBoxLayout(tab2)
        self.view3d = gl.GLViewWidget()
        self.view3d.setCameraPosition(distance=50, elevation=20, azimuth=45)
        X, Y = np.meshgrid(np.linspace(-10, 10, 40), np.linspace(-10, 10, 40))
        self.terrain_Z = np.zeros((40, 40))
        self.terrain_item = gl.GLSurfacePlotItem(X=X, Y=Y, Z=self.terrain_Z, shader='shaded', color=(0.5, 0.5, 1, 1), drawEdges=False, smooth=True)
        self.view3d.addItem(self.terrain_item)

        self.slit_scan_label = QLabel("Slit-Scan (Time-Slice) View")
        self.slit_scan_label.setAlignment(Qt.AlignCenter)
        self.slit_scan_label.setStyleSheet("background-color: black; min-height: 100px; border: 1px solid #333;")
        tab2_layout.addWidget(self.view3d, 3)
        tab2_layout.addWidget(self.slit_scan_label, 2)
        self.tabs.addTab(tab2, "3D & Temporal")

        # Tab 3: Compass
        tab3 = QWidget()
        tab3_layout = QVBoxLayout(tab3)
        self.compass_widget = pg.PlotWidget()
        self.compass_widget.setTitle("Aggregate Motion Direction")
        self.compass_widget.setAspectLocked()
        self.compass_widget.hideAxis('bottom')
        self.compass_widget.hideAxis('left')
        self.compass_widget.setXRange(-10, 10)
        self.compass_widget.setYRange(-10, 10)

        circle = pg.Qt.QtGui.QGraphicsEllipseItem(-8, -8, 16, 16)
        circle.setPen(pg.mkPen(color='w', width=1))
        self.compass_widget.addItem(circle)
        
        # Compass history trail item
        self.compass_trail_curve = self.compass_widget.plot(pen=pg.mkPen(color='c', width=2, style=Qt.DotLine))
        
        for txt, pos, anchor in [("N", (0, 8), (0.5, 1)), ("S", (0, -8), (0.5, 0)), ("E", (8, 0), (0, 0.5)), ("W", (-8, 0), (1, 0.5))]:
            item = pg.TextItem(txt, color='w', anchor=anchor)
            item.setPos(*pos)
            self.compass_widget.addItem(item)

        self.compass_arrow = pg.ArrowItem(pos=(0, 0), angle=0, pen=pg.mkPen(color='c', width=3), brush='c')
        self.compass_widget.addItem(self.compass_arrow)
        tab3_layout.addWidget(self.compass_widget)
        self.tabs.addTab(tab3, "Compass")

        right_layout.addWidget(self.tabs)

        settings_group = QGroupBox("Detection Tuning")
        settings_layout = QFormLayout(settings_group)

        self.thresh_slider = QSlider(Qt.Horizontal)
        self.thresh_slider.setRange(5, 100); self.thresh_slider.setValue(25)
        self.thresh_slider.setToolTip("Pixel difference threshold for motion detection")
        self.thresh_slider.valueChanged.connect(self.update_settings)
        self.thresh_label = QLabel("25")

        self.blur_slider = QSlider(Qt.Horizontal)
        self.blur_slider.setRange(1, 51); self.blur_slider.setValue(21)
        self.blur_slider.setSingleStep(2)
        self.blur_slider.setToolTip("Gaussian blur kernel size (reduces noise)")
        self.blur_slider.valueChanged.connect(self.update_settings)
        self.blur_label = QLabel("21")

        self.area_slider = QSlider(Qt.Horizontal)
        self.area_slider.setRange(50, 5000); self.area_slider.setValue(500)
        self.area_slider.setToolTip("Minimum contour area to be considered valid motion")
        self.area_slider.valueChanged.connect(self.update_settings)
        self.area_label = QLabel("500")

        self.alert_slider = QSlider(Qt.Horizontal)
        self.alert_slider.setRange(0, 100); self.alert_slider.setValue(10)
        self.alert_slider.setToolTip("Motion percentage to trigger red alert on graph")
        self.alert_slider.valueChanged.connect(self.update_settings)
        self.alert_label = QLabel("10%")

        self.alpha_slider = QSlider(Qt.Horizontal)
        self.alpha_slider.setRange(0, 100); self.alpha_slider.setValue(60)
        self.alpha_slider.setToolTip("Opacity/blend of the visualization overlay")
        self.alpha_slider.valueChanged.connect(self.update_settings)
        self.alpha_label = QLabel("60%")

        settings_layout.addRow("Threshold:", self.thresh_slider)
        settings_layout.addRow("Value:", self.thresh_label)
        settings_layout.addRow("Blur Kernel:", self.blur_slider)
        settings_layout.addRow("Value:", self.blur_label)
        settings_layout.addRow("Min Area:", self.area_slider)
        settings_layout.addRow("Value:", self.area_label)
        settings_layout.addRow("Alert Thresh:", self.alert_slider)
        settings_layout.addRow("Value:", self.alert_label)
        settings_layout.addRow("Overlay Blend:", self.alpha_slider)
        settings_layout.addRow("Value:", self.alpha_label)

        right_layout.addWidget(settings_group, 1)

        main_layout.addWidget(left_panel, 7)
        main_layout.addWidget(right_panel, 5)

        self.status_bar = self.statusBar()
        self.stats_label = QLabel("Ready")
        self.status_bar.addWidget(self.stats_label)

    def _setup_shortcuts(self):
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.worker.toggle_play)
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.worker.step_frame(1))
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self.worker.step_frame(-1))
        QShortcut(QKeySequence("R"), self, activated=self.toggle_recording)
        QShortcut(QKeySequence("S"), self, activated=self.save_snapshot)
        QShortcut(QKeySequence("C"), self, activated=self.clear_roi)

    def _on_tab_changed(self, idx):
        self.worker.set_tab_visibility("data", idx == 0)
        self.worker.set_tab_visibility("terrain", idx == 1)
        self.worker.set_tab_visibility("compass", idx == 2)

    def update_settings(self):
        t = self.thresh_slider.value()
        b = self.blur_slider.value()
        a = self.area_slider.value()
        al = self.alert_slider.value()
        alp = self.alpha_slider.value()
        self.thresh_label.setText(str(t))
        self.blur_label.setText(str(b))
        self.area_label.setText(str(a))
        self.alert_label.setText(f"{al}%")
        self.alpha_label.setText(f"{alp}%")
        self.worker.set_parameters(t, b, a, al, alp / 100.0)
        self.alert_line.setPos(al)

    def update_modes(self):
        viz = self.viz_combo.currentText()
        trails = self.trails_check.isChecked()
        hud = self.hud_check.isChecked()
        track = self.track_check.isChecked()
        mask_only = self.mask_check.isChecked()
        method = ("Diff" if viz in VIZ_MODES_NEED_FLOW else "MOG2")
        self.worker.set_modes(method, viz, trails, hud, track, mask_only)

    def update_fft_graph(self, fft_data):
        self.fft_curve.setData(fft_data)

    def update_3d_terrain(self, mask_data):
        scaled_z = mask_data * 0.1
        self.terrain_item.setData(Z=scaled_z)

    def update_slit_scan(self, q_img):
        pixmap = QPixmap.fromImage(q_img).scaled(self.slit_scan_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.slit_scan_label.setPixmap(pixmap)

    def update_compass(self, fx, fy):
        if fx == 0 and fy == 0:
            self.compass_arrow.setStyle(angle=0)
            return
        
        ang_rad = math.atan2(fx, -fy)
        ang_deg = math.degrees(ang_rad)
        self.compass_arrow.setStyle(angle=-ang_deg)
        
        # Update trail history
        self.compass_history.append((fx, fy))
        if len(self.compass_history) > 1:
            x_data = [p[0] for p in self.compass_history]
            y_data = [p[1] for p in self.compass_history]
            self.compass_trail_curve.setData(x_data, y_data)

    def clear_roi(self):
        self.worker.clear_roi()
        self.video_label.clear_roi()

    def reset_history(self):
        self.worker.reset_history()
        self.compass_history.clear()
        self.compass_trail_curve.clear()
        self.graph_data = np.zeros(200)
        self.curve.setData(self.graph_data)
        self.status_bar.showMessage("History, trails, and tracking reset.", 3000)

    def load_video(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Open Video File", "", "Video Files (*.mp4 *.avi *.mov *.mkv *.webm)")
        if file_name:
            self.worker.load_video(file_name)

    def load_webcam(self):
        self.worker.load_video("0")

    def save_snapshot(self):
        file_name, _ = QFileDialog.getSaveFileName(self, "Save Snapshot", "snapshot.png", "PNG Image (*.png)")
        if file_name:
            self.worker.snapshot(file_name)

    def export_csv(self):
        if not self.worker.motion_history:
            self.show_error("No motion data recorded yet.")
            return
        file_name, _ = QFileDialog.getSaveFileName(self, "Export Motion Data", "motion_data.csv", "CSV Files (*.csv)")
        if file_name:
            self.worker.export_csv(file_name)
            self.status_bar.showMessage(f"Data exported to {file_name}", 3000)

    def on_snapshot_saved(self, path):
        self.status_bar.showMessage(f"Snapshot saved: {path}", 3000)

    def show_error(self, msg):
        self.status_bar.showMessage(msg, 5000)

    def setup_seekbar(self, total_frames, fps):
        if total_frames > 0 and total_frames < 10**9:
            self.seek_slider.setEnabled(True)
            self.seek_slider.setRange(0, total_frames)
        else:
            self.seek_slider.setEnabled(False)
        self.setWindowTitle(f"Motion Tracking & Viz Studio   (FPS: {fps:.1f})")

    def update_frames(self, q_img, q_mask, motion_score, frame_num, fps, time_str):
        pixmap = QPixmap.fromImage(q_img)
        self.video_label.setPixmap(pixmap)

        pixmap_m = QPixmap.fromImage(q_mask).scaled(self.mask_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.mask_label.setPixmap(pixmap_m)

        self.stats_label.setText(f"FPS: {fps:.1f} | Motion: {motion_score:.2f}% | Frame: {frame_num} | Time: {time_str}")

        if self.seek_slider.isEnabled():
            self.seek_slider.blockSignals(True)
            self.seek_slider.setValue(frame_num)
            self.seek_slider.blockSignals(False)

        self.graph_data = np.roll(self.graph_data, -1)
        self.graph_data[-1] = motion_score
        self.curve.setData(self.graph_data)

        if motion_score > self.alert_slider.value():
            self.curve.setBrush(pg.mkBrush(255, 0, 0, 100))
            self.curve.setPen(pg.mkPen(color='r', width=2))
        else:
            self.curve.setBrush(pg.mkBrush(0, 255, 255, 50))
            self.curve.setPen(pg.mkPen(color='c', width=2))

    def update_play_btn(self, is_playing):
        if is_playing:
            self.play_btn.setStyleSheet("padding: 10px; background-color: #aa0000; font-weight: bold;")
            self.play_btn.setText("Pause")
        else:
            self.play_btn.setStyleSheet("padding: 10px; background-color: #007acc; font-weight: bold;")
            self.play_btn.setText("Play")

    def toggle_recording(self):
        if self.worker.writer:
            self.worker.toggle_record()
        else:
            file_name, _ = QFileDialog.getSaveFileName(self, "Save Recording", "recording.avi", "AVI Video (*.avi)")
            if file_name:
                self.worker.toggle_record(file_name)

    def update_recording_ui(self, is_recording):
        if is_recording:
            self.record_btn.setText("Stop Recording")
            self.record_btn.setStyleSheet("padding: 10px; background-color: #ff0000; font-weight: bold;")
        else:
            self.record_btn.setText("Start Recording")
            self.record_btn.setStyleSheet("padding: 10px; background-color: #aa0000; font-weight: bold;")

    def on_video_end(self):
        self.status_bar.showMessage("Video finished.", 3000)

    def closeEvent(self, event):
        self.worker.stop()
        self.worker.wait(3000)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MotionTrackingStudio()
    window.show()
    sys.exit(app.exec())