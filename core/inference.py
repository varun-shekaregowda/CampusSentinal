import cv2
import time
import numpy as np
import collections
import os
import shutil
import subprocess
import multiprocessing as mp
from ultralytics import YOLO
from core.event_manager import event_manager
from core.config_manager import config_manager
import math


def _find_ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def write_browser_playable_clip(frames, base_path_no_ext: str, fps: float = 25.0) -> str:
    """
    Encodes a list of BGR frames into a browser-playable MP4 (H.264 + faststart)
    or WebM (VP8/VP9) using atomic temp-file replacement. Never uses mp4v.
    Works for any clip length (>= 1 frame, no 30s minimum).
    """
    if not frames:
        return ""

    if fps is None or fps <= 0 or math.isnan(fps):
        fps = 25.0

    parent = os.path.dirname(base_path_no_ext)
    if parent:
        os.makedirs(parent, exist_ok=True)

    h, w = frames[0].shape[:2]

    # 1. Preferred: FFmpeg H.264 (yuv420p + faststart) for universal Chrome/HTML5 playback
    ffmpeg_exe = _find_ffmpeg_exe()
    if ffmpeg_exe:
        tmp_mp4 = f"{base_path_no_ext}.tmp.mp4"
        final_mp4 = f"{base_path_no_ext}.mp4"
        cmd = [
            ffmpeg_exe, "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}",
            "-r", f"{fps:.2f}",
            "-i", "-",
            "-an",
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "ultrafast",
            "-movflags", "+faststart",
            tmp_mp4,
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            for f in frames:
                if f.shape[0] != h or f.shape[1] != w:
                    f = cv2.resize(f, (w, h))
                proc.stdin.write(f.tobytes())
            proc.stdin.close()
            proc.wait(timeout=30)
            if proc.returncode == 0 and os.path.exists(tmp_mp4) and os.path.getsize(tmp_mp4) > 0:
                os.replace(tmp_mp4, final_mp4)
                return final_mp4.replace("\\", "/")
        except Exception as e:
            print(f"[CampusSentinel] FFmpeg clip encode fallback: {e}")
        finally:
            if os.path.exists(tmp_mp4):
                try:
                    os.remove(tmp_mp4)
                except OSError:
                    pass

    # 2. Fallback: OpenCV browser-safe codecs only (avc1, VP80, VP90) — never mp4v
    for fourcc_str, ext in [("avc1", ".mp4"), ("VP80", ".webm"), ("VP90", ".webm")]:
        tmp_path = f"{base_path_no_ext}.tmp{ext}"
        final_path = f"{base_path_no_ext}{ext}"
        writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*fourcc_str), fps, (w, h))
        if writer.isOpened():
            try:
                for f in frames:
                    if f.shape[0] != h or f.shape[1] != w:
                        f = cv2.resize(f, (w, h))
                    writer.write(f)
            finally:
                writer.release()
            if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
                os.replace(tmp_path, final_path)
                return final_path.replace("\\", "/")
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    return ""

class MotionGator:
    """
    Edge CPU optimization layer using MOG2 Background Subtraction.
    Gating ignores static frames to save CPU cycles, while a periodic
    heartbeat ensures stationary occupants are never missed.
    """
    def __init__(self, min_area=800, heartbeat=25):
        self.min_area = min_area
        self.heartbeat = heartbeat
        self.frame_counter = 0
        self.back_sub = cv2.createBackgroundSubtractorMOG2(
            detectShadows=True,
            varThreshold=50,
            history=500
        )
        self.kernel = np.ones((5, 5), np.uint8)

    def check_motion(self, frame) -> tuple:
        self.frame_counter += 1
        is_heartbeat = (self.frame_counter % self.heartbeat == 0)

        fg_mask = self.back_sub.apply(frame)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        motion_detected = False
        motion_boxes = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_area:
                motion_detected = True
                x, y, w, h = cv2.boundingRect(contour)
                motion_boxes.append((x, y, w, h))

        should_run_yolo = motion_detected or is_heartbeat
        return should_run_yolo, fg_mask, motion_boxes

    def reset(self):
        self.back_sub = cv2.createBackgroundSubtractorMOG2(
            detectShadows=True,
            varThreshold=50,
            history=500
        )

class ExamMalpracticeAnalyzer:
    """
    Evaluates 17-keypoint skeleton outputs from YOLOv8-Pose.
    Keypoint indices:
      0: Nose, 1: Left Eye, 2: Right Eye, 3: Left Ear, 4: Right Ear,
      5: Left Shoulder, 6: Right Shoulder, 9: Left Wrist, 10: Right Wrist,
      13: Left Knee, 14: Right Knee, 15: Left Ankle, 16: Right Ankle
    """
    # Perspective-Aware Single-Invigilator Roaming Tracker Thresholds (1280x720 frame)
    SHOW_INVIGILATOR_BADGE = True
    MIN_STEP_DIST_PX = 4.0
    STANDING_ASPECT_RATIO = 1.55
    STANDING_MIN_HEIGHT_PX = 120.0
    INVIGILATOR_MIN_SPAN_PX = 45.0
    INVIGILATOR_MIN_HEIGHT_GROWTH_PX = 55.0
    INVIGILATOR_MIN_PATH_PX = 60.0
    INVIGILATOR_MIN_STANDING_RATIO = 0.60
    INVIGILATOR_MIN_SEEN_FRAMES = 8
    INVIGILATOR_TIMEOUT_SEC = 6.0
    TRACK_STALE_TIMEOUT_SEC = 15.0

    FLICKER_GRACE_SEC = 0.25
    DECAY_RATE = 1.0

    def __init__(self, fps=25, trigger_sec=1.8):
        self.fps = fps
        self.trigger_sec = float(trigger_sec)
        self.trigger_threshold = int(fps * trigger_sec)
        self.student_trackers = {} # track_id -> accumulated suspicion seconds (float)
        self.student_reasons = {}  # track_id -> list of reasons
        self.student_baseline_offset = {} # track_id -> {"baseline": float, "frames": int}
        self.student_last_suspicious_time = {} # track_id -> float timestamp
        self.student_last_eval_time = {}       # track_id -> float timestamp
        self.confirmed_malpractice_ids = set()  # track_id locked in Red until cleared

        # Strictly one active roaming invigilator per camera
        self.active_invigilator_id = None
        self.invigilator_last_seen = 0.0
        self.track_roaming_state = {} # track_id -> roaming & posture metrics

    def update_invigilator_tracker(self, tracks_info, now: float = None):
        """
        Perspective-aware roaming & posture tracker.
        Tracks bottom-center foot span, bounding-box height growth (for aisle walking
        toward/away from camera), and standing ratio to lock at most ONE invigilator.
        """
        if now is None:
            now = time.time()

        visible_ids = set()
        for item in tracks_info:
            if len(item) == 3:
                track_id, box, confs = item
            else:
                track_id, box = item
                confs = None

            tid = int(track_id)
            visible_ids.add(tid)
            x1, y1, x2, y2 = box
            bw = max(1.0, float(x2 - x1))
            bh = max(1.0, float(y2 - y1))
            cx = (float(x1) + float(x2)) / 2.0
            foot_y = float(y2)

            lower_legs_visible = False
            if confs is not None and len(confs) >= 17:
                lower_legs_visible = any(float(confs[k]) > 0.35 for k in (13, 14, 15, 16))

            is_standing = (
                (bh / bw >= self.STANDING_ASPECT_RATIO and bh >= self.STANDING_MIN_HEIGHT_PX)
                or (lower_legs_visible and bh >= self.STANDING_MIN_HEIGHT_PX)
            )

            st = self.track_roaming_state.get(tid)
            if st is None:
                self.track_roaming_state[tid] = {
                    "min_cx": cx,
                    "max_cx": cx,
                    "min_y2": foot_y,
                    "max_y2": foot_y,
                    "min_h": bh,
                    "max_h": bh,
                    "last_foot_pos": (cx, foot_y),
                    "path_length": 0.0,
                    "standing_frames": 1 if is_standing else 0,
                    "seen_frames": 1,
                    "last_seen": now,
                }
            else:
                st["min_cx"] = min(st["min_cx"], cx)
                st["max_cx"] = max(st["max_cx"], cx)
                st["min_y2"] = min(st["min_y2"], foot_y)
                st["max_y2"] = max(st["max_y2"], foot_y)
                st["min_h"] = min(st["min_h"], bh)
                st["max_h"] = max(st["max_h"], bh)
                st["seen_frames"] += 1
                if is_standing:
                    st["standing_frames"] += 1
                st["last_seen"] = now

                lx, ly = st["last_foot_pos"]
                step_dist = math.hypot(cx - lx, foot_y - ly)
                if step_dist >= self.MIN_STEP_DIST_PX:
                    st["path_length"] += step_dist
                    st["last_foot_pos"] = (cx, foot_y)

        # Sticky lock & timeout release for active invigilator
        if self.active_invigilator_id is not None:
            if self.active_invigilator_id in visible_ids:
                self.invigilator_last_seen = now
            elif (now - self.invigilator_last_seen) > self.INVIGILATOR_TIMEOUT_SEC:
                self.active_invigilator_id = None

        # Prune stale tracks unseen for > TRACK_STALE_TIMEOUT_SEC
        stale_ids = [
            tid for tid, st in self.track_roaming_state.items()
            if tid != self.active_invigilator_id and (now - st["last_seen"]) > self.TRACK_STALE_TIMEOUT_SEC
        ]
        for tid in stale_ids:
            del self.track_roaming_state[tid]
            self.student_trackers.pop(tid, None)
            self.student_reasons.pop(tid, None)
            self.student_baseline_offset.pop(tid, None)
            self.student_last_suspicious_time.pop(tid, None)
            self.student_last_eval_time.pop(tid, None)
            self.confirmed_malpractice_ids.discard(tid)

        # Elect a single qualifying invigilator if none is currently locked
        if self.active_invigilator_id is None:
            best_id = None
            best_score = -1.0
            for tid in visible_ids:
                st = self.track_roaming_state.get(tid)
                if not st or st["seen_frames"] < self.INVIGILATOR_MIN_SEEN_FRAMES:
                    continue
                foot_span = math.hypot(st["max_cx"] - st["min_cx"], st["max_y2"] - st["min_y2"])
                height_growth = st["max_h"] - st["min_h"]
                standing_ratio = st["standing_frames"] / max(st["seen_frames"], 1)
                if (
                    (foot_span >= self.INVIGILATOR_MIN_SPAN_PX or height_growth >= self.INVIGILATOR_MIN_HEIGHT_GROWTH_PX)
                    and st["path_length"] >= self.INVIGILATOR_MIN_PATH_PX
                    and standing_ratio >= self.INVIGILATOR_MIN_STANDING_RATIO
                ):
                    score = max(foot_span, height_growth)
                    if score > best_score:
                        best_score = score
                        best_id = tid

            if best_id is not None:
                self.active_invigilator_id = best_id
                self.invigilator_last_seen = now

        # Immediately clear any prior malpractice suspicion for the locked invigilator
        if self.active_invigilator_id is not None:
            self.student_trackers[self.active_invigilator_id] = 0.0
            self.student_reasons.pop(self.active_invigilator_id, None)
            self.confirmed_malpractice_ids.discard(self.active_invigilator_id)

    def analyze_student(self, track_id: int, keypoints: np.ndarray, confidences: np.ndarray, box=None, camera_angle: str = "REAR", frame_width: int = 1280, now: float = None) -> dict:
        if now is None:
            now = time.time()

        if track_id not in self.student_trackers:
            self.student_trackers[track_id] = 0.0

        # Single-Invigilator Exclusion (sticky lock)
        if self.active_invigilator_id is not None and track_id == self.active_invigilator_id:
            self.student_trackers[track_id] = 0.0
            self.student_reasons.pop(track_id, None)
            self.confirmed_malpractice_ids.discard(track_id)
            return {
                "track_id": track_id,
                "suspicion_level": 0.0,
                "is_malpractice": False,
                "is_invigilator": True,
                "reasons": []
            }

        # Hold confirmed Red state until explicitly cleared via /api/clear_warning
        if track_id in self.confirmed_malpractice_ids:
            return {
                "track_id": track_id,
                "suspicion_level": 1.0,
                "is_malpractice": True,
                "is_invigilator": False,
                "reasons": self.student_reasons.get(track_id, ["Malpractice"])
            }

        nose_conf = confidences[0]
        l_ear_conf, r_ear_conf = confidences[3], confidences[4]
        l_sh_conf, r_sh_conf = confidences[5], confidences[6]

        norm_x = ((box[0] + box[2]) / 2.0) / max(1, frame_width) if box is not None else 0.5
        is_center_zone = (0.20 <= norm_x <= 0.80)
        is_border_clipped = (box is not None) and (box[0] < 45 or box[2] > frame_width - 45)

        is_suspicious = False
        reasons = []

        # Frame-border & keypoint-quality guard
        if not is_border_clipped and l_sh_conf >= 0.50 and r_sh_conf >= 0.50:
            l_sh = keypoints[5]
            r_sh = keypoints[6]
            shoulder_width = np.linalg.norm(l_sh - r_sh) + 1e-6

            if shoulder_width >= 28.0:
                shoulder_mid_x = (l_sh[0] + r_sh[0]) / 2.0

                # 1. 180-Degree Backward Turn
                if nose_conf < 0.15 and l_ear_conf < 0.2 and r_ear_conf < 0.2:
                    is_suspicious = True
                    reasons.append("Facing Backwards (180 Degree Turn)")
                elif nose_conf > 0.45:
                    nose_x = keypoints[0][0]
                    current_offset = float((nose_x - shoulder_mid_x) / shoulder_width)

                    # Universal per-student baseline calibration (all seats)
                    b_state = self.student_baseline_offset.get(track_id)
                    if b_state is None:
                        self.student_baseline_offset[track_id] = {"baseline": current_offset, "frames": 1}
                    else:
                        if b_state["frames"] < 15:
                            n = b_state["frames"]
                            b_state["baseline"] = (b_state["baseline"] * n + current_offset) / (n + 1)
                            b_state["frames"] = n + 1
                        else:
                            if self.student_trackers[track_id] == 0.0:
                                b_state["baseline"] = 0.985 * b_state["baseline"] + 0.015 * current_offset

                            delta_offset = abs(current_offset - b_state["baseline"])
                            delta_thresh = 0.26 if is_center_zone else 0.34
                            if delta_offset > delta_thresh:
                                is_suspicious = True
                                reasons.append("Lateral Head Turn")

                # 3. Sustained Cross-Desk Arm Reach
                for wrist_idx, side in [(9, "Left"), (10, "Right")]:
                    if confidences[wrist_idx] > 0.55:
                        wrist_x = keypoints[wrist_idx][0]
                        if wrist_x < (min(l_sh[0], r_sh[0]) - 1.35 * shoulder_width) or \
                           wrist_x > (max(l_sh[0], r_sh[0]) + 1.35 * shoulder_width):
                            is_suspicious = True
                            reasons.append(f"{side} Arm Extension")

        prev_eval = self.student_last_eval_time.get(track_id)
        dt = max(0.0, min(0.5, now - prev_eval)) if prev_eval is not None else (1.0 / max(1, self.fps))
        self.student_last_eval_time[track_id] = now

        if is_suspicious:
            self.student_trackers[track_id] = min(self.trigger_sec, self.student_trackers[track_id] + dt)
            self.student_last_suspicious_time[track_id] = now
            if reasons:
                self.student_reasons[track_id] = reasons
        else:
            last_sus = self.student_last_suspicious_time.get(track_id, 0.0)
            if (now - last_sus) > self.FLICKER_GRACE_SEC:
                self.student_trackers[track_id] = max(0.0, self.student_trackers[track_id] - (self.DECAY_RATE * dt))
                if self.student_trackers[track_id] == 0.0:
                    self.student_reasons.pop(track_id, None)

        confirmed = self.student_trackers[track_id] >= self.trigger_sec
        if confirmed:
            self.confirmed_malpractice_ids.add(track_id)
        current_reasons = reasons if reasons else self.student_reasons.get(track_id, [])

        return {
            "track_id": track_id,
            "suspicion_level": min(1.0, self.student_trackers[track_id] / max(0.1, self.trigger_sec)),
            "is_malpractice": confirmed,
            "is_invigilator": False,
            "reasons": current_reasons
        }

class CameraPipeline:
    def __init__(self, cam_config, alert_queue, command_queue=None, status_queue=None):
        self.cam_id = cam_config['id']
        url_val = cam_config['url']
        if url_val.isdigit():
            self.url = int(url_val)
        else:
            self.url = url_val
        self.mode = cam_config['mode']
        self.roi = cam_config['roi']
        self.alert_queue = alert_queue
        self.command_queue = command_queue
        
        print(f"[{self.cam_id}] Initializing YOLO model for mode: {self.mode}...")
        # Load yolov8n-pose.pt for EXAM, EXAM_FRONT, EXAM_REAR, but lighter yolov8n.pt for SECURITY and ENERGY modes
        if self.mode in ("EXAM", "EXAM_FRONT", "EXAM_REAR"):
            self.model = YOLO('yolov8n-pose.pt')
        elif self.mode in ("SECURITY", "ENERGY", "CLASSROOM"):
            self.model = YOLO('yolov8n.pt')
        else:
            self.model = YOLO('yolov8n.pt')
            
        self.cap = cv2.VideoCapture(self.url)
        # Removed CAP_PROP_BUFFERSIZE to prevent camera reading bottlenecks
        
        # Determine natural FPS for analyzer
        fps_val = self.cap.get(cv2.CAP_PROP_FPS)
        if fps_val <= 0 or math.isnan(fps_val):
            fps_val = 25.0
        self.exam_analyzer = ExamMalpracticeAnalyzer(fps=int(fps_val), trigger_sec=1.8)
        
        # State tracking
        self.suspect_registry = {}
        self.head_turn_buffers = {}
        self.FRAME_THRESHOLD = 30 # Approx 1.5-2 seconds at 15fps
        
        # Playback and Recording State
        self.status_queue = status_queue
        self.is_file = isinstance(self.url, str) and not (self.url.startswith("http") or self.url.startswith("rtsp") or self.url.isdigit())
        self.paused = True if self.is_file else False
        self.is_paused = self.paused
        self.frame0_preview = None
        self.last_display_frame = None
        self.speed_factor = 1.0
        self.frame_buffer = collections.deque(maxlen=900) # 30 seconds at ~30 FPS
        self.is_capturing = False
        self.capture_frames_left = 0
        self.capture_writer = None
        self.capture_filename = ""
        self.loop_counter = 0

        self.cam_name = cam_config.get('name', f"Camera-{self.cam_id}")

        # Multithreading state
        import queue
        self.latest_detections = {"boxes": [], "occupancy": 0}
        self.current_frame = None
        self.inference_running = True
        self.internal_queue = queue.Queue()

        # Motion gating layer (Edge CPU optimization)
        self.motion_gator = MotionGator(min_area=800, heartbeat=25)
        self.cached_detections = {"boxes": [], "occupancy": 0}

        # Module 2: Restricted Campus Zone Sentinel state
        self.track_history = {}          # track_id -> list of foot points [(x,y), ...]
        self.track_inside_zones = {}     # track_id -> bool
        self.track_entry_times = {}      # track_id -> float timestamp
        self.track_loiter_flagged = {}   # track_id -> bool
        self.track_last_alert_time = {}  # track_id -> float timestamp

        # Module 3: Smart Hall & Auditorium Energy Wastage Sentinel state (Alert-Only)
        self.LIGHT_LOAD_WATTS = 80.0
        self.FAN_LOAD_WATTS = 75.0
        self.ELECTRICITY_RATE_INR_PER_KWH = 8.0
        self.prev_gray_frame = None
        self.empty_start_time = None
        self.empty_duration = 0.0
        self.last_energy_tick = None
        self.energy_status = "NORMAL"    # "NORMAL", "COUNTDOWN", "ENERGY_WASTAGE", "ALL_DEVICES_OFF"
        self.relay_cut_off = False
        self.lights_on = False
        self.fans_rotating = False
        self.current_illumination = 0.0
        self.active_watts = 0.0
        self.wasted_wh = 0.0
        self.wasted_kwh = 0.0
        self.total_energy_saved_kwh = 0.0
        self.appliance_status = "All OFF"
        self.wastage_alert_logged = False
        self.active_actions = []
        self.flash_state = False
        self.last_flash_time = time.time()

    def is_in_roi(self, box):
        if not self.roi:
            # In SECURITY mode, if no custom polygon ROI was defined, treat the entire camera feed as restricted zone
            if self.mode == "SECURITY":
                return True
            return False
        # Calculate bottom center of the bounding box (feet) and box center
        x1, y1, x2, y2 = box
        feet_point = ((x1 + x2) / 2.0, float(y2))
        center_point = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        
        # Check if point is inside polygon using cv2
        poly = np.array(self.roi, np.int32)
        if cv2.pointPolygonTest(poly, feet_point, False) >= 0:
            return True
        if cv2.pointPolygonTest(poly, center_point, False) >= 0:
            return True
        return False

    def _filter_false_alarm(self, box):
        """Filters out non-human artifacts (leaves, debris, wide shadows) based on area and human aspect ratio."""
        x1, y1, x2, y2 = box
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        area = w * h
        aspect_ratio = h / float(w)
        if area < 500 or area > 500000:
            return False
        if aspect_ratio < 0.6 or aspect_ratio > 5.5:
            return False
        return True

    def _compute_directional_entry(self, trajectory):
        """Checks if movement vector crosses from outside into the restricted polygon."""
        if not self.roi or len(trajectory) < 2:
            return False, (0, 0)
        poly = np.array(self.roi, np.int32)
        start_pt = trajectory[max(0, len(trajectory) - 5)]
        end_pt = trajectory[-1]
        dx = end_pt[0] - start_pt[0]
        dy = end_pt[1] - start_pt[1]
        disp = math.hypot(dx, dy)
        was_outside = cv2.pointPolygonTest(poly, (float(start_pt[0]), float(start_pt[1])), False) < 0
        now_inside = cv2.pointPolygonTest(poly, (float(end_pt[0]), float(end_pt[1])), False) >= 0
        return (was_outside and now_inside and disp >= 15), (int(dx), int(dy))

    def _calculate_illumination(self, frame: np.ndarray) -> float:
        """Calculates average frame luminance (Lux)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.current_illumination = float(np.mean(gray))
        return self.current_illumination

    def _detect_fan_rotation(self, frame: np.ndarray) -> bool:
        """Detects ceiling fan rotation in the top 35% ceiling ROI via frame difference."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        ceiling_h = int(h * 0.35)
        is_rotating = False
        if self.prev_gray_frame is not None and self.prev_gray_frame.shape == gray.shape:
            diff = cv2.absdiff(self.prev_gray_frame[:ceiling_h, :], gray[:ceiling_h, :])
            motion_ratio = float(np.mean(diff > 18))
            is_rotating = (motion_ratio > 0.005)
        self.prev_gray_frame = gray
        self.fans_rotating = is_rotating
        return is_rotating

    def process_classroom(self, frame):
        # Motion Gating Check (Edge CPU power saver)
        has_motion, _, _ = self.motion_gator.check_motion(frame)
        if not has_motion and self.cached_detections.get("boxes"):
            return self.cached_detections

        # BoT-SORT/ByteTrack for occlusion/overlap
        results = self.model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False, classes=[0], conf=0.25)[0]
        detections = {"boxes": [], "occupancy": len(results.boxes)}
        
        if results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            track_ids = results.boxes.id.cpu().numpy().astype(int)
            
            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = map(int, box)
                
                # Check ROI Intrusion
                if self.is_in_roi(box):
                    if track_id not in self.suspect_registry:
                        self.suspect_registry[track_id] = "ROI INTRUSION"
                        # Fire alert
                        alert = event_manager.log_event(self.cam_id, "ROI INTRUSION", f"Person {track_id} entered restricted zone.", frame)
                        self.alert_queue.put(alert)
                        
                color = (0, 0, 255) if track_id in self.suspect_registry else (0, 255, 0)
                detections["boxes"].append({
                    "coords": (x1, y1, x2, y2),
                    "color": color,
                    "text": f"ID:{track_id}"
                })
        self.cached_detections = detections
        return detections

    def process_security(self, frame):
        """
        Module 2: Restricted Campus Zone Sentinel.
        - High-precision ByteTrack ID tracking
        - False alarm filtering (leaf/debris rejection via area and aspect ratio)
        - Point-in-polygon directional entry vectors
        - Dwell time loitering escalation
        - Instant intruder detection & photo evidence logging with 5-second temporal debounce
        """
        has_motion, _, _ = self.motion_gator.check_motion(frame)
        if not has_motion and not self.cached_detections.get("any_intrusion") and self.cached_detections.get("boxes"):
            return self.cached_detections

        results = self.model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False, classes=[0], conf=0.25)[0]
        valid_boxes = []
        valid_track_ids = []
        if results.boxes is not None and len(results.boxes) > 0:
            raw_boxes = results.boxes.xyxy.cpu().numpy()
            if results.boxes.id is not None:
                raw_track_ids = results.boxes.id.cpu().numpy().astype(int)
            else:
                raw_track_ids = np.arange(1, len(raw_boxes) + 1)
            for box, tid in zip(raw_boxes, raw_track_ids):
                if self._filter_false_alarm(box):
                    valid_boxes.append(box)
                    valid_track_ids.append(tid)
                else:
                    x1, y1, x2, y2 = box
                    if (x2 - x1) * (y2 - y1) >= 800:
                        valid_boxes.append(box)
                        valid_track_ids.append(tid)

        detections = {"boxes": [], "occupancy": len(valid_boxes), "any_intrusion": False, "active_alerts": []}
        now = time.time()

        for box, track_id in zip(valid_boxes, valid_track_ids):
            x1, y1, x2, y2 = map(int, box)
            foot_pt = (int((x1 + x2) / 2), y2)

            if track_id not in self.track_history:
                self.track_history[track_id] = []
            self.track_history[track_id].append(foot_pt)
            if len(self.track_history[track_id]) > 15:
                self.track_history[track_id].pop(0)

            inside = self.is_in_roi(box)
            if inside:
                # Explicitly set any_intrusion flag
                detections["any_intrusion"] = True
                alert_tag = f"ID:{track_id} INTRUSION"
                detections["active_alerts"].append(alert_tag)

                # Check directional entry
                is_dir, vec = self._compute_directional_entry(self.track_history[track_id])
                event_type = "DIRECTIONAL_ENTRY" if is_dir else "INTRUSION"
                detail = f"Vector ({vec[0]},{vec[1]}) into Restricted Zone" if is_dir else f"Intruder ID:{track_id} detected in Restricted Zone"

                # Check dwell time for loitering escalation
                if track_id not in self.track_entry_times:
                    self.track_entry_times[track_id] = now
                dwell = now - self.track_entry_times[track_id]
                if dwell > 3.0:
                    event_type = "LOITERING"
                    detail = f"Loitering in Restricted Zone for {dwell:.1f}s"

                # Temporal debounce: only trigger alert & clip export once every 5 seconds per track ID
                last_alert = self.track_last_alert_time.get(track_id, 0.0)
                if now - last_alert >= 5.0:
                    self.track_last_alert_time[track_id] = now
                    self.internal_queue.put({
                        "action": "export_security_clip",
                        "event_type": event_type,
                        "track_id": track_id,
                        "zone_name": self.cam_name,
                        "detail": detail,
                        "frame": frame.copy(),
                        "bbox": (x1, y1, x2, y2),
                        "severity": "HIGH" if event_type != "LOITERING" else "MEDIUM"
                    })

                color = (0, 0, 255) # Red (0, 0, 255) for intruder bounding box
                label = f"ID:{track_id} [INTRUDER]"
            else:
                if track_id in self.track_entry_times:
                    del self.track_entry_times[track_id]
                color = (0, 255, 0) # Green for clear
                label = f"ID:{track_id}"

            detections["boxes"].append({
                "coords": (x1, y1, x2, y2),
                "color": color,
                "text": label
            })

        detections["intrusion_count"] = sum(1 for b in detections["boxes"] if "[INTRUDER]" in b.get("text", ""))
        if detections["intrusion_count"] > 0:
            detections["any_intrusion"] = True
        self.cached_detections = detections
        return detections

    def process_energy(self, frame):
        """
        Module 3: Smart Hall & Auditorium Energy Wastage Sentinel (Alert-Only).
        - Real-time Lux illumination monitoring
        - Upper 35% ceiling fan motion difference
        - 5-second Zero-Occupancy grace timer
        - Continuous Wh / kWh energy wastage tracking without physical hardware relays
        """
        illumination = self._calculate_illumination(frame)
        self.lights_on = (illumination >= 65.0)
        self.fans_rotating = self._detect_fan_rotation(frame)

        has_motion, _, _ = self.motion_gator.check_motion(frame)

        if has_motion or not self.cached_detections.get("boxes"):
            results = self.model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False, classes=[0], conf=0.25)[0]
            boxes = []
            if results.boxes.id is not None:
                raw_boxes = results.boxes.xyxy.cpu().numpy()
                raw_track_ids = results.boxes.id.cpu().numpy().astype(int)
                for box, track_id in zip(raw_boxes, raw_track_ids):
                    if self._filter_false_alarm(box):
                        x1, y1, x2, y2 = map(int, box)
                        boxes.append({
                            "coords": (x1, y1, x2, y2),
                            "color": (0, 255, 0),
                            "text": f"ID:{track_id}"
                        })
            self.cached_detections = {"boxes": boxes, "occupancy": len(boxes)}

        detections = dict(self.cached_detections)
        occupancy = detections.get("occupancy", 0)
        now = time.time()
        dt = max(0.0, min(1.0, now - self.last_energy_tick)) if self.last_energy_tick is not None else 0.0
        self.last_energy_tick = now

        if self.lights_on and self.fans_rotating:
            appliance_status = "Lights & Fan ON"
        elif self.lights_on:
            appliance_status = "Lights ON"
        elif self.fans_rotating:
            appliance_status = "Ceiling Fan ON"
        else:
            appliance_status = "All OFF"
        self.appliance_status = appliance_status

        active_watts = (self.LIGHT_LOAD_WATTS if self.lights_on else 0.0) + (self.FAN_LOAD_WATTS if self.fans_rotating else 0.0)
        self.active_watts = active_watts

        if occupancy > 0:
            self.empty_start_time = None
            self.empty_duration = 0.0
            self.energy_status = "NORMAL"
            self.relay_cut_off = False
            self.wastage_alert_logged = False
            self.active_actions = []
        else:
            if active_watts > 0:
                if self.empty_start_time is None:
                    self.empty_start_time = now
                self.empty_duration = now - self.empty_start_time
                self.active_actions = [f"Switch OFF {appliance_status}"]

                if self.empty_duration >= 5.0:
                    self.energy_status = "ENERGY_WASTAGE"
                    self.relay_cut_off = False
                    self.wasted_wh += active_watts * (dt / 3600.0)
                    self.wasted_kwh = self.wasted_wh / 1000.0
                    self.total_energy_saved_kwh = self.wasted_kwh

                    if not self.wastage_alert_logged:
                        self.wastage_alert_logged = True
                        detail_msg = f"No occupants detected for {self.empty_duration:.1f}s - {appliance_status} left ON ({int(active_watts)}W wasted)"
                        self.internal_queue.put({
                            "action": "export_energy_clip",
                            "room_name": self.cam_name,
                            "illumination": round(illumination, 1),
                            "empty_duration": round(self.empty_duration, 1),
                            "kwh_saved": round(self.wasted_kwh, 6),
                            "detail": detail_msg,
                            "frame": frame.copy()
                        })
                else:
                    self.energy_status = "COUNTDOWN"
            else:
                self.energy_status = "ALL_DEVICES_OFF"
                self.empty_start_time = None
                self.empty_duration = 0.0
                self.wastage_alert_logged = False
                self.active_actions = []

        countdown_rem = 0.0
        if self.empty_start_time is not None and self.energy_status == "COUNTDOWN":
            countdown_rem = max(0.0, round(5.0 - self.empty_duration, 1))

        detections["occupancy"] = occupancy
        detections["countdown"] = countdown_rem
        detections["empty_duration"] = round(self.empty_duration, 1)
        detections["lux_level"] = self.current_illumination
        detections["fans_active"] = self.fans_rotating
        detections["lights_on"] = self.lights_on
        detections["relay_cut_off"] = False
        detections["energy_status"] = self.energy_status
        detections["active_watts"] = active_watts if self.energy_status == "ENERGY_WASTAGE" else 0.0
        detections["wasted_wh"] = round(self.wasted_wh, 2)
        detections["wasted_kwh"] = round(self.wasted_kwh, 4)
        detections["kwh_saved"] = round(self.wasted_kwh, 4)
        detections["appliance_status"] = appliance_status
        detections["active_actions"] = self.active_actions
        return detections

    @staticmethod
    def _format_short_reasons(reasons_list, fallback="MALPRACTICE"):
        short_map = {
            "Lateral Head Turn": "HEAD TURN",
            "Facing Backwards (180 Degree Turn)": "180 TURN",
            "Sustained Head Yaw": "HEAD YAW",
            "Left Arm Extension": "ARM REACH",
            "Right Arm Extension": "ARM REACH",
        }
        tags = []
        for r in (reasons_list or []):
            t = short_map.get(r, r.upper()[:14])
            if t not in tags:
                tags.append(t)
            if len(tags) >= 2:
                break
        return " / ".join(tags) if tags else fallback

    def process_exam(self, frame):
        results = self.model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False, classes=[0], conf=0.15, imgsz=736)[0]
        detections = {"boxes": [], "occupancy": len(results.boxes), "active_alerts": [], "invigilator_badge": None}
        new_incidents = []
        
        # Determine camera angle based on pipeline mode
        camera_angle = "FRONT" if self.mode == "EXAM_FRONT" else "REAR"
        
        if results.boxes.id is not None and results.keypoints is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            track_ids = results.boxes.id.cpu().numpy().astype(int)
            keypoints_xy = results.keypoints.xy.cpu().numpy()
            confidences = results.keypoints.conf.cpu().numpy() if results.keypoints.conf is not None else results.keypoints.data.cpu().numpy()[:, :, 2]

            # Update Perspective-Aware Single-Invigilator Roaming Tracker once per frame
            self.exam_analyzer.update_invigilator_tracker(list(zip(track_ids, boxes, confidences)))
            
            for box, track_id, kpt, conf in zip(boxes, track_ids, keypoints_xy, confidences):
                x1, y1, x2, y2 = map(int, box)
                
                # Analyze student pose using ExamMalpracticeAnalyzer with camera angle & frame width
                analysis = self.exam_analyzer.analyze_student(
                    track_id, kpt, conf, box=(x1, y1, x2, y2), camera_angle=camera_angle, frame_width=frame.shape[1]
                )
                
                if analysis.get("is_invigilator"):
                    # Invigilator: Ignore for malpractice, clear any prior flag, and optionally show minimal cyan badge
                    if track_id in self.suspect_registry:
                        del self.suspect_registry[track_id]
                    if self.exam_analyzer.SHOW_INVIGILATOR_BADGE:
                        detections["invigilator_badge"] = {
                            "coords": (x1, y1, x2, y2),
                            "text": "INVIGILATOR"
                        }
                elif analysis["is_malpractice"] or track_id in self.suspect_registry:
                    color = (0, 0, 255) # Red (0, 0, 255): Confirmed Malpractice
                    reasons_list = analysis.get("reasons", [])
                    reasons_str = ", ".join(reasons_list) if reasons_list else self.suspect_registry.get(track_id, "Malpractice")
                    short_tag = self._format_short_reasons(reasons_list, fallback="MALPRACTICE")
                    label = f"ID:{track_id} | {short_tag}"
                    
                    if track_id not in self.suspect_registry:
                        self.suspect_registry[track_id] = reasons_str
                        new_incidents.append({
                            "track_id": track_id,
                            "description": f"Student {track_id}: {reasons_str}"
                        })
                    detections["active_alerts"].append(f"ID:{track_id} MALPRACTICE")
                    detections["boxes"].append({
                        "coords": (x1, y1, x2, y2),
                        "color": color,
                        "text": label
                    })
                elif analysis["suspicion_level"] >= 0.35:
                    color = (0, 255, 255) # Yellow (0, 255, 255): Suspicion Building
                    suspicion_pct = int(analysis["suspicion_level"] * 100)
                    reasons_list = analysis.get("reasons", [])
                    short_tag = self._format_short_reasons(reasons_list, fallback="SUSPICION")
                    label = f"ID:{track_id} ({suspicion_pct}%) | {short_tag}"
                    detections["active_alerts"].append(f"ID:{track_id} SUSPICION")
                    detections["boxes"].append({
                        "coords": (x1, y1, x2, y2),
                        "color": color,
                        "text": label
                    })
                else:
                    # Normal/innocent student: do not draw bounding box, skeleton, or label
                    pass
                
        # Draw visual telemetry ONLY for Red (CONFIRMED) or Yellow (SUSPICION)
        for b in detections["boxes"]:
            bx1, by1, bx2, by2 = b["coords"]
            bcolor = b["color"]
            btext = b["text"]
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), bcolor, 2)
            (tw, th), _ = cv2.getTextSize(btext, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
            ty1 = max(0, by1 - th - 6)
            cv2.rectangle(frame, (bx1, ty1), (bx1 + tw + 8, max(by1, ty1 + th + 6)), bcolor, -1)
            text_color = (255, 255, 255) if bcolor == (0, 0, 255) else (10, 14, 22)
            cv2.putText(frame, btext, (bx1 + 4, max(12, by1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, text_color, 1, cv2.LINE_AA)
            # 17 skeleton keypoints rendering omitted to keep exam feed clutter-free

        # Draw minimal low-profile cyan pill above active invigilator (no bounding box)
        inv_badge = detections.get("invigilator_badge")
        if inv_badge:
            ix1, iy1, ix2, _ = inv_badge["coords"]
            itext = inv_badge["text"]
            (tw, th), _ = cv2.getTextSize(itext, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
            cx = max(5, (ix1 + ix2) // 2 - (tw + 8) // 2)
            cy2 = max(th + 6, iy1 - 4)
            cy1 = max(0, cy2 - th - 6)
            cv2.rectangle(frame, (cx, cy1), (cx + tw + 8, cy2), (255, 220, 0), -1)
            cv2.putText(frame, itext, (cx + 4, cy2 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (10, 14, 22), 1, cv2.LINE_AA)
        
        # Append annotated frame (with burned visual telemetry) to rolling ring buffer for evidence clips
        self.frame_buffer.append(frame.copy())
        
        # Signal output thread for any new incidents with high-res annotated frame
        for inc in new_incidents:
            self.internal_queue.put({
                "action": "auto_capture_30s",
                "track_id": inc["track_id"],
                "description": inc["description"],
                "frame": frame.copy()
            })
                
        return detections

    def inference_loop(self):
        """Runs AI tracking entirely in the background"""
        while self.inference_running:
            if self.current_frame is None or self.paused:
                time.sleep(0.01)
                continue
                
            frame = self.current_frame.copy()
            if self.mode in ("EXAM", "EXAM_FRONT", "EXAM_REAR"):
                detections = self.process_exam(frame)
            elif self.mode == "SECURITY":
                detections = self.process_security(frame)
            elif self.mode == "ENERGY":
                detections = self.process_energy(frame)
            else:
                detections = self.process_classroom(frame)
                
            self.latest_detections = detections
            # Slight yield to avoid 100% core pinning constantly
            time.sleep(0.001)

    def stop_and_finalize_capture(self, current_frame=None):
        """Safely flushes and closes any active manual capture VideoWriter, writing the MP4 moov atom."""
        if self.is_capturing or self.capture_writer is not None:
            self.is_capturing = False
            writer = self.capture_writer
            self.capture_writer = None
            if writer:
                try:
                    writer.release()
                except Exception as e:
                    print("[CampusSentinel] Error releasing capture writer:", e)
            if self.capture_filename:
                db_vid_path = self.capture_filename.replace('\\', '/')
                thumb = current_frame if current_frame is not None else self.current_frame
                alert = event_manager.log_event(
                    self.cam_id, 
                    "VIDEO_CAPTURE", 
                    f"Saved manual clip to {db_vid_path}", 
                    frame=thumb, 
                    video_path=db_vid_path
                )
                if hasattr(self, 'alert_queue') and self.alert_queue:
                    try:
                        self.alert_queue.put(alert)
                    except:
                        pass
                print(f"[CampusSentinel] Finalized manual recording: {db_vid_path}")
                self.capture_filename = ""

    def run(self, frame_queue):
        """Runs continuously in a separate process, outputs annotated frames to a queue for the UI."""
        import threading
        
        # Calculate natural FPS for throttling
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or math.isnan(fps): fps = 30.0
        frame_time = 1.0 / fps
        is_file = self.is_file

        # For local video files, start paused on Frame 0 and push a crisp static preview
        if is_file and self.paused and self.cap.isOpened():
            ret0, frame0 = self.cap.read()
            if ret0:
                frame0 = cv2.resize(frame0, (1280, 720))
                self.frame0_preview = frame0.copy()
                self.last_display_frame = self.frame0_preview
                if not frame_queue.full():
                    frame_queue.put(self.frame0_preview)
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # Start AI inference thread
        t = threading.Thread(target=self.inference_loop)
        t.daemon = True
        t.start()
        
        while self.cap.isOpened() and not getattr(self.command_queue, 'shutdown_flag', False):
            start_t = time.time()
            
            if self.command_queue and not self.command_queue.empty():
                try:
                    cmd = self.command_queue.get_nowait()
                    action = cmd.get("action")
                    if action == "clear":
                        tid = cmd.get("track_id")
                        if tid in self.suspect_registry:
                            del self.suspect_registry[tid]
                        if tid in self.head_turn_buffers:
                            self.head_turn_buffers[tid] = 0
                        if hasattr(self, 'exam_analyzer'):
                            if tid in self.exam_analyzer.student_trackers:
                                self.exam_analyzer.student_trackers[tid] = 0.0
                            if hasattr(self.exam_analyzer, 'student_reasons') and tid in self.exam_analyzer.student_reasons:
                                del self.exam_analyzer.student_reasons[tid]
                            if hasattr(self.exam_analyzer, 'confirmed_malpractice_ids'):
                                self.exam_analyzer.confirmed_malpractice_ids.discard(tid)
                    elif action == "pause":
                        self.paused = True
                        self.is_paused = True
                        if self.is_capturing:
                            self.stop_and_finalize_capture(current_frame=self.last_display_frame)
                    elif action == "play":
                        self.paused = False
                        self.is_paused = False
                    elif action == "seek":
                        if isinstance(self.url, str) and not self.url.isdigit():
                            self.cap.set(cv2.CAP_PROP_POS_FRAMES, cmd.get("value"))
                            if self.paused:
                                ret_s, frame_s = self.cap.read()
                                if ret_s:
                                    frame_s = cv2.resize(frame_s, (1280, 720))
                                    self.last_display_frame = frame_s
                                    if frame_queue.full():
                                        try:
                                            frame_queue.get_nowait()
                                        except:
                                            pass
                                    frame_queue.put(frame_s)
                    elif action == "speed":
                        self.speed_factor = cmd.get("value")
                    elif action == "capture":
                        if self.is_capturing:
                            # User clicked again: stop recording early and finalize immediately
                            self.stop_and_finalize_capture(current_frame=self.current_frame)
                        else:
                            self.is_capturing = True
                            w_fps = self.cap.get(cv2.CAP_PROP_FPS)
                            if w_fps <= 0 or math.isnan(w_fps): w_fps = 30.0
                            
                            ts = int(time.time())
                            clip_mp4 = f"storage/clips/clip_{self.cam_id}_{ts}.mp4"
                            clip_webm = f"storage/clips/clip_{self.cam_id}_{ts}.webm"
                            os.makedirs("storage/clips", exist_ok=True)
                            
                            fourcc = cv2.VideoWriter_fourcc(*'avc1')
                            self.capture_writer = cv2.VideoWriter(clip_mp4, fourcc, w_fps, (1280, 720))
                            self.capture_filename = clip_mp4
                            if not self.capture_writer.isOpened():
                                fourcc = cv2.VideoWriter_fourcc(*'vp09')
                                self.capture_writer = cv2.VideoWriter(clip_webm, fourcc, w_fps, (1280, 720))
                                self.capture_filename = clip_webm
                                
                            self.capture_filename = self.capture_filename.replace('\\', '/')
                            
                            # Prepend recent buffer history (up to 300 frames ~15s to keep write instant without stutter)
                            buf = list(self.frame_buffer)
                            recent_buf = buf[-300:] if len(buf) > 300 else buf
                            for b_frame in recent_buf:
                                self.capture_writer.write(b_frame)
                                
                            # 2 minutes = 120 seconds * w_fps (e.g. 2400 frames at 20fps)
                            total_target = int(120 * w_fps)
                            remaining = max(total_target - len(recent_buf), int(30 * w_fps))
                            self.capture_frames_left = remaining
                            self.capture_total_frames = remaining
                            print(f"[CampusSentinel] Started manual recording: {self.capture_filename} ({remaining} frames remaining)")
                    elif action == "stop_capture":
                        self.stop_and_finalize_capture(current_frame=self.current_frame)
                    elif action == "shutdown":
                        break
                except Exception as e:
                    print(e)
                    
            if hasattr(self, 'internal_queue') and not self.internal_queue.empty():
                try:
                    cmd = self.internal_queue.get_nowait()
                    act = cmd.get("action")
                    if act in ("auto_capture_30s", "auto_capture_15s", "export_security_clip", "export_energy_clip"):
                        # Snapshot whatever is currently in frame_buffer (no 30s minimum; up to 900 frames)
                        clip_frames = list(self.frame_buffer)[-900:]
                        if not clip_frames and cmd.get("frame") is not None:
                            clip_frames = [cmd["frame"]]

                        w_fps = self.cap.get(cv2.CAP_PROP_FPS)
                        if w_fps <= 0 or math.isnan(w_fps):
                            w_fps = 25.0

                        def write_event_clip(frames, command_data, target_fps):
                            ts = int(time.time() * 1000)
                            c_act = command_data.get("action")
                            tid = command_data.get("track_id", "room")
                            base_no_ext = f"storage/clips/auto_{self.cam_id}_{tid}_{ts}"
                            db_vid_path = write_browser_playable_clip(frames, base_no_ext, fps=target_fps)

                            alert = None
                            if c_act in ("auto_capture_30s", "auto_capture_15s"):
                                alert = event_manager.log_event(
                                    self.cam_id,
                                    "MALPRACTICE",
                                    command_data["description"],
                                    frame=command_data["frame"],
                                    video_path=db_vid_path
                                )
                            elif c_act == "export_security_clip":
                                alert = event_manager.log_security_event(
                                    cam_id=self.cam_id,
                                    event_type=command_data["event_type"],
                                    track_id=command_data["track_id"],
                                    zone_id="Zone-1",
                                    zone_name=command_data["zone_name"],
                                    detail=command_data["detail"],
                                    frame=command_data["frame"],
                                    bbox=command_data["bbox"],
                                    severity=command_data["severity"],
                                    video_path=db_vid_path
                                )
                            elif c_act == "export_energy_clip":
                                alert = event_manager.log_energy_event(
                                    cam_id=self.cam_id,
                                    room_name=command_data["room_name"],
                                    status="ENERGY_WASTAGE_ALERT",
                                    occupancy=0,
                                    illumination=command_data["illumination"],
                                    empty_duration=command_data["empty_duration"],
                                    kwh_saved=command_data["kwh_saved"],
                                    relay_triggered=False,
                                    detail=command_data["detail"],
                                    frame=command_data["frame"],
                                    video_path=db_vid_path
                                )

                            if alert and self.alert_queue is not None:
                                try:
                                    self.alert_queue.put(alert)
                                except Exception as qe:
                                    print("[CampusSentinel] Alert queue put error:", qe)

                        t2 = threading.Thread(target=write_event_clip, args=(clip_frames, cmd, w_fps))
                        t2.daemon = True
                        t2.start()
                except Exception as e:
                    print("Internal queue error:", e)

            if self.status_queue:
                self.loop_counter += 1
                if self.loop_counter % 5 == 0: # Update every 5 loops
                    frame_idx = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
                    total_frames = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    w_fps = self.cap.get(cv2.CAP_PROP_FPS)
                    if w_fps <= 0 or math.isnan(w_fps): w_fps = 20.0
                    try:
                        while not self.status_queue.empty():
                            self.status_queue.get_nowait()
                        self.status_queue.put({
                            "frame": frame_idx, 
                            "total": total_frames, 
                            "paused": self.paused, 
                            "speed": self.speed_factor,
                            "is_capturing": self.is_capturing,
                            "capture_left": max(0, self.capture_frames_left),
                            "capture_total": getattr(self, 'capture_total_frames', 2400),
                            "fps": int(w_fps),
                            # Extended Telemetry for Phase 3/4
                            "occupancy": self.latest_detections.get("occupancy", 0),
                            "countdown": self.latest_detections.get("countdown", 0.0),
                            "empty_duration": self.latest_detections.get("empty_duration", 0.0),
                            "intrusion_count": self.latest_detections.get("intrusion_count", 0),
                            "any_intrusion": self.latest_detections.get("any_intrusion", False),
                            "lux_level": self.latest_detections.get("lux_level", 0.0),
                            "fans_active": self.latest_detections.get("fans_active", False),
                            "lights_on": self.latest_detections.get("lights_on", False),
                            "relay_cut_off": self.latest_detections.get("relay_cut_off", False),
                            "active_watts": self.latest_detections.get("active_watts", 0.0),
                            "wasted_wh": self.latest_detections.get("wasted_wh", 0.0),
                            "wasted_kwh": self.latest_detections.get("wasted_kwh", 0.0),
                            "kwh_saved": self.latest_detections.get("kwh_saved", 0.0),
                            "appliance_status": self.latest_detections.get("appliance_status", "All OFF"),
                            "energy_status": self.latest_detections.get("energy_status", "NORMAL"),
                            "active_alerts": self.latest_detections.get("active_alerts", [])
                        })
                    except: pass
            
            if self.paused:
                if self.last_display_frame is not None and frame_queue.empty():
                    try:
                        frame_queue.put_nowait(self.last_display_frame)
                    except:
                        pass
                time.sleep(0.05)
                continue

            if self.speed_factor > 1.0:
                skip = int(self.speed_factor) - 1
                for _ in range(skip):
                    self.cap.grab()

            ret, frame = self.cap.read()
            if not ret:
                # Flush any active manual recording on EOF before looping back
                if self.is_capturing:
                    self.stop_and_finalize_capture(current_frame=self.last_display_frame)
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
                
            # Resize for performance and UI fitting
            frame = cv2.resize(frame, (1280, 720))
            self.current_frame = frame.copy()

            # Toggle alert flashing banner
            if time.time() - self.last_flash_time > 0.4:
                self.flash_state = not self.flash_state
                self.last_flash_time = time.time()
            
            # ---------------------------------------------
            # DRAW LATEST DETECTIONS (Zero Latency)
            # ---------------------------------------------
            dets = self.latest_detections
            
            # 1. Draw ROI (CLASSROOM and SECURITY modes)
            if self.roi and self.mode in ("CLASSROOM", "SECURITY"):
                poly = np.array(self.roi, np.int32)
                poly_color = (0, 0, 255) if self.mode == "SECURITY" else (255, 0, 0)
                cv2.polylines(frame, [poly], True, poly_color, 2)
                if self.mode == "SECURITY":
                    overlay = frame.copy()
                    cv2.fillPoly(overlay, [poly], (0, 0, 255))
                    cv2.addWeighted(overlay, 0.20, frame, 0.80, 0, frame)
                    rx, ry = self.roi[0]
                    cv2.rectangle(frame, (rx, max(0, ry - 22)), (rx + 230, ry), (10, 10, 10), -1)
                    cv2.putText(frame, "[RESTRICTED PERIMETER]", (rx + 5, max(ry - 6, 16)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

            # 2. Draw Trajectory Trails & Top Alert Banner (SECURITY mode)
            if self.mode == "SECURITY":
                for tid, pts in list(self.track_history.items()):
                    if len(pts) > 1:
                        for i in range(1, len(pts)):
                            cv2.line(frame, pts[i - 1], pts[i], (255, 200, 0), 1)

                if dets.get("any_intrusion"):
                    alert_col = (0, 0, 255) if self.flash_state else (0, 50, 180)
                    cv2.rectangle(frame, (20, 15), (420, 55), alert_col, -1)
                    cv2.putText(frame, "RESTRICTED ZONE INTRUSION!", (30, 42),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            # 3. Draw Telemetry HUD & Status Card (ENERGY mode)
            if self.mode == "ENERGY":
                hud_w, hud_h = 370, 132
                h, w = frame.shape[:2]
                x1, y1 = w - hud_w - 15, 55
                x2, y2 = w - 15, y1 + hud_h
                hud_bg = frame.copy()
                cv2.rectangle(hud_bg, (x1, y1), (x2, y2), (20, 20, 20), -1)
                cv2.addWeighted(hud_bg, 0.80, frame, 0.20, 0, frame)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 70, 70), 1)

                occ_count = dets.get("occupancy", 0)
                occ_str = "OCCUPIED" if occ_count > 0 else "EMPTY"
                occ_color = (0, 255, 0) if occ_count > 0 else (0, 140, 255)
                cv2.putText(frame, f"Occupancy: {occ_count} [{occ_str}]", (x1 + 10, y1 + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, occ_color, 2, cv2.LINE_AA)

                lights_on = dets.get("lights_on", False)
                illum = dets.get("lux_level", 0.0)
                light_str = f"Lights: ON ({illum:.0f} Lux)" if lights_on else "Lights: OFF"
                light_col = (0, 215, 255) if lights_on else (180, 180, 180)
                cv2.putText(frame, light_str, (x1 + 10, y1 + 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.44, light_col, 1, cv2.LINE_AA)

                fans_active = dets.get("fans_active", False)
                fan_str = "Ceiling Fan: ROTATING" if fans_active else "Ceiling Fan: OFF"
                fan_col = (0, 165, 255) if fans_active else (180, 180, 180)
                cv2.putText(frame, fan_str, (x1 + 10, y1 + 68),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.44, fan_col, 1, cv2.LINE_AA)

                en_status = dets.get("energy_status", "NORMAL")
                active_watts = dets.get("active_watts", 0.0)
                load_txt = f"Active Load: {int(active_watts)} W" if (en_status == "ENERGY_WASTAGE" and active_watts > 0) else "Active Load: Normal"
                load_col = (0, 100, 255) if (en_status == "ENERGY_WASTAGE" and active_watts > 0) else (100, 255, 100)
                cv2.putText(frame, load_txt, (x1 + 10, y1 + 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.43, load_col, 1, cv2.LINE_AA)

                wasted_wh = dets.get("wasted_wh", 0.0)
                wasted_kwh = dets.get("wasted_kwh", dets.get("kwh_saved", 0.0))
                cv2.putText(frame, f"Energy Wasted: {wasted_wh:.2f} Wh ({wasted_kwh:.4f} kWh)", (x1 + 10, y1 + 114),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

                empty_dur = dets.get("empty_duration", 0.0)
                if occ_count == 0 and en_status == "ENERGY_WASTAGE" and empty_dur >= 5.0:
                    banner_h = 65
                    by1 = h - banner_h - 20
                    by2 = h - 20
                    bx1 = 15
                    bx2 = w - 15

                    alert_banner = frame.copy()
                    cv2.rectangle(alert_banner, (bx1, by1), (bx2, by2), (0, 0, 160), -1)
                    cv2.addWeighted(alert_banner, 0.85, frame, 0.15, 0, frame)
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 69, 255), 2)

                    app_status = dets.get("appliance_status", "Lights & Fan ON")
                    hdr_txt = f"ENERGY WASTAGE ALERT: NO OCCUPANTS - {app_status.upper()} LEFT ON!"
                    cv2.putText(frame, hdr_txt, (bx1 + 12, by1 + 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2, cv2.LINE_AA)

                    sub_txt = f"Action Required: Switch OFF {app_status} | Active Waste: {int(active_watts)}W | Wasted: {wasted_wh:.2f} Wh"
                    cv2.putText(frame, sub_txt, (bx1 + 12, by1 + 48),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                
            # 4. Draw Person Bounding Boxes
            for b in dets.get("boxes", []):
                x1, y1, x2, y2 = b["coords"]
                color = b["color"]
                text = b["text"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
                ty1 = max(0, y1 - th - 6)
                cv2.rectangle(frame, (x1, ty1), (x1 + tw + 8, max(y1, ty1 + th + 6)), color, -1)
                text_color = (10, 14, 22) if color in ((0, 255, 255), (0, 255, 0)) else (255, 255, 255)
                cv2.putText(frame, text, (x1 + 4, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, text_color, 1, cv2.LINE_AA)

            inv_badge = dets.get("invigilator_badge")
            if inv_badge:
                ix1, iy1, ix2, _ = inv_badge["coords"]
                itext = inv_badge["text"]
                (tw, th), _ = cv2.getTextSize(itext, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
                cx = max(5, (ix1 + ix2) // 2 - (tw + 8) // 2)
                cy2 = max(th + 6, iy1 - 4)
                cy1 = max(0, cy2 - th - 6)
                cv2.rectangle(frame, (cx, cy1), (cx + tw + 8, cy2), (255, 220, 0), -1)
                cv2.putText(frame, itext, (cx + 4, cy2 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (10, 14, 22), 1, cv2.LINE_AA)

            self.last_display_frame = frame.copy()

            if self.mode not in ("EXAM", "EXAM_FRONT", "EXAM_REAR"):
                # For non-exam modes, append annotated frame here
                self.frame_buffer.append(frame.copy())
            
            if self.is_capturing:
                if self.capture_writer:
                    self.capture_writer.write(frame)
                self.capture_frames_left -= 1
                if self.capture_frames_left <= 0:
                    self.stop_and_finalize_capture(current_frame=frame)
                
            # Keep the queue small so it doesn't build up latency
            if frame_queue.full():
                try:
                    frame_queue.get_nowait() # Drop oldest frame
                except:
                    pass
            frame_queue.put(frame)
            
            # Regulate playback speed for local video files so they play at correct FPS
            if is_file:
                elapsed = time.time() - start_t
                sleep_time = (frame_time / self.speed_factor) - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
            
        self.stop_and_finalize_capture()
        self.inference_running = False
        if hasattr(self, 'cap') and self.cap:
            self.cap.release()

def run_camera_process(cam_config, frame_queue, alert_queue, command_queue=None, status_queue=None):
    pipeline = CameraPipeline(cam_config, alert_queue, command_queue, status_queue)
    pipeline.run(frame_queue)
