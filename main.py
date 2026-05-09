#!/usr/bin/env python3
"""
Driver Drowsiness Detector
Uses MediaPipe FaceLandmarker (Tasks API) + Eye Aspect Ratio (EAR).
Compatible with mediapipe >= 0.10.x on PC and Raspberry Pi.

First run downloads face_landmarker.task (~5 MB) to the script directory.

Usage:
    python drowsiness_detector.py
    python drowsiness_detector.py --camera 1
    python drowsiness_detector.py --ear 0.20
    python drowsiness_detector.py --no-sound
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import argparse
import sys
import threading
import os
import urllib.request

from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# ─── Configuration ────────────────────────────────────────────────────────────

EAR_THRESHOLD     = 0.22
EAR_CONSEC_FRAMES = 20
EAR_SMOOTH_ALPHA  = 0.25

MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

COLOR_OK    = (0, 210, 80)
COLOR_WARN  = (0, 200, 255)
COLOR_ALARM = (40, 40, 220)
COLOR_WHITE = (240, 240, 240)
COLOR_DIM   = (110, 110, 120)

# ─── Model Download ───────────────────────────────────────────────────────────

def ensure_model():
    if os.path.exists(MODEL_FILE):
        return MODEL_FILE
    print(f"[INFO] Downloading face landmark model (~5 MB)...")
    print(f"       {MODEL_URL}")
    try:
        def reporthook(count, block_size, total_size):
            pct = min(count * block_size * 100 // total_size, 100)
            print(f"\r       {pct}%", end="", flush=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE, reporthook)
        print()
        print(f"[OK]   Saved to {MODEL_FILE}")
    except Exception as e:
        print(f"\n[ERROR] Download failed: {e}")
        print("        Download manually:")
        print(f"        {MODEL_URL}")
        print(f"        Save as: {MODEL_FILE}")
        sys.exit(1)
    return MODEL_FILE


# ─── EAR ─────────────────────────────────────────────────────────────────────

def eye_aspect_ratio(landmarks, eye_indices, img_w, img_h):
    pts = np.array([
        [landmarks[i].x * img_w, landmarks[i].y * img_h]
        for i in eye_indices
    ], dtype=np.float32)
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return (A + B) / (2.0 * C) if C > 1e-6 else 0.0


def get_eye_contour(landmarks, eye_indices, img_w, img_h):
    return np.array([
        [int(landmarks[i].x * img_w), int(landmarks[i].y * img_h)]
        for i in eye_indices
    ], dtype=np.int32)


# ─── Alarm ───────────────────────────────────────────────────────────────────

def beep_alarm(stop_event):
    try:
        import pygame
        pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
        t = np.linspace(0, 0.3, int(44100 * 0.3), endpoint=False)
        wave = (np.sin(2 * np.pi * 880 * t) * 32767).astype(np.int16)
        stereo = np.column_stack([wave, wave])
        sound = pygame.sndarray.make_sound(stereo)
        while not stop_event.is_set():
            sound.play()
            time.sleep(0.4)
        pygame.mixer.quit()
    except Exception:
        while not stop_event.is_set():
            sys.stdout.write('\a')
            sys.stdout.flush()
            time.sleep(0.5)


# ─── HUD ─────────────────────────────────────────────────────────────────────

def draw_hud(frame, ear, status, fps, face_ok, ear_thresh):
    h, w = frame.shape[:2]
    color = {'OK': COLOR_OK, 'WARNING': COLOR_WARN, 'ALARM': COLOR_ALARM}.get(status, COLOR_WHITE)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 56), (15, 15, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, "DRIVER MONITOR", (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_WHITE, 2, cv2.LINE_AA)
    ear_str = f"EAR: {ear:.3f}" if face_ok else "EAR: ---"
    cv2.putText(frame, ear_str, (w - 230, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_DIM, 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS {fps:.0f}", (w - 90, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_DIM, 1, cv2.LINE_AA)

    # EAR bar
    bar_x, bar_y, bar_w, bar_h = 12, h - 52, 180, 14
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 55), -1)
    if face_ok:
        fill = int(min(ear / 0.45, 1.0) * bar_w)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), color, -1)
    thresh_x = int((ear_thresh / 0.45) * bar_w) + bar_x
    cv2.line(frame, (thresh_x, bar_y - 3), (thresh_x, bar_y + bar_h + 3), COLOR_WARN, 2)
    cv2.putText(frame, "EYE OPENNESS", (bar_x, bar_y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_DIM, 1, cv2.LINE_AA)

    # Status badge
    badge_w, badge_h = 200, 44
    badge_x = w - badge_w - 12
    badge_y = h - badge_h - 12
    ov2 = frame.copy()
    cv2.rectangle(ov2, (badge_x, badge_y), (badge_x + badge_w, badge_y + badge_h), color, -1)
    cv2.addWeighted(ov2, 0.22, frame, 0.78, 0, frame)
    cv2.rectangle(frame, (badge_x, badge_y), (badge_x + badge_w, badge_y + badge_h), color, 2)
    cv2.putText(frame, status, (badge_x + 14, badge_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)

    if not face_ok:
        msg = "NO FACE DETECTED"
        (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.putText(frame, msg, ((w - tw) // 2, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_WARN, 2, cv2.LINE_AA)

    if status == 'ALARM':
        flash = frame.copy()
        cv2.rectangle(flash, (0, 0), (w, h), (0, 0, 160), -1)
        alpha = 0.12 + 0.10 * abs(np.sin(time.time() * 8))
        cv2.addWeighted(flash, alpha, frame, 1 - alpha, 0, frame)
        label = "! WAKE UP !"
        fs, th = 2.2, 4
        (tw, thl), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        cx, cy = (w - tw) // 2, (h + thl) // 2
        cv2.putText(frame, label, (cx + 3, cy + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.putText(frame, label, (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, COLOR_ALARM, th, cv2.LINE_AA)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Driver Drowsiness Detector")
    parser.add_argument("--camera",   type=int,   default=0)
    parser.add_argument("--no-sound", action="store_true")
    parser.add_argument("--ear",      type=float, default=EAR_THRESHOLD)
    parser.add_argument("--frames",   type=int,   default=EAR_CONSEC_FRAMES)
    args = parser.parse_args()

    ear_thresh   = args.ear
    alarm_frames = args.frames
    warn_frames  = alarm_frames // 2

    print("=" * 54)
    print("  Driver Drowsiness Detector")
    print(f"  Camera       : {args.camera}")
    print(f"  EAR threshold: {ear_thresh}")
    print(f"  Alarm frames : {alarm_frames}  (~{alarm_frames/30:.1f}s @ 30fps)")
    print("  Keys: Q=quit  +/-=threshold")
    print("=" * 54)

    model_path = ensure_model()

    base_opts = mp_tasks.BaseOptions(model_asset_path=model_path)
    face_opts = mp_vision.FaceLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(face_opts)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.camera}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    closed_count = 0
    smooth_ear   = 0.3
    alarm_on     = False
    alarm_stop   = threading.Event()
    alarm_thread = None
    status       = 'OK'
    fps_counter  = 0
    fps_time     = time.time()
    fps_display  = 0.0
    frame_ms     = 0

    print("[INFO] Running — press Q to quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            frame_ms += 33
            result = landmarker.detect_for_video(mp_image, frame_ms)

            face_detected = False
            ear = smooth_ear

            if result.face_landmarks:
                face_detected = True
                lm = result.face_landmarks[0]

                left_ear  = eye_aspect_ratio(lm, LEFT_EYE,  w, h)
                right_ear = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
                raw_ear   = (left_ear + right_ear) / 2.0
                smooth_ear = EAR_SMOOTH_ALPHA * raw_ear + (1 - EAR_SMOOTH_ALPHA) * smooth_ear
                ear = smooth_ear

                eye_color = COLOR_ALARM if ear < ear_thresh else COLOR_OK
                for indices in [LEFT_EYE, RIGHT_EYE]:
                    contour = get_eye_contour(lm, indices, w, h)
                    cv2.polylines(frame, [contour], isClosed=True,
                                  color=eye_color, thickness=1, lineType=cv2.LINE_AA)

                if ear < ear_thresh:
                    closed_count += 1
                else:
                    closed_count = 0

                if closed_count >= alarm_frames:
                    status = 'ALARM'
                elif closed_count >= warn_frames:
                    status = 'WARNING'
                else:
                    status = 'OK'

            else:
                smooth_ear   = 0.3
                closed_count = 0
                status       = 'OK'

            if status == 'ALARM' and not alarm_on and not args.no_sound:
                alarm_stop.clear()
                alarm_thread = threading.Thread(target=beep_alarm,
                                                args=(alarm_stop,), daemon=True)
                alarm_thread.start()
                alarm_on = True
            elif status != 'ALARM' and alarm_on:
                alarm_stop.set()
                alarm_on = False

            fps_counter += 1
            now = time.time()
            if now - fps_time >= 1.0:
                fps_display = fps_counter / (now - fps_time)
                fps_counter = 0
                fps_time = now

            draw_hud(frame, ear, status, fps_display, face_detected, ear_thresh)

            cv2.imshow("Driver Drowsiness Detector", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key in (ord('+'), ord('=')):
                ear_thresh = min(ear_thresh + 0.01, 0.40)
                print(f"[INFO] EAR threshold → {ear_thresh:.2f}")
            elif key == ord('-'):
                ear_thresh = max(ear_thresh - 0.01, 0.10)
                print(f"[INFO] EAR threshold → {ear_thresh:.2f}")

    finally:
        alarm_stop.set()
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
        print("[INFO] Stopped.")


if __name__ == "__main__":
    main()
