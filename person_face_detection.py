import threading
import time
import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk
from ultralytics import YOLO
import mediapipe as mp
from deepface import DeepFace
from tkinter import messagebox, filedialog
import sounddevice as sd
import torch
import os
import sys

# --- SYSTEM CONFIGURATION ---
CONF_THRESHOLD = 0.5
EAR_THRESHOLD = 0.21        
SLEEP_FRAMES_TRIGGER = 15   # Frames to wait before marking 'Sleeping'

# --- THEME SETTINGS (Modern Apple Light) ---
ctk.set_appearance_mode("Light")
ctk.set_default_color_theme("blue")

# Apple Design Colors
C_BG = "#F5F5F7"         # App Background
C_SIDEBAR = "#FFFFFF"    # Pure White Sidebar
C_ACCENT = "#007AFF"     # Apple Blue
C_DANGER = "#FF3B30"     # Apple Red
C_SUCCESS = "#34C759"    # Apple Green
C_TEXT_MAIN = "#1D1D1F"  # Dark Grey
C_TEXT_SUB = "#86868B"   # Light Grey
C_BTN_HOVER = "#F2F2F7"  # Light Hover

class VisionEngine:
    """
    Backend Logic: Handles AI, Hardware Acceleration, and Mathematics.
    """
    def __init__(self):
        print("\n[SYSTEM] Initializing Neural Engines...")
        
        # 1. Hardware Acceleration Check
        if torch.backends.mps.is_available():
            self.device = "mps" # Mac Metal
        elif torch.cuda.is_available():
            self.device = "cuda" # NVIDIA
        else:
            self.device = "cpu"
        print(f"[SYSTEM] Hardware Acceleration: {self.device.upper()}")

        # 2. Load Custom Model
        model_path = os.path.join("models", "person_detector.pt")
        try:
            self.detector = YOLO(model_path) 
        except:
            print(f"⚠️ Warning: {model_path} not found. Using default yolov8n.pt")
            self.detector = YOLO("yolov8n.pt") 

        # 3. Initialize Face Mesh
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=5,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # State Tracking
        self.sleep_counters = {}  
        self.age_cache = {}       
        
        # Landmark Indices
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    def compute_ear(self, landmarks):
        """Calculates Eye Aspect Ratio (EAR)"""
        A = np.linalg.norm(landmarks[1] - landmarks[5])
        B = np.linalg.norm(landmarks[2] - landmarks[4])
        C = np.linalg.norm(landmarks[0] - landmarks[3])
        return (A + B) / (2.0 * C)

    def detect_age(self, face_img, track_id):
        """Triggers Age AI (Runs in background thread)"""
        def _worker():
            try:
                # Silent analysis
                data = DeepFace.analyze(face_img, actions=['age'], enforce_detection=False, silent=True)
                self.age_cache[track_id] = f"{data[0]['age']} yrs"
            except:
                self.age_cache[track_id] = "?"

        # Only calculate if we haven't done so for this person yet
        if track_id not in self.age_cache:
            self.age_cache[track_id] = "Scanning..." 
            threading.Thread(target=_worker, daemon=True).start()

    def play_alert(self):
        """Plays a system alert sound"""
        def _sound():
            try:
                fs = 44100
                sec = 0.5
                t = np.linspace(0, sec, int(fs * sec))
                audio = 0.5 * np.sin(2 * np.pi * 500 * t) 
                sd.play(audio, fs)
                sd.wait()
            except: pass
        threading.Thread(target=_sound, daemon=True).start()

class SafetyApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # Window Configuration
        self.title("SafetyGuard")
        self.geometry("1200x800")
        self.configure(fg_color=C_BG)
        
        # Safety Protocol for Closing
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        # Initialize Logic
        self.logic = VisionEngine()
        self.running = False
        self.cap = None
        self.last_beep = 0

        self._setup_ui()

    def _setup_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- SIDEBAR (Pure White) ---
        self.sidebar = ctk.CTkFrame(self, width=280, corner_radius=0, fg_color=C_SIDEBAR)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        
        # Branding
        ctk.CTkLabel(self.sidebar, text="SafetyGuard", font=("SF Pro Display", 32, "bold"), text_color=C_ACCENT).pack(pady=(50, 5))
       
        # Buttons Container
        self.ctrl_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.ctrl_frame.pack(fill="x", padx=25)

        # Button Styles
        btn_style = {
            "height": 50, 
            "corner_radius": 25, 
            "font": ("SF Pro Text", 14, "bold"),
            "fg_color": "#E5E5EA", 
            "text_color": C_TEXT_MAIN,
            "hover_color": C_BTN_HOVER
        }

        self.btn_cam = ctk.CTkButton(self.ctrl_frame, text="Start Live Camera", command=self.start_cam, **btn_style)
        self.btn_cam.pack(pady=8, fill="x")
        
        self.btn_vid = ctk.CTkButton(self.ctrl_frame, text="Upload Video File", command=self.load_video, **btn_style)
        self.btn_vid.pack(pady=8, fill="x")
        
        self.btn_img = ctk.CTkButton(self.ctrl_frame, text="Analyze Image", command=self.load_image, **btn_style)
        self.btn_img.pack(pady=8, fill="x")

        # Developer Footer
        self.btn_dev = ctk.CTkButton(self.sidebar, text="Developed by Utkarst", command=self.show_about,
                                     fg_color="transparent", text_color=C_TEXT_SUB, hover_color=C_SIDEBAR)
        self.btn_dev.pack(side="bottom", pady=20)

        self.btn_stop = ctk.CTkButton(self.sidebar, text="Stop Analysis", command=self.stop_sys,
                                      height=50, corner_radius=25, font=("SF Pro Text", 14, "bold"),
                                      fg_color=C_DANGER, hover_color="#D70015", text_color="white")
        self.btn_stop.pack(side="bottom", pady=20, padx=25, fill="x")

        # --- MAIN DASHBOARD ---
        self.main_area = ctk.CTkFrame(self, fg_color=C_BG, corner_radius=0)
        self.main_area.grid(row=0, column=1, sticky="nsew", padx=0, pady=0)

        # Video Card (Black Glass)
        self.vid_card = ctk.CTkFrame(self.main_area, fg_color="black", corner_radius=20)
        self.vid_card.pack(expand=True, fill="both", padx=30, pady=(30, 20))
        
        self.video_label = ctk.CTkLabel(self.vid_card, text="Ready to Start\nSelect an input source", 
                                        font=("SF Pro Display", 24), text_color="white")
        self.video_label.pack(expand=True, fill="both")

        # Floating Status Bar
        self.stat_bar = ctk.CTkFrame(self.main_area, height=70, fg_color="white", corner_radius=35)
        self.stat_bar.pack(fill="x", padx=30, pady=30)
        
        self.lbl_stat = ctk.CTkLabel(self.stat_bar, text="Status: Idle", font=("SF Pro Text", 15, "bold"), text_color=C_SUCCESS)
        self.lbl_stat.pack(side="left", padx=40)
        
        self.lbl_data = ctk.CTkLabel(self.stat_bar, text="People: 0   |   Drowsy: 0   |   FPS: 0", font=("SF Pro Text", 15), text_color=C_TEXT_MAIN)
        self.lbl_data.pack(side="right", padx=40)

    # --- ACTION HANDLERS ---
    def on_close(self):
        """Safely shuts down the application."""
        self.running = False
        if self.cap: self.cap.release()
        self.destroy()
        sys.exit(0)

    def show_about(self):
        messagebox.showinfo("Developer", "SafetyGuard Pro\nCreated by Utkarsh\nVersion 3.0")

    def stop_sys(self):
        self.running = False
        if self.cap: self.cap.release()
        self.video_label.configure(image=None, text="Stopped")
        self.lbl_stat.configure(text="Status: Stopped", text_color=C_TEXT_SUB)
        self.logic.sleep_counters.clear()

    def start_cam(self):
        self.stop_sys()
        self.cap = cv2.VideoCapture(0)
        self.run_loop()

    def load_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.mov *.avi")])
        if path:
            self.stop_sys()
            self.cap = cv2.VideoCapture(path)
            self.run_loop()

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image", "*.jpg *.png")])
        if path:
            self.stop_sys()
            self.video_label.configure(text="Processing High-Res Image...", image=None)
            threading.Thread(target=self.process_static, args=(path,), daemon=True).start()

    # --- CORE PROCESSING LOOP ---
    def run_loop(self):
        self.running = True
        self.lbl_stat.configure(text="●  System Monitoring", text_color=C_SUCCESS)
        
        def _worker():
            prev_time = time.time()
            
            while self.running and self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret: break

                # 1. OPTIMIZATION: Resize frame for speed
                h, w = frame.shape[:2]
                if w > 800:
                    scale = 800 / w
                    frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale)

                # 2. TRACKING: YOLOv8
                results = self.logic.detector.track(frame, persist=True, verbose=False, classes=[0], conf=CONF_THRESHOLD)
                
                people_count = 0
                drowsy_count = 0

                if results[0].boxes.id is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                    track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                    people_count = len(track_ids)

                    for box, t_id in zip(boxes, track_ids):
                        x1, y1, x2, y2 = box
                        face_crop = frame[y1:y2, x1:x2]
                        if face_crop.size == 0: continue

                        # 3. ANALYSIS: Face Mesh
                        rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                        mesh = self.logic.face_mesh.process(rgb)
                        is_sleeping = False
                        
                        if mesh.multi_face_landmarks:
                            landmarks = mesh.multi_face_landmarks[0]
                            fh, fw, _ = face_crop.shape
                            
                            get_pt = lambda i: np.array([landmarks.landmark[i].x * fw, landmarks.landmark[i].y * fh])
                            ear_left = self.logic.compute_ear([get_pt(i) for i in self.logic.LEFT_EYE])
                            ear_right = self.logic.compute_ear([get_pt(i) for i in self.logic.RIGHT_EYE])
                            avg_ear = (ear_left + ear_right) / 2.0

                            # Sleep Logic
                            if avg_ear < EAR_THRESHOLD:
                                self.logic.sleep_counters[t_id] = self.logic.sleep_counters.get(t_id, 0) + 1
                            else:
                                self.logic.sleep_counters[t_id] = 0

                            # Trigger Alert
                            if self.logic.sleep_counters.get(t_id, 0) > SLEEP_FRAMES_TRIGGER:
                                is_sleeping = True
                                drowsy_count += 1
                                # CRITICAL: Only trigger age detection if sleeping
                                self.logic.detect_age(face_crop, t_id)

                        # 4. DRAWING (Apple Style)
                        color = C_DANGER if is_sleeping else C_SUCCESS
                        status_text = "SLEEPING" if is_sleeping else "Active"
                        
                        # Modern Bounding Box
                        self.draw_modern_box(frame, x1, y1, x2, y2, color, 20)
                        
                        # Top Tag (Status)
                        cv2.rectangle(frame, (x1, y1-35), (x1+140, y1), self.hex_to_bgr(color), -1)
                        cv2.putText(frame, status_text, (x1+10, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                        
                        # Bottom Tag (Age - Only if cached)
                        age = self.logic.age_cache.get(t_id, None)
                        if age:
                            cv2.rectangle(frame, (x1, y2), (x1+160, y2+35), (30,30,30), -1)
                            cv2.putText(frame, f"Age: {age}", (x1+10, y2+25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

                # Sound Alert
                if drowsy_count > 0:
                    if time.time() - self.last_beep > 5:
                        self.last_beep = time.time()
                        self.logic.play_alert()

                # Metrics
                curr_time = time.time()
                fps = 1 / (curr_time - prev_time + 1e-5)
                prev_time = curr_time

                # Update UI Safely
                self.update_gui(frame, fps, people_count, drowsy_count)

        threading.Thread(target=_worker, daemon=True).start()

    def process_static(self, path):
        img = cv2.imread(path)
        if img is None: return
        
        # Simplified logic for static image
        results = self.logic.detector(img, verbose=False, classes=[0])
        count = 0
        
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                face = img[y1:y2, x1:x2]
                if face.size == 0: continue
                
                rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                mesh = self.logic.face_mesh.process(rgb)
                asleep = False
                
                if mesh.multi_face_landmarks:
                    pts = mesh.multi_face_landmarks[0]
                    fh, fw, _ = face.shape
                    get_pt = lambda i: np.array([pts.landmark[i].x * fw, pts.landmark[i].y * fh])
                    ear = (self.logic.compute_ear([get_pt(i) for i in self.logic.LEFT_EYE]) + 
                           self.logic.compute_ear([get_pt(i) for i in self.logic.RIGHT_EYE])) / 2.0
                    if ear < EAR_THRESHOLD: 
                        asleep = True
                        count += 1
                
                age_str = "?"
                if asleep:
                    try:
                        data = DeepFace.analyze(face, actions=['age'], enforce_detection=False, silent=True)
                        age_str = f"{data[0]['age']} yrs"
                    except: pass

                color = C_DANGER if asleep else C_SUCCESS
                self.draw_modern_box(img, x1, y1, x2, y2, color, 30)
                
                cv2.rectangle(img, (x1, y1-35), (x1+140, y1), self.hex_to_bgr(color), -1)
                cv2.putText(img, f"{'SLEEP' if asleep else 'Awake'}", (x1+10, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                
                if age_str != "?":
                    cv2.rectangle(img, (x1, y2), (x1+160, y2+35), (30,30,30), -1)
                    cv2.putText(img, f"Age: {age_str}", (x1+10, y2+25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        self.update_gui(img, 0, 0, count)
        if count > 0:
            self.after(0, lambda: messagebox.showwarning("Analysis Complete", f"Found {count} sleeping people!"))

    def draw_modern_box(self, img, x1, y1, x2, y2, color, length):
        # Draws viewfinder corners
        c = self.hex_to_bgr(color)
        cv2.line(img, (x1, y1), (x1 + length, y1), c, 3)
        cv2.line(img, (x1, y1), (x1, y1 + length), c, 3)
        cv2.line(img, (x2, y2), (x2 - length, y2), c, 3)
        cv2.line(img, (x2, y2), (x2, y2 - length), c, 3)

    def hex_to_bgr(self, hex_color):
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (4, 2, 0))

    def update_gui(self, cv_frame, fps, p_count, d_count):
        # CRITICAL: Check if window exists before drawing
        if not self.winfo_exists(): return

        try:
            rgb = cv2.cvtColor(cv_frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            
            # Smart Resize
            w_win = self.vid_card.winfo_width()
            h_win = self.vid_card.winfo_height()
            if w_win > 10:
                ratio = min(w_win/pil_img.width, h_win/pil_img.height)
                new_size = (int(pil_img.width*ratio), int(pil_img.height*ratio))
                pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
            
            tk_img = ImageTk.PhotoImage(image=pil_img)
            self.after(0, lambda: self._refresh(tk_img, fps, p_count, d_count))
        except: pass

    def _refresh(self, img, fps, p, d):
        if not self.winfo_exists(): return
        self.video_label.configure(image=img, text="")
        self.video_label.image = img
        self.lbl_data.configure(text=f"People: {p}   |   Drowsy: {d}   |   FPS: {int(fps)}")

if __name__ == "__main__":
    app = SafetyApp()
    app.mainloop()