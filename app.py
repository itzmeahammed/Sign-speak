"""
SignSpeak Backend (Windows) - Tkinter + OpenCV + MediaPipe + KNN + pyttsx3

Features:
- OpenCV window shows webcam
- Tkinter window for controls (Add label, Record sample, Start/Stop recognition, Save/Load)
- MediaPipe Hands for landmark detection
- Simple KNN classifier for small-vocabulary recognition
- pyttsx3 for offline TTS (speaks predicted label)

Usage:
    python signspeak_backend.py
"""

import cv2
import threading
import time
import numpy as np
import mediapipe as mp
import pickle
import os
from sklearn.neighbors import KNeighborsClassifier
import pyttsx3
import tkinter as tk
from tkinter import simpledialog, filedialog, messagebox

# ---------- Config ----------
VIDEO_WIDTH = 640
VIDEO_HEIGHT = 480
SAMPLES_FILE = "samples.pkl"
RECORD_FRAMES = 12    # frames to average when recording a sample
RECORD_DELAY = 0.08   # seconds between frames when recording
CONFIDENCE_THRESHOLD = 0.65  # min probability to speak label
# ----------------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Helper: normalize landmark list to a fixed-length vector
def normalize_landmarks(landmarks, w=VIDEO_WIDTH, h=VIDEO_HEIGHT):
    # landmarks: list of (x, y, z) in image coords (0..w, 0..h)
    # translate relative to wrist (landmark 0), scale by max abs value
    pts = np.array([[p[0] / w, p[1] / h, p[2]] for p in landmarks], dtype=np.float32)
    base = pts[0]
    rel = pts - base  # translate
    maxabs = np.max(np.abs(rel))
    if maxabs < 1e-6:
        maxabs = 1.0
    normalized = (rel / maxabs).flatten()
    return normalized  # length = 21 * 3 = 63

class SignSpeakBackend:
    def __init__(self):
        # webcam thread control
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_HEIGHT)

        # MediaPipe Hands
        self.hands = mp_hands.Hands(static_image_mode=False,
                                    max_num_hands=1,
                                    min_detection_confidence=0.5,
                                    min_tracking_confidence=0.5)

        # sample storage: dict label -> list of feature vectors
        self.samples = {}
        self.labels = []  # ordered label list

        # classifier
        self.knn = None
        self.model_ready = False

        # recognition control
        self.recognizing = False
        self.speaking_cooldown = 0.2  # seconds between speak events (reduced from 1.2)
        self._last_spoke_at = 0
        self._last_spoken_label = None  # track last spoken label to avoid immediate repeats

        # TTS engine
        self.tts = pyttsx3.init()
        # optional: change voice properties
        self.tts.setProperty('rate', 180)

        # Thread control
        self.running = True

        # load saved if exists
        if os.path.exists(SAMPLES_FILE):
            try:
                self.load_samples(SAMPLES_FILE)
                print(f"Auto-loaded {len(self.labels)} labels: {self.labels}")
            except Exception as e:
                print("Failed to auto-load samples:", e)
        else:
            print("No samples file found. Starting with empty labels.")

    def release(self):
        self.running = False
        time.sleep(0.2)
        try:
            self.cap.release()
        except:
            pass
        self.hands.close()

    def save_samples(self, path=SAMPLES_FILE):
        payload = {"samples": self.samples}
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        print(f"Saved samples to {path}")

    def load_samples(self, path=SAMPLES_FILE):
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self.samples = payload.get("samples", {})
        self.labels = list(self.samples.keys())
        print(f"Loaded samples from {path}. Labels: {self.labels}")
        self._build_classifier()

    def _build_classifier(self):
        # Build scikit-learn KNN from samples
        X = []
        y = []
        for label, vecs in self.samples.items():
            for v in vecs:
                X.append(v)
                y.append(label)
        if len(X) == 0:
            self.knn = None
            self.model_ready = False
            return
        X = np.array(X)
        y = np.array(y)
        # choose n_neighbors
        n_neighbors = min(5, max(1, int(np.sqrt(len(X)))))
        knn = KNeighborsClassifier(n_neighbors=n_neighbors)
        knn.fit(X, y)
        self.knn = knn
        self.model_ready = True
        print(f"Built KNN classifier with {len(X)} samples, neighbors={n_neighbors}")

    def record_sample_sequence(self, label, frames=RECORD_FRAMES, delay=RECORD_DELAY):
        print(f"Recording {frames} frames for label '{label}'...")
        collected = []
        for i in range(frames):
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(delay)
                continue
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(frame_rgb)
            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                lm = [(pt.x * VIDEO_WIDTH, pt.y * VIDEO_HEIGHT, pt.z) for pt in hand.landmark]
                feat = normalize_landmarks(lm)
                collected.append(feat)
            time.sleep(delay)
        if len(collected) == 0:
            print("No hand detected during recording.")
            return False
        avg = np.mean(np.vstack(collected), axis=0)
        self.samples.setdefault(label, []).append(avg.tolist())
        if label not in self.labels:
            self.labels.append(label)
        self._build_classifier()
        print(f"Recorded sample for '{label}' ({len(collected)} frames).")
        return True

    def predict(self, feature):
        if not self.model_ready or self.knn is None:
            return None, 0.0
        # KNN returns label; we can compute distances to get simple confidence
        label = self.knn.predict([feature])[0]
        dists, idx = self.knn.kneighbors([feature], n_neighbors=1, return_distance=True)
        # convert distance to confidence (heuristic)
        dist = float(dists[0][0])
        conf = max(0.0, min(1.0, 1 - (dist / 5.0)))
        return label, conf

    def speak(self, text):
        # ensure spaced speaking to avoid spamming
        now = time.time()
        
        # Check if this is the same label we just spoke
        if text == self._last_spoken_label and now - self._last_spoke_at < self.speaking_cooldown:
            print(f"Same label '{text}' spoken recently, skipping (wait {self.speaking_cooldown - (now - self._last_spoke_at):.1f}s)")
            return
            
        # Check general cooldown
        if now - self._last_spoke_at < self.speaking_cooldown:
            print(f"Speech cooldown active for '{text}' (wait {self.speaking_cooldown - (now - self._last_spoke_at):.1f}s)")
            return
            
        self._last_spoke_at = now
        self._last_spoken_label = text
        print(f"Speaking: {text}")
        try:
            self.tts.say(text)
            self.tts.runAndWait()
        except Exception as e:
            print("TTS error:", e)

    # Main loop: runs in thread and shows OpenCV window
    def run_camera_loop(self):
        cv2.namedWindow("SignSpeak - Press 'q' to quit", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("SignSpeak - Press 'q' to quit", VIDEO_WIDTH, VIDEO_HEIGHT)
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(frame_rgb)

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                # convert to list of tuples
                lm = [(p.x * VIDEO_WIDTH, p.y * VIDEO_HEIGHT, p.z) for p in hand_landmarks.landmark]
                feat = normalize_landmarks(lm)
                # if recognizing, predict
                if self.recognizing and self.model_ready:
                    label, conf = self.predict(feat)
                    text = f"{label} ({conf*100:.0f}%)" if label else "No label"
                    color = (0, 255, 0) if conf >= CONFIDENCE_THRESHOLD else (0, 200, 200)
                    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
                    if label and conf >= CONFIDENCE_THRESHOLD:
                        # speak in a new thread to avoid blocking
                        threading.Thread(target=self.speak, args=(label,), daemon=True).start()
                        
                        # Show speech status
                        time_since_last = time.time() - self._last_spoke_at
                        if time_since_last < self.speaking_cooldown:
                            cv2.putText(frame, f"Speech cooldown: {self.speaking_cooldown - time_since_last:.1f}s", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)
                        else:
                            cv2.putText(frame, "Ready to speak", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                        
                        # Show last spoken label
                        if self._last_spoken_label:
                            cv2.putText(frame, f"Last spoken: {self._last_spoken_label}", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
                else:
                    cv2.putText(frame, "Hand detected - idle", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,200), 2)
            else:
                cv2.putText(frame, "No hand", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120,120,120), 2)
            
            # Debug info on left side
            cv2.putText(frame, f"Labels: {len(self.labels)}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            if len(self.labels) > 0:
                cv2.putText(frame, f"First: {self.labels[0]}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

            # draw label list on right
            y0 = 50
            # Make the label area larger and more visible
            cv2.rectangle(frame, (VIDEO_WIDTH-250, 5), (VIDEO_WIDTH-5, 200), (20,20,20,200), -1)
            cv2.putText(frame, "Labels:", (VIDEO_WIDTH-240, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            
            if len(self.labels) == 0:
                cv2.putText(frame, "No labels added yet", (VIDEO_WIDTH-240, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150,150,150), 1)
            else:
                for i, lbl in enumerate(self.labels[:8]):  # Show up to 8 labels
                    sample_count = len(self.samples.get(lbl, []))
                    color = (0, 255, 0) if sample_count > 0 else (150, 150, 150)
                    cv2.putText(frame, f"{i+1}. {lbl} ({sample_count})", (VIDEO_WIDTH-240, 55 + i*20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

            cv2.imshow("SignSpeak - Press 'q' to quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.running = False
                break
        cv2.destroyAllWindows()

# ---------- Tkinter control window ----------
class ControlGUI:
    def __init__(self, backend: SignSpeakBackend):
        self.backend = backend
        self.root = tk.Tk()
        self.root.title("SignSpeak Controls")
        self.root.geometry("420x320")
        self.create_widgets()
        # run camera loop in separate thread
        self.thread = threading.Thread(target=self.backend.run_camera_loop, daemon=True)
        self.thread.start()

    def create_widgets(self):
        frm = tk.Frame(self.root, padx=12, pady=12)
        frm.pack(fill=tk.BOTH, expand=True)

        tk.Label(frm, text="SignSpeak AI — Controls", font=("Segoe UI", 14, "bold")).pack(anchor="w")

        self.status_var = tk.StringVar(value="Ready")
        tk.Label(frm, textvariable=self.status_var, fg="#0b71ff", pady=6).pack(anchor="w")

        btn_frame = tk.Frame(frm)
        btn_frame.pack(fill=tk.X, pady=6)

        tk.Button(btn_frame, text="Add Label", width=12, command=self.add_label).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame, text="Record Sample", width=12, command=self.record_sample).pack(side=tk.LEFT, padx=4)

        btn_frame2 = tk.Frame(frm)
        btn_frame2.pack(fill=tk.X, pady=6)
        self.rec_btn = tk.Button(btn_frame2, text="Start Recognition", width=12, command=self.toggle_recognition)
        self.rec_btn.pack(side=tk.LEFT, padx=4)

        tk.Button(btn_frame2, text="Save Samples", width=12, command=self.save_samples).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame2, text="Load Samples", width=12, command=self.load_samples).pack(side=tk.LEFT, padx=4)

        tk.Button(frm, text="Clear All Labels", command=self.clear_all).pack(fill=tk.X, pady=6)

        tk.Label(frm, text="Tips:", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(8,0))
        tk.Label(frm, text="• Use plain background\n• Record multiple samples per label\n• Good lighting = better accuracy", justify=tk.LEFT).pack(anchor="w")

        tk.Button(frm, text="Quit", fg="red", command=self.quit_all).pack(fill=tk.X, pady=(10,0))

    def add_label(self):
        label = simpledialog.askstring("Add Label", "Enter label name (e.g., Hello, Yes):", parent=self.root)
        if not label:
            return
        label = label.strip()
        if label == "":
            return
        if label in self.backend.labels:
            messagebox.showinfo("Info", f"Label '{label}' already exists.")
            return
        self.backend.labels.append(label)
        self.backend.samples.setdefault(label, [])
        self.backend._build_classifier()
        print(f"Added label '{label}'. Total labels: {self.backend.labels}")
        self.status_var.set(f"Added label '{label}'")

    def record_sample(self):
        if len(self.backend.labels) == 0:
            messagebox.showwarning("No labels", "Add at least one label first.")
            return
        # choose label
        label = simpledialog.askstring("Record Sample", "Enter label to record for:", parent=self.root)
        if not label:
            return
        if label not in self.backend.labels:
            messagebox.showwarning("Label not found", "That label does not exist. Add it first.")
            return
        self.status_var.set(f"Recording for '{label}'...")
        self.root.update()
        ok = self.backend.record_sample_sequence(label)
        if ok:
            self.status_var.set(f"Recorded sample for '{label}'.")
        else:
            self.status_var.set("No hand detected. Try again.")

    def toggle_recognition(self):
        if not self.backend.model_ready:
            messagebox.showwarning("Model not ready", "No samples available. Record samples first.")
            return
        if not self.backend.recognizing:
            self.backend.recognizing = True
            self.rec_btn.config(text="Stop Recognition")
            self.status_var.set("Recognition started.")
        else:
            self.backend.recognizing = False
            self.rec_btn.config(text="Start Recognition")
            self.status_var.set("Recognition stopped.")

    def save_samples(self):
        path = filedialog.asksaveasfilename(defaultextension=".pkl", filetypes=[("Pickle files","*.pkl")], initialfile=SAMPLES_FILE)
        if not path:
            return
        try:
            self.backend.save_samples(path)
            self.status_var.set(f"Saved samples to {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Error", f"Save failed: {e}")

    def load_samples(self):
        path = filedialog.askopenfilename(filetypes=[("Pickle files","*.pkl")], initialdir=".")
        if not path:
            return
        try:
            self.backend.load_samples(path)
            self.status_var.set(f"Loaded samples from {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Error", f"Load failed: {e}")

    def clear_all(self):
        if messagebox.askyesno("Confirm", "Clear all labels and samples?"):
            self.backend.samples = {}
            self.backend.labels = []
            self.backend._build_classifier()
            self.status_var.set("Cleared all.")

    def quit_all(self):
        if messagebox.askyesno("Quit", "Stop and exit?"):
            self.backend.release()
            self.root.quit()

    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self.quit_all)
        self.root.mainloop()

# ---------- Main ----------
def main():
    backend = SignSpeakBackend()
    gui = ControlGUI(backend)
    try:
        gui.run()
    except KeyboardInterrupt:
        print("Exiting...")
    finally:
        backend.release()
        print("Cleanup done.")

if __name__ == "__main__":
    main()
