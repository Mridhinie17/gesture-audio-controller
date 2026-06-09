# gesture-audio-controller.py
# Compact, concise Virtual audio controller: 1/2/3 play tracks, pinch -> volume, thumbs-up -> toggle play/stop.
# Single window: preview grid (4 top + 3 bottom) + main HUD with stable contours.

import os, time, math, threading, queue, tempfile, shutil
from collections import deque
import cv2, mediapipe as mp, numpy as np, pygame

# ---------------- CONFIG ----------------
TRACKS_FOLDER = r'YOUR FOLDER PATH'

FRAME_W, FRAME_H = 720, 540
PROCESS_SCALE = 0.45
PREVIEW_EVERY_N = 10
MASK_ALPHA = 0.85
CONTOUR_MIN_AREA = 1000
PERSIST_FRAMES = 6
MIN_D, MAX_D = 0.02, 0.35
GESTURE_COOLDOWN = 0.8
TILE_W, TILE_H = 140, 100

# ---------------- HELPERS ----------------
def clamp(x,a,b): return max(a, min(b, x))
def ndist(p1,p2,w,h): return math.hypot((p1[0]-p2[0])/w, (p1[1]-p2[1])/h)
def list_tracks(folder):
    exts = ('.mp3','.wav','.ogg','.flac')
    if not os.path.exists(folder): os.makedirs(folder); print("Created tracks folder. Add audio files."); return []
    return [os.path.join(folder,f) for f in sorted(os.listdir(folder)) if f.lower().endswith(exts)]

# ---------------- AUDIO (background) ----------------
audio_q = queue.Queue()
def audio_worker(q):
    pygame.mixer.init()
    loaded = None
    while True:
        cmd,arg = q.get()
        if cmd=="exit": break
        try:
            if cmd=="load_play": pygame.mixer.music.load(arg); pygame.mixer.music.play(-1); loaded=arg
            elif cmd=="stop": pygame.mixer.music.stop()
            elif cmd=="play_loaded" and loaded: pygame.mixer.music.play(-1)
            elif cmd=="set_volume": pygame.mixer.music.set_volume(float(arg))
            elif cmd=="pause": pygame.mixer.music.pause()
        except pygame.error: pass
        time.sleep(0.001)

threading.Thread(target=audio_worker, args=(audio_q,), daemon=True).start()

# ---------------- TRACKS ----------------
tracks = list_tracks(TRACKS_FOLDER)
if not tracks: raise SystemExit("No audio files found.")
tmp = os.path.join(tempfile.gettempdir(),"virtual_dj_tracks"); os.makedirs(tmp, exist_ok=True)
local_tracks = []
for p in tracks:
    dst = os.path.join(tmp, os.path.basename(p))
    try:
        if (not os.path.exists(dst)) or os.path.getsize(dst)!=os.path.getsize(p): shutil.copy2(p,dst)
    except: dst=p
    local_tracks.append(dst)
current_idx = 0

# ---------------- MEDIAPIPE & CAMERA ----------------
mp_hands = mp.solutions.hands; mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, model_complexity=0,
                       min_detection_confidence=0.55, min_tracking_confidence=0.55)
cap = cv2.VideoCapture(0); cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

# ---------------- STATE ----------------
prev_mask = None
last_blur = last_sobel = last_canny = last_otsu = last_closed = last_equalized = None
last_contours = []; persist = 0
pinch_hist = deque(maxlen=6); _last_g = 0.0
frame_ctr = 0; times = deque(maxlen=30)

# ---------------- GESTURE UTILS ----------------
def allow_gesture():
    global _last_g
    t = time.time()
    if t - _last_g > GESTURE_COOLDOWN:
        _last_g = t; return True
    return False

def fingers_up(lm):
    if not lm or len(lm) < 21: return [False]*5
    thumb = lm[4][0] > lm[3][0]
    idx = lm[8][1] < lm[6][1]; mid = lm[12][1] < lm[10][1]
    ring = lm[16][1] < lm[14][1]; pink = lm[20][1] < lm[18][1]
    return [thumb, idx, mid, ring, pink]

def gesture_from_fingers(f):
    if f == [True,False,False,False,False]: return "THUMB_UP"
    if f == [False,True,False,False,False]: return "ONE"
    if f == [False,True,True,False,False]: return "TWO"
    if f == [False,True,True,True,False]: return "THREE"
    return None

def update_volume_from_pinch(lm, w, h):
    if len(lm) < 9:
        try: return pygame.mixer.music.get_volume()
        except: return 0.5
    d = ndist(lm[4], lm[8], w, h)
    pinch_hist.append(d); s = sum(pinch_hist)/len(pinch_hist)
    v = (s - MIN_D) / (MAX_D - MIN_D); v = clamp(v,0.0,1.0)
    audio_q.put(("set_volume", v)); return v

# ---------------- PREVIEW GRID ----------------
def to_bgr(g): return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) if g is not None else np.zeros((TILE_H,TILE_W,3),np.uint8)
def build_preview(full, blur, sob, canny, otsu, closed, eq):
    t0 = cv2.resize(full, (TILE_W,TILE_H))
    t1 = cv2.resize(to_bgr(blur), (TILE_W,TILE_H))
    t2 = cv2.resize(to_bgr(sob), (TILE_W,TILE_H))
    t3 = cv2.resize(to_bgr(canny), (TILE_W,TILE_H))
    b0 = cv2.resize(to_bgr(otsu), (TILE_W,TILE_H))
    b1 = cv2.resize(to_bgr(closed), (TILE_W,TILE_H))
    b2 = cv2.resize(to_bgr(eq), (TILE_W,TILE_H))
    b3 = np.zeros((TILE_H,TILE_W,3), np.uint8)
    top = np.hstack([t0,t1,t2,t3]); bottom = np.hstack([b0,b1,b2,b3]); grid = np.vstack([top,bottom])
    labels = ["Original","Gaussian","Sobel","Canny","Otsu","MorphCl","HistEq",""]
    for i,label in enumerate(labels):
        x = (i%4)*TILE_W + 6; y = TILE_H-8 if i<4 else 2*TILE_H-8
        cv2.putText(grid, label, (x,y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230,230,230), 1, cv2.LINE_AA)
    return grid

# ---------------- MAIN LOOP ----------------
try:
    while True:
        ok, frame = cap.read()
        if not ok: print("Camera missing"); break
        frame_ctr += 1
        frame = cv2.flip(frame, 1); full = cv2.resize(frame, (FRAME_W, FRAME_H)); h,w = full.shape[:2]

        # mediapipe detection
        small = cv2.resize(full, (int(w*PROCESS_SCALE), int(h*PROCESS_SCALE)))
        results = hands.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

        # heavy preview recompute occasionally
        if frame_ctr % PREVIEW_EVERY_N == 0:
            gray = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (9,9), 2.0)
            sx = cv2.Sobel(blur, cv2.CV_64F, 1, 0); sy = cv2.Sobel(blur, cv2.CV_64F, 0,1)
            sobel = np.uint8(np.clip(np.hypot(sx,sy),0,255))
            canny = cv2.Canny(blur, 60, 140)
            _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
            closed = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel); closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
            _, st = cv2.threshold(sobel, 25, 255, cv2.THRESH_BINARY)
            mask = cv2.bitwise_or(closed, st); mask = cv2.medianBlur(mask, 7)
            mask_full = cv2.resize(mask, (w,h)); _, mask_full = cv2.threshold(mask_full,127,255,cv2.THRESH_BINARY)
            if prev_mask is not None:
                blend = (prev_mask.astype('float32')*(1-MASK_ALPHA) + mask_full.astype('float32')*MASK_ALPHA)
                prev_mask = (blend>127).astype('uint8')*255
            else:
                prev_mask = mask_full.copy()
            
            # --- Smooth contour detection (reduced distortion) ---
            mask_smooth = cv2.GaussianBlur(prev_mask, (7, 7), 0)
            contours, _ = cv2.findContours(mask_smooth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            filtered = []
            for c in contours:
                area = cv2.contourArea(c)
                if area > (CONTOUR_MIN_AREA * 2):  # ignore small contours
                    approx = cv2.approxPolyDP(c, 0.01 * cv2.arcLength(c, True), True)  # smoother
                    filtered.append(approx)

            if filtered:
                last_contours = filtered
                persist = PERSIST_FRAMES
            elif persist > 0:
                persist -= 1
            else:
                last_contours = []

            last_blur, last_sobel, last_canny, last_otsu, last_closed, last_equalized = blur, sobel, canny, otsu, closed, cv2.equalizeHist(blur)

        # draw contours
        canvas = full.copy()
        if last_contours: cv2.drawContours(canvas, last_contours, -1, (0,255,0), 2, cv2.LINE_AA)

        # gestures
        status = "No Hand Detected"
        if results and results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]; mp_draw.draw_landmarks(canvas, hand, mp_hands.HAND_CONNECTIONS)
            lm = [(int(p.x*w), int(p.y*h)) for p in hand.landmark]
            vol = update_volume_from_pinch(lm, w, h); status = f"Vol:{int(vol*100)}%"
            g = gesture_from_fingers(fingers_up(lm))
            if g and allow_gesture():
                if g in ("ONE","TWO","THREE"):
                    idx = {"ONE":0,"TWO":1,"THREE":2}[g]
                    if idx < len(local_tracks): audio_q.put(("load_play", local_tracks[idx])); current_idx = idx; status = f"▶ {os.path.basename(local_tracks[idx])}"
                elif g == "THUMB_UP":
                    try:
                        if pygame.mixer.music.get_busy(): audio_q.put(("stop",None)); status="⏹ Stopped"
                        else: audio_q.put(("play_loaded",None)); status="▶ Resume"
                    except: audio_q.put(("play_loaded",None)); status="▶ Resume"
        else:
            pinch_hist.clear()

        # compose preview + HUD
        preview = build_preview(full, last_blur, last_sobel, last_canny, last_otsu, last_closed, last_equalized)
        preview_resized = cv2.resize(preview, (w, 2*TILE_H))
        combined = np.vstack([preview_resized, canvas])
        cv2.putText(combined, f"Track: {os.path.basename(local_tracks[current_idx])}", (10,26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,240,240), 2, cv2.LINE_AA)
        try: vdisp = int(pygame.mixer.music.get_volume()*100)
        except: vdisp = int(vol*100) if 'vol' in locals() else 0
        bx = w - 70; by = 40 + 2*TILE_H; bh = 160
        cv2.rectangle(combined, (bx,by), (bx+25, by+bh), (40,40,40), -1)
        vtop = int(by + (1 - vdisp/100.0) * bh); cv2.rectangle(combined, (bx+3,vtop), (bx+22,by+bh-3), (0,200,0), -1)
        cv2.putText(combined, f"{vdisp}%", (bx-5, by+bh+18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240,240,240), 2)
        cv2.putText(combined, status, (10, combined.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        times.append(time.time())
        if len(times)>1:
            fps = len(times)/(times[-1]-times[0]+1e-6); cv2.putText(combined, f"FPS:{fps:.1f}", (w-130,26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
        cv2.imshow("🎧 Virtual DJ – Compact (q to quit)", combined)

        if (cv2.waitKey(1) & 0xFF) == ord('q'): break
        time.sleep(0.002)

finally:
    audio_q.put(("exit", None))
    cap.release(); cv2.destroyAllWindows()
    try: pygame.mixer.quit()
    except: pass
    hands.close()
