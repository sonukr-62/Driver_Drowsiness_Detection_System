"""
NTHU-DDD (National Tsing Hua University – Driver Drowsiness Detection) Dataset Handler

Dataset structure expected:
  NTHU_DDD/
    Training_Evaluation_Dataset/
      fold1/ ... fold5/
        {subject_id}/
          {glasses|no_glasses|night_glasses|night_no_glasses}/
            0/   ← Alert frames
            1/   ← Mild drowsy frames
            2/   ← Severe drowsy frames (eyes closing, nodding)
            3/   ← Yawning frames

Multi-class labels (as per NTHU-DDD paper):
  0 = Alert
  1 = Eye drowsiness (PERCLOS-based)
  2 = Head nodding drowsiness
  3 = Yawning drowsiness

Reference: Weng C-H, Lai Y-H, Lai S-H. (2016).
"Driver Drowsiness Detection via a Hierarchical Temporal Deep Belief Network."
ECCV 2016 Workshops.
"""

import os
import cv2
import numpy as np
from pathlib import Path


class NTHUDDDLoader:
    """
    Loader and preprocessor for the NTHU-DDD Multi-Class dataset.
    
    This class handles loading frames, applying NTHU-DDD annotation conventions,
    and providing batches for model training/evaluation.
    """

    # NTHU-DDD multi-class label mapping
    LABELS = {
        0: 'Alert',
        1: 'Eye Drowsiness',
        2: 'Head Nodding',
        3: 'Yawning'
    }

    # Condition subfolders in NTHU-DDD
    CONDITIONS = ['no_glasses', 'glasses', 'night_no_glasses', 'night_glasses', 'sunglasses']

    def __init__(self, root_dir: str, img_size=(64, 64)):
        self.root_dir = Path(root_dir)
        self.img_size = img_size
        self.samples = []   # List of (frame_path, label)
        self.class_counts = {i: 0 for i in range(4)}

    def scan(self):
        """Walk the NTHU-DDD directory tree and collect (path, label) pairs."""
        self.samples = []
        self.class_counts = {i: 0 for i in range(4)}

        for fold in sorted(self.root_dir.glob('fold*')):
            for subject in sorted(fold.iterdir()):
                if not subject.is_dir():
                    continue
                for condition in self.CONDITIONS:
                    cond_dir = subject / condition
                    if not cond_dir.exists():
                        continue
                    # Class folders: 0, 1, 2, 3
                    for label_str in ['0', '1', '2', '3']:
                        label_dir = cond_dir / label_str
                        if not label_dir.exists():
                            continue
                        label = int(label_str)
                        for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp'):
                            for img_path in sorted(label_dir.glob(ext)):
                                self.samples.append((str(img_path), label))
                                self.class_counts[label] += 1

        print(f"[NTHU-DDD] Loaded {len(self.samples)} samples:")
        for label, count in self.class_counts.items():
            print(f"  Class {label} ({self.LABELS[label]}): {count} frames")
        return self

    def load_frame(self, path: str) -> np.ndarray:
        """Load and preprocess a single frame."""
        frame = cv2.imread(path)
        if frame is None:
            return np.zeros((*self.img_size, 3), dtype=np.float32)
        frame = cv2.resize(frame, self.img_size)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame.astype(np.float32) / 255.0
        return frame

    def get_batch(self, indices):
        """Return a batch of (frames, labels) for the given sample indices."""
        frames, labels = [], []
        for i in indices:
            path, label = self.samples[i]
            frames.append(self.load_frame(path))
            labels.append(label)
        return np.stack(frames), np.array(labels)

    def summary(self):
        """Print dataset summary statistics."""
        total = len(self.samples)
        print(f"\n{'='*50}")
        print(f"NTHU-DDD Dataset Summary")
        print(f"{'='*50}")
        print(f"Total samples : {total}")
        for label, count in self.class_counts.items():
            pct = (count / total * 100) if total > 0 else 0
            bar = '█' * int(pct / 2)
            print(f"  {self.LABELS[label]:20s}: {count:5d} ({pct:5.1f}%) {bar}")
        print(f"{'='*50}\n")


def compute_perclos(frame_labels: list, window: int = 30, threshold: float = 0.35) -> list:
    """
    Compute PERCLOS metric over a sequence of eye-state labels.
    
    PERCLOS (PERcentage of eyelid CLOSure) is the standard metric used
    in NTHU-DDD evaluation. It measures the proportion of time the eyes
    are more than 80% closed within a rolling time window.
    
    Args:
        frame_labels: List of 0/1 (0=open, 1=closed) eye states per frame
        window: Window size in frames (default 30 = 1 second at 30fps)
        threshold: PERCLOS threshold for drowsiness (default 0.35)
    
    Returns:
        List of PERCLOS values, one per frame (starting from window-th frame)
    """
    perclos_values = []
    for i in range(len(frame_labels)):
        start = max(0, i - window + 1)
        window_labels = frame_labels[start:i + 1]
        perclos = sum(window_labels) / len(window_labels)
        perclos_values.append(perclos)
    return perclos_values


def calculate_ear_from_landmarks(landmarks):
    """
    Eye Aspect Ratio from 6 eye landmark points (Soukupová & Čech 2016).
    
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    
    Used to detect eye closure in NTHU-DDD frame analysis.
    """
    def dist(a, b):
        return np.linalg.norm(np.array(a) - np.array(b))
    
    p1, p2, p3, p4, p5, p6 = landmarks
    ear = (dist(p2, p6) + dist(p3, p5)) / (2.0 * dist(p1, p4))
    return ear


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        loader = NTHUDDDLoader(sys.argv[1])
        loader.scan().summary()
    else:
        print("Usage: python dataset.py /path/to/NTHU_DDD/")
        print("Demo mode: simulating dataset statistics...")
        # Demo without actual data
        demo = NTHUDDDLoader('./demo_data')
        demo.class_counts = {0: 1200, 1: 480, 2: 320, 3: 400}
        demo.samples = [('demo', i % 4) for i in range(2400)]
        demo.summary()
