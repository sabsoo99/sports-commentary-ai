"""
ByteTrack跟踪器封装 - 完全兼容video_processor接口
"""
import numpy as np
from boxmot import ByteTrack

class ByteTrackTracker:
    
    def __init__(self, device='cpu'):
        self.device = device
        self.tracker = ByteTrack(
            track_thresh=0.5,
            match_thresh=0.8,
            track_buffer=30,
            frame_rate=30
        )
        print(f"[ByteTrack] 跟踪器初始化完成，设备: {device}")
    
    def update(self, detections, frame=None, frame_idx=None):
        if not detections:
            return []
        
        dets_list = []
        for det in detections:
            if isinstance(det, dict):
                bbox = det.get('bbox', [0, 0, 0, 0])
                if len(bbox) >= 4:
                    x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                    conf = float(det.get('confidence', 0.5))
                    cls_id = int(det.get('class_id', 0))
                    dets_list.append([x1, y1, x2, y2, conf, cls_id])
        
        if not dets_list:
            return []
        
        dets_np = np.array(dets_list, dtype=np.float32)
        
        try:
            tracks = self.tracker.update(dets_np, frame)
            
            tracked_objects = []
            if tracks is not None and len(tracks) > 0:
                for track in tracks:
                    if len(track) >= 6:
                        x1, y1, x2, y2 = track[0], track[1], track[2], track[3]
                        track_id = int(track[4])
                        conf = float(track[5])
                        cls_id = int(track[6]) if len(track) > 6 else 0
                        
                        class DetectionMock:
                            def __init__(self, x1, y1, x2, y2, conf, cls_id):
                                self.points = np.array([[x1, y1], [x2, y2]])
                                self.scores = np.array([conf])  # ✅ 添加scores属性
                                self.data = {
                                    'bbox': [x1, y1, x2, y2],
                                    'track_id': track_id,
                                    'confidence': conf,
                                    'class_id': cls_id
                                }
                                self.label = cls_id
                                self.score = conf
                        
                        class TrackMock:
                            def __init__(self, x1, y1, x2, y2, track_id, conf, cls_id):
                                self.id = track_id
                                self.last_detection = DetectionMock(x1, y1, x2, y2, conf, cls_id)
                                self.age = 1
                                self.hit_counter = 1
                                self.label = cls_id
                        
                        tracked_objects.append(TrackMock(x1, y1, x2, y2, track_id, conf, cls_id))
            
            return tracked_objects
        except Exception as e:
            print(f"⚠️ ByteTrack更新失败: {e}")
            return []

class BasketballTracker(ByteTrackTracker):
    """篮球专用跟踪器"""
    def __init__(self, device='cpu'):
        super().__init__(device)
        print(f"[BasketballTracker] ByteTrack篮球跟踪器初始化完成，设备: {device}")
