from enum import Enum
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime


class BasketballAction(str, Enum):
    """篮球动作类别枚举"""
    SHOOT = "shoot"
    PASS = "pass"
    DRIBBLE = "dribble"
    REBOUND = "rebound"
    STEAL = "steal"
    BLOCK = "block"
    DEFENSE = "defense"
    CUT = "cut"
    SCREEN = "screen"
    PICK_AND_ROLL = "pick_and_roll"
    
    @classmethod
    def get_all_actions(cls) -> List[str]:
        return [action.value for action in cls]


@dataclass
class FrameData:
    """单帧数据"""
    frame_id: int
    timestamp: float
    player_positions: List[Tuple[float, float]]
    player_velocities: List[Tuple[float, float]]
    player_orientations: List[float]
    player_ids: List[int]
    ball_position: Tuple[float, float]
    ball_velocity: Tuple[float, float]
    ball_height: float
    game_clock: Optional[float] = None
    shot_clock: Optional[float] = None
    player_status: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        if not self.player_status:
            self.player_status = ['unknown'] * len(self.player_positions)


@dataclass
class ActionSequence:
    """动作序列（用于模型输入）"""
    sequence_id: str = ""
    frames: List[FrameData] = field(default_factory=list)
    sequence_length: int = 0
    video_id: Optional[str] = None
    start_frame: int = 0
    end_frame: int = 0
    player_focus: Optional[int] = None


@dataclass
class LabeledActionSequence(ActionSequence):
    """带标签的动作序列（用于训练）"""
    action_label: BasketballAction = field(default_factory=lambda: BasketballAction.SHOOT)
    confidence: float = 1.0
    annotated_by: str = "human"
    action_start_frame: int = 0
    action_end_frame: int = 0
    primary_player: Optional[int] = None
    secondary_player: Optional[int] = None


@dataclass
class RecognizedAction:
    """识别出的动作"""
    action_type: BasketballAction
    confidence: float
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    player_id: int
    player_position: Tuple[float, float]
    target_player_id: Optional[int] = None
    target_position: Optional[Tuple[float, float]] = None
    quality_score: Optional[float] = None
    description: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action_type.value,
            "confidence": self.confidence,
            "player_id": self.player_id,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "position": self.player_position,
            "target_player": self.target_player_id,
            "target_position": self.target_position,
            "quality": self.quality_score,
            "description": self.description
        }


@dataclass
class ActionRecognitionResult:
    """整个视频的动作识别结果"""
    video_id: str
    total_frames: int
    total_duration: float
    detected_actions: List[RecognizedAction] = field(default_factory=list)
    action_frequency: Dict[str, int] = field(default_factory=dict)
    processing_time: float = 0.0
    model_version: str = "1.0"
    timestamp: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        self.action_frequency = {}
        for action in self.detected_actions:
            action_type = action.action_type.value
            self.action_frequency[action_type] = self.action_frequency.get(action_type, 0) + 1
    
    def get_actions_by_player(self, player_id: int) -> List[RecognizedAction]:
        return [action for action in self.detected_actions if action.player_id == player_id]
    
    def get_actions_by_type(self, action_type: BasketballAction) -> List[RecognizedAction]:
        return [action for action in self.detected_actions if action.action_type == action_type]


# 数据库模型（简化版，避免导入问题）
try:
    from sqlalchemy import Column, Integer, String, Float, Text, DateTime, ForeignKey, JSON
    from sqlalchemy.orm import relationship
    from sqlalchemy.ext.declarative import declarative_base
    
    Base = declarative_base()
    
    class DBActionRecognition(Base):
        """动作识别结果数据库模型"""
        __tablename__ = 'action_recognitions'
        
        id = Column(Integer, primary_key=True, autoincrement=True)
        video_task_id = Column(Integer, ForeignKey('video_tasks.id'), nullable=False)
        action_type = Column(String(50), nullable=False)
        confidence = Column(Float, nullable=False)
        start_frame = Column(Integer, nullable=False)
        end_frame = Column(Integer, nullable=False)
        start_time = Column(Float, nullable=False)
        end_time = Column(Float, nullable=False)
        player_id = Column(Integer, nullable=False)
        player_position_x = Column(Float)
        player_position_y = Column(Float)
        target_player_id = Column(Integer, nullable=True)
        target_position_x = Column(Float, nullable=True)
        target_position_y = Column(Float, nullable=True)
        quality_score = Column(Float, nullable=True)
        description = Column(Text, nullable=True)
        features = Column(JSON, nullable=True)
        created_at = Column(DateTime, default=datetime.now)
        updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)
        
        def to_recognized_action(self) -> RecognizedAction:
            return RecognizedAction(
                action_type=BasketballAction(self.action_type),
                confidence=self.confidence,
                start_frame=self.start_frame,
                end_frame=self.end_frame,
                start_time=self.start_time,
                end_time=self.end_time,
                player_id=self.player_id,
                player_position=(self.player_position_x, self.player_position_y),
                target_player_id=self.target_player_id,
                target_position=(
                    self.target_position_x, 
                    self.target_position_y
                ) if self.target_position_x is not None else None,
                quality_score=self.quality_score,
                description=self.description
            )
    
    print("✅ 数据库模型导入成功（可选）")
    
except ImportError as e:
    print(f"⚠️  数据库模型导入失败（可选）: {e}")
    DBActionRecognition = None
