USE sports_ai;

-- 添加缺失字段到video_frames表
ALTER TABLE video_frames 
ADD COLUMN frame_index INT NULL AFTER analysis_id,
ADD COLUMN frame_filename VARCHAR(255) NULL AFTER frame_path,
ADD COLUMN is_keyframe BOOLEAN DEFAULT TRUE AFTER frame_filename,
ADD COLUMN detection_data JSON NULL AFTER is_keyframe,
ADD COLUMN tracking_data JSON NULL AFTER detection_data,
ADD COLUMN action_data JSON NULL AFTER tracking_data;

-- 查看更新后的表结构
DESCRIBE video_frames;
