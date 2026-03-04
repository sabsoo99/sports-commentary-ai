-- 修改detection_results表，为created_at添加默认值
ALTER TABLE detection_results 
MODIFY COLUMN created_at DATETIME DEFAULT CURRENT_TIMESTAMP;

-- 验证修改
DESCRIBE detection_results;
