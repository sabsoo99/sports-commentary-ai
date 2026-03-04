import 'dart:async';
import 'dart:convert';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  bool _isProcessing = false;
  String? _taskId;
  Timer? _pollingTimer;
  bool _isPolling = false;
  int _pollingCount = 0;

  String _resultText = '';
  String _commentaryText = '';
  PlatformFile? _selectedFile;

  // 选择视频文件
  Future<void> _pickVideo() async {
    try {
      FilePickerResult? result = await FilePicker.platform.pickFiles(
        type: FileType.video,
        allowMultiple: false,
      );

      if (result != null && result.files.isNotEmpty) {
        setState(() {
          _selectedFile = result.files.first;
          _resultText = '✅ 已选择视频文件: ${_selectedFile!.name}';
          _commentaryText = '';
        });
      }
    } catch (e) {
      setState(() {
        _resultText = '❌ 选择文件失败: ${e.toString()}';
      });
    }
  }

  // 上传视频到后端 - Web兼容版
  Future<String?> _uploadVideo() async {
    if (_selectedFile == null) {
      setState(() {
        _resultText = '❌ 请先选择视频文件';
      });
      return null;
    }

    setState(() {
      _isProcessing = true;
      _resultText = '📤 正在上传视频...';
    });

    try {
      var request = http.MultipartRequest(
        'POST',
        Uri.parse('http://localhost:8000/api/v1/upload'),
      );

      // Web兼容的文件上传
      if (_selectedFile!.bytes != null) {
        // Web平台：使用字节数据
        request.files.add(http.MultipartFile.fromBytes(
          'file',
          _selectedFile!.bytes!,
          filename: _selectedFile!.name,
        ));
      } else if (_selectedFile!.path != null) {
        // 桌面/移动平台：使用文件路径
        request.files.add(await http.MultipartFile.fromPath(
          'file',
          _selectedFile!.path!,
        ));
      } else {
        throw Exception('无法获取文件数据');
      }

      // 发送请求（在添加文件之后！）
      var response = await request.send();
      var responseData = await response.stream.bytesToString();
      var jsonResponse = jsonDecode(responseData);

      if (response.statusCode == 201) {
        setState(() {
          _resultText = '✅ 视频上传成功！\n任务ID: ${jsonResponse['task_id']}';
        });
        return jsonResponse['task_id'];
      } else {
        throw Exception('上传失败: ${response.statusCode} $responseData');
      }
    } catch (e) {
      setState(() {
        _isProcessing = false;
        _resultText = '❌ 上传失败: ${e.toString()}';
      });
      return null;
    }
  }

  // 触发AI分析 - 修复版：正确处理202状态码 + 自动轮询
  Future<void> _triggerAIAnalysis(String taskId) async {
    setState(() {
      _resultText = '🧠 启动AI分析流水线...\n任务ID: $taskId';
    });

    try {
      final response = await http.post(
        Uri.parse('http://localhost:8000/api/v1/tasks/$taskId/analyze-ai'),
        headers: {'Content-Type': 'application/json'},
      );

      if (response.statusCode == 200) {
        // 200 OK: 立即完成
        final result = jsonDecode(response.body);
        setState(() {
          _isProcessing = false;
          _resultText = '🎉 AI分析完成！\n任务ID: $taskId';
          _commentaryText =
              result['commentary'] ?? result['message'] ?? 'AI解说生成成功！';
        });
      } else if (response.statusCode == 202) {
        // 202 Accepted: 后台处理中，开始轮询
        setState(() {
          _resultText = '✅ AI分析已开始！\n任务ID: $taskId\n状态: 正在后台处理中...\n\n自动轮询已启动，请稍候...';
          _commentaryText = 'AI分析正在进行中，系统将自动刷新结果。';
          _isProcessing = false;
        });
        
        // 开始轮询任务状态
        _startPollingTaskStatus(taskId);
      } else {
        throw Exception('AI分析失败: ${response.statusCode} ${response.body}');
      }
    } catch (e) {
      setState(() {
        _isProcessing = false;
        _resultText = '❌ AI分析失败\n错误: ${e.toString()}';
      });
    }
  }

  // 开始轮询任务状态
  void _startPollingTaskStatus(String taskId) {
    // 停止现有的轮询
    _stopPolling();
    
    setState(() {
      _taskId = taskId;
      _isPolling = true;
      _pollingCount = 0;
    });
    
    // 每5秒轮询一次
    _pollingTimer = Timer.periodic(const Duration(seconds: 5), (timer) async {
      await _pollTaskStatus(taskId);
    });
    
    // 立即执行第一次轮询
    _pollTaskStatus(taskId);
  }
  
  // 停止轮询
  void _stopPolling() {
    if (_pollingTimer != null) {
      _pollingTimer!.cancel();
      _pollingTimer = null;
    }
    if (mounted) {
      setState(() {
        _isPolling = false;
      });
    }
  }
  
  // 轮询任务状态 - 添加重试机制
  Future<void> _pollTaskStatus(String taskId) async {
    if (!mounted) return;
    
    setState(() {
      _pollingCount++;
      _resultText = '🔄 正在查询任务状态... (轮询 $_pollingCount次)\n任务ID: $taskId';
    });
    
    int retryCount = 0;
    const maxRetries = 3;
    
    while (retryCount < maxRetries) {
      try {
        final response = await http.get(
          Uri.parse('http://localhost:8000/api/v1/tasks/$taskId'),
        ).timeout(const Duration(seconds: 10));  // 10秒超时
        
        if (response.statusCode == 200) {
          final data = json.decode(response.body);
          if (data['status'] == 'completed') {
            _stopPolling();
            await _fetchAnalysisResult(taskId);
            return;
          }
          // 还在处理中，更新状态
          if (mounted) {
            setState(() {
              _resultText = '⏳ 任务状态: ${data['status']}\n任务ID: $taskId\n轮询次数: $_pollingCount';
            });
          }
          return;  // 成功，退出循环
        } else {
          retryCount++;
          if (retryCount < maxRetries) {
            // 指数退避：1s, 2s, 3s
            int waitSeconds = retryCount;
            setState(() {
              _resultText = '⚠️ 请求失败，${waitSeconds}秒后重试 ($retryCount/$maxRetries)\n任务ID: $taskId';
            });
            await Future.delayed(Duration(seconds: waitSeconds));
          }
        }
      } catch (e) {
        retryCount++;
        if (retryCount < maxRetries) {
          int waitSeconds = retryCount;
          setState(() {
            _resultText = '⚠️ 连接异常，${waitSeconds}秒后重试 ($retryCount/$maxRetries)\n错误: $e';
          });
          await Future.delayed(Duration(seconds: waitSeconds));
        } else {
          // 3次都失败
          _stopPolling();
          setState(() {
            _isProcessing = false;
            _resultText = '❌ 轮询失败，请稍后重试\n任务ID: $taskId\n错误: $e';
          });
        }
      }
    }
  }
  
  // 获取分析结果
  Future<void> _fetchAnalysisResult(String taskId) async {
    try {
      final response = await http.get(
        Uri.parse('http://localhost:8000/api/v1/tasks/$taskId'),
      );
      
      if (response.statusCode == 200) {
        final result = jsonDecode(response.body);
        
        // 解析动作数据
        String formattedCommentary = '';
        List<dynamic> actions = [];
        
        if (result['analysis'] != null && result['analysis']['actions'] != null) {
          actions = result['analysis']['actions'];
        } else if (result['actions'] != null) {
          actions = result['actions'];
        }
        
        // 格式化动作解说
        if (actions.isNotEmpty) {
          formattedCommentary = '🏀 比赛精彩瞬间：\n\n';
          for (var action in actions) {
            String actionType = action['action_type'] ?? 'unknown';
            String commentary = action['commentary'] ?? '';
            double timestamp = (action['timestamp'] ?? 0).toDouble();
            
            // 动作类型图标映射
            String icon = _getActionIcon(actionType);
            
            // 格式化时间（秒 -> MM:SS）
            int minutes = timestamp ~/ 60;
            int seconds = (timestamp % 60).toInt();
            String timeStr = '${minutes.toString().padLeft(2, '0')}:${seconds.toString().padLeft(2, '0')}';
            
            formattedCommentary += '$icon [$timeStr] $commentary\n\n';
          }
        } else {
          formattedCommentary = result['analysis']?['commentary'] ?? 
                                result['commentary'] ?? 
                                'AI解说生成成功！';
        }
        
        setState(() {
          _isProcessing = false;
          _resultText = '🎉 AI分析完成！\n任务ID: $taskId';
          _commentaryText = formattedCommentary;
        });
      } else {
        throw Exception('获取结果失败: ${response.statusCode}');
      }
    } catch (e) {
      setState(() {
        _isProcessing = false;
        _resultText = '✅ 任务已完成，但获取结果失败\n任务ID: $taskId\n错误: $e';
      });
    }
  }

  // 动作类型图标映射
  String _getActionIcon(String actionType) {
    switch (actionType) {
      case 'shoot':
        return '🎯';  // 投篮
      case 'pass':
        return '🤲';  // 传球
      case 'dribble':
        return '🕹️';  // 运球
      case 'rebound':
        return '🔄';  // 篮板
      case 'defense':
        return '🛡️';  // 防守
      case 'foul':
        return '⚠️';  // 犯规
      default:
        return '🏀';
    }
  }

  // 完整的分析流程
  Future<void> _startFullAnalysis() async {
    final taskId = await _uploadVideo();
    if (taskId != null) {
      await _triggerAIAnalysis(taskId);
    } else {
      setState(() {
        _isProcessing = false;
      });
    }
  }

  @override
  void dispose() {
    _stopPolling();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('🏀 体育解说AI'),
        centerTitle: true,
        elevation: 2,
        backgroundColor: Colors.blue[700],
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(20.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // 标题区域
            const SizedBox(height: 20),
            Container(
              padding: const EdgeInsets.all(20),
              decoration: BoxDecoration(
                color: Colors.blue[50],
                borderRadius: BorderRadius.circular(15),
              ),
              child: Column(
                children: [
                  const Icon(
                    Icons.sports_basketball,
                    size: 60,
                    color: Colors.blue,
                  ),
                  const SizedBox(height: 15),
                  Text(
                    '篮球比赛AI解说系统',
                    style: TextStyle(
                      fontSize: 24,
                      fontWeight: FontWeight.bold,
                      color: Colors.blue[800],
                    ),
                  ),
                  const SizedBox(height: 10),
                  Text(
                    '上传篮球比赛视频，自动生成AI解说',
                    style: TextStyle(
                      fontSize: 16,
                      color: Colors.blue[600],
                    ),
                  ),
                ],
              ),
            ),

            const SizedBox(height: 30),

            // 文件选择区域
            Card(
              elevation: 3,
              child: Padding(
                padding: const EdgeInsets.all(20),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      '1. 选择视频文件',
                      style: TextStyle(
                        fontSize: 18,
                        fontWeight: FontWeight.bold,
                        color: Colors.blue[700],
                      ),
                    ),
                    const SizedBox(height: 15),
                    Row(
                      children: [
                        Expanded(
                          child: Container(
                            padding: const EdgeInsets.all(15),
                            decoration: BoxDecoration(
                              color: Colors.grey[50],
                              borderRadius: BorderRadius.circular(10),
                              border: Border.all(color: Colors.grey[300]!),
                            ),
                            child: Text(
                              _selectedFile?.name ?? '未选择文件',
                              style: const TextStyle(fontSize: 14),
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                            ),
                          ),
                        ),
                        const SizedBox(width: 10),
                        ElevatedButton.icon(
                          onPressed: _isProcessing ? null : _pickVideo,
                          icon: const Icon(Icons.video_library),
                          label: const Text('选择视频'),
                          style: ElevatedButton.styleFrom(
                            padding: const EdgeInsets.symmetric(
                                horizontal: 20, vertical: 12),
                          ),
                        ),
                      ],
                    ),
                    if (_selectedFile == null)
                      Padding(
                        padding: const EdgeInsets.only(top: 10),
                        child: Row(
                          children: [
                            const Icon(Icons.info, size: 16, color: Colors.orange),
                            const SizedBox(width: 5),
                            Text(
                              '⚠️ 请先选择视频文件',
                              style:
                                  TextStyle(color: Colors.orange[700], fontSize: 14),
                            ),
                          ],
                        ),
                      ),
                  ],
                ),
              ),
            ),

            const SizedBox(height: 20),

            // 分析按钮区域
            Card(
              elevation: 3,
              child: Padding(
                padding: const EdgeInsets.all(20),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      '2. 开始AI分析',
                      style: TextStyle(
                        fontSize: 18,
                        fontWeight: FontWeight.bold,
                        color: Colors.blue[700],
                      ),
                    ),
                    const SizedBox(height: 15),
                    ElevatedButton.icon(
                      onPressed:
                          _isProcessing || _selectedFile == null ? null : _startFullAnalysis,
                      icon: _isProcessing
                          ? const SizedBox(
                              width: 16,
                              height: 16,
                              child: CircularProgressIndicator(
                                strokeWidth: 2,
                                valueColor:
                                    AlwaysStoppedAnimation<Color>(Colors.white),
                              ),
                            )
                          : const Icon(Icons.play_arrow),
                      label: Text(_isProcessing ? '分析中...' : '开始AI分析'),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: Colors.blue[700],
                        minimumSize: const Size(double.infinity, 50),
                        padding: const EdgeInsets.symmetric(
                            horizontal: 30, vertical: 15),
                      ),
                    ),
                  ],
                ),
              ),
            ),

            // 轮询状态显示
            if (_isPolling)
              Card(
                elevation: 3,
                color: Colors.blue[50],
                child: Padding(
                  padding: const EdgeInsets.all(15),
                  child: Row(
                    children: [
                      const CircularProgressIndicator(
                        strokeWidth: 2,
                        valueColor: AlwaysStoppedAnimation<Color>(Colors.blue),
                      ),
                      const SizedBox(width: 15),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              '🔄 自动轮询中...',
                              style: TextStyle(
                                fontWeight: FontWeight.bold,
                                color: Colors.blue[700],
                              ),
                            ),
                            Text(
                              '轮询次数: $_pollingCount',
                              style: const TextStyle(fontSize: 12),
                            ),
                          ],
                        ),
                      ),
                      IconButton(
                        icon: const Icon(Icons.stop, size: 20),
                        onPressed: _stopPolling,
                        tooltip: '停止轮询',
                      ),
                    ],
                  ),
                ),
              ),

            const SizedBox(height: 20),

            // 结果显示区域
            if (_resultText.isNotEmpty)
              Card(
                elevation: 3,
                child: Padding(
                  padding: const EdgeInsets.all(20),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        '3. 分析结果',
                        style: TextStyle(
                          fontSize: 18,
                          fontWeight: FontWeight.bold,
                          color: Colors.blue[700],
                        ),
                      ),
                      const SizedBox(height: 15),
                      Container(
                        padding: const EdgeInsets.all(15),
                        decoration: BoxDecoration(
                          color: Colors.grey[50],
                          borderRadius: BorderRadius.circular(10),
                          border: Border.all(color: Colors.grey[300]!),
                        ),
                        child: Text(
                          _resultText,
                          style: const TextStyle(fontSize: 14, height: 1.5),
                        ),
                      ),
                    ],
                  ),
                ),
              ),

            if (_commentaryText.isNotEmpty) ...[
              const SizedBox(height: 20),
              Card(
                elevation: 3,
                child: Padding(
                  padding: const EdgeInsets.all(20),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          const Icon(Icons.sports, color: Colors.green),
                          const SizedBox(width: 10),
                          Text(
                            '🏀 AI篮球解说',
                            style: TextStyle(
                              fontSize: 18,
                              fontWeight: FontWeight.bold,
                              color: Colors.green[700],
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 15),
                      Container(
                        padding: const EdgeInsets.all(15),
                        decoration: BoxDecoration(
                          color: Colors.green[50],
                          borderRadius: BorderRadius.circular(10),
                          border: Border.all(color: Colors.green[200]!),
                        ),
                        child: Text(
                          _commentaryText,
                          style: const TextStyle(
                            fontSize: 14,
                            height: 1.6,
                            fontStyle: FontStyle.italic,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ],

            const SizedBox(height: 40),
          ],
        ),
      ),
    );
  }
}
