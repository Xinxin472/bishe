"""
Emergency-LLM 微调API
基于 LLaMA-Factory 后端的微调接口
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import subprocess
import json
import os
import time
import threading
import random  # 必须引入 random 用于生成端口
from typing import Dict, Any, Optional
import logging

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder='static')
CORS(app)

# 全局变量存储训练状态
training_status = {
    'status': 'idle',  # idle, training, completed, error
    'task_id': None,
    'epoch': 0,
    'step': 0,
    'total_steps': 0,
    'loss': 0.0,
    'learning_rate': 0.0,
    'progress': 0.0,
    'logs': [],
    'error': None,
    'process': None
}

# 配置文件路径
CONFIG_DIR = 'configs'
OUTPUT_DIR = 'saves'
os.makedirs(CONFIG_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def clean_path(path: str) -> str:
    """清理路径字符串"""
    if not path:
        return path
    path = path.strip()
    path = path.strip('"').strip("'")
    path = path.rstrip('/')
    return path


def convert_config_to_cli_args(config: Dict[str, Any]) -> list:
    """将前端配置转换为LLaMA-Factory命令行参数"""
    args = ['llamafactory-cli', 'train']
    
    # 模型配置
    if config.get('model_path') and config['model_path'].strip():
        model_path = clean_path(config['model_path'])
        args.extend(['--model_name_or_path', model_path])
    elif config.get('model_name') and config['model_name'] != 'custom':
        model_name = clean_path(config['model_name'])
        args.extend(['--model_name_or_path', model_name])
    
    # 微调类型
    if config.get('finetuning_type'):
        args.extend(['--finetuning_type', config['finetuning_type']])
    
    # 数据集配置
    if config.get('dataset'):
        if isinstance(config['dataset'], list):
            datasets = [d.strip() for d in config['dataset'] if d.strip()]
            args.extend(['--dataset', ','.join(datasets)])
        else:
            args.extend(['--dataset', config['dataset'].strip()])
    
    if config.get('dataset_dir'):
        dataset_dir = clean_path(config['dataset_dir'])
        args.extend(['--dataset_dir', dataset_dir])
    
    # 训练阶段
    if config.get('training_stage'):
        args.extend(['--stage', config['training_stage']])
    
    # 基础训练参数
    if config.get('learning_rate'):
        args.extend(['--learning_rate', str(config['learning_rate'])])
    
    if config.get('num_train_epochs'):
        args.extend(['--num_train_epochs', str(config['num_train_epochs'])])
    
    if config.get('max_grad_norm'):
        args.extend(['--max_grad_norm', str(config['max_grad_norm'])])
    
    if config.get('cutoff_len'):
        args.extend(['--cutoff_len', str(config['cutoff_len'])])
    
    if config.get('batch_size'):
        args.extend(['--per_device_train_batch_size', str(config['batch_size'])])
    
    if config.get('gradient_accumulation_steps'):
        args.extend(['--gradient_accumulation_steps', str(config['gradient_accumulation_steps'])])
    
    if config.get('val_size') and config['val_size'] > 0:
        args.extend(['--val_size', str(config['val_size'])])
    
    if config.get('lr_scheduler_type'):
        args.extend(['--lr_scheduler_type', config['lr_scheduler_type']])
    
    # 计算精度
    if config.get('compute_type'):
        if config['compute_type'] == 'bf16':
            args.append('--bf16')
        elif config['compute_type'] == 'fp16':
            args.append('--fp16')
    
    # 量化配置
    if config.get('quantization_bit') and config['quantization_bit'] != 'none':
        args.extend(['--quantization_bit', config['quantization_bit']])
    
    # Template
    if config.get('template'):
        args.extend(['--template', config['template']])
    
    # LoRA配置
    if config.get('finetuning_type') == 'lora':
        if config.get('lora_rank'):
            args.extend(['--lora_rank', str(config['lora_rank'])])
        if config.get('lora_alpha'):
            args.extend(['--lora_alpha', str(config['lora_alpha'])])
        if config.get('lora_dropout'):
            args.extend(['--lora_dropout', str(config['lora_dropout'])])
        if config.get('lora_target'):
            args.extend(['--lora_target', config['lora_target']])
        if config.get('use_rslora'):
            args.append('--use_rslora')
        if config.get('use_dora'):
            args.append('--use_dora')
    
    # 高级选项
    if config.get('logging_steps'):
        args.extend(['--logging_steps', str(config['logging_steps'])])
    
    if config.get('save_steps'):
        args.extend(['--save_steps', str(config['save_steps'])])
    
    if config.get('warmup_steps'):
        args.extend(['--warmup_steps', str(config['warmup_steps'])])
    
    if config.get('output_dir'):
        output_dir = clean_path(config['output_dir'])
        args.extend(['--output_dir', output_dir])
    else:
        args.extend(['--output_dir', os.path.join(OUTPUT_DIR, f'train_{int(time.time())}')])
    
    # DeepSpeed
    if config.get('ds_stage') and config['ds_stage'] != 'none':
        args.extend(['--deepspeed', f'ds_z{config["ds_stage"]}_config.json'])
        if config.get('ds_offload'):
            args.append('--deepspeed_offload')
    
    # 报告工具
    if config.get('report_to') and config['report_to'] != 'none':
        args.extend(['--report_to', config['report_to']])
    
    # 布尔选项
    if config.get('packing'):
        args.append('--packing')
    if config.get('train_on_prompt'):
        args.append('--train_on_prompt')
    if config.get('resize_vocab'):
        args.append('--resize_vocab')
    
    # 添加其他必要参数
    args.append('--do_train')
    args.extend(['--overwrite_output_dir', 'True'])
    
    return args


def parse_training_log(line: str) -> Optional[Dict[str, Any]]:
    """解析训练日志"""
    try:
        result = {}
        # 方法1: JSON
        if 'loss' in line.lower() and '{' in line and '}' in line:
            start_idx = line.find('{')
            end_idx = line.rfind('}') + 1
            if start_idx != -1 and end_idx > start_idx:
                json_str = line[start_idx:end_idx]
                try:
                    data = json.loads(json_str)
                except json.JSONDecodeError:
                    try:
                        json_str = json_str.replace("'", '"')
                        data = json.loads(json_str)
                    except:
                        data = None
                
                if data:
                    if 'loss' in data: result['loss'] = float(data['loss'])
                    if 'epoch' in data: result['epoch'] = float(data['epoch'])
                    if 'step' in data: result['step'] = int(data['step'])
                    elif 'global_step' in data: result['step'] = int(data['global_step'])
                    if 'learning_rate' in data: result['learning_rate'] = float(data['learning_rate'])
        
        # 方法2: 进度条
        if '%|' in line:
            import re
            match = re.search(r'(\d+)%', line)
            if match:
                result['progress'] = int(match.group(1)) / 100.0
            match = re.search(r'(\d+)/(\d+)', line)
            if match:
                result['step'] = int(match.group(1))
                result['total_steps'] = int(match.group(2))
                if result['total_steps'] > 0:
                    result['progress'] = result['step'] / result['total_steps']
        
        return result if result else None
    except Exception as e:
        logger.error(f"解析日志失败: {e}")
        return None


def monitor_training_process(process: subprocess.Popen, task_id: str):
    """监控训练进程"""
    global training_status
    try:
        # 读取进程输出
        for line in iter(process.stdout.readline, b''):
            if line:
                decoded_line = line.decode('utf-8').strip()
                logger.info(decoded_line)
                training_status['logs'].append(decoded_line)
                if len(training_status['logs']) > 50:
                    training_status['logs'].pop(0)
                
                parsed = parse_training_log(decoded_line)
                if parsed:
                    if 'loss' in parsed: training_status['loss'] = parsed['loss']
                    if 'epoch' in parsed: training_status['epoch'] = parsed['epoch']
                    if 'step' in parsed: training_status['step'] = parsed['step']
                    if 'progress' in parsed: training_status['progress'] = parsed['progress']
                    if 'learning_rate' in parsed: training_status['learning_rate'] = parsed['learning_rate']
        
        return_code = process.wait()
        if return_code == 0:
            training_status['status'] = 'completed'
            training_status['progress'] = 1.0
            training_status['logs'].append("✅ 训练成功完成！")
        else:
            training_status['status'] = 'error'
            training_status['error'] = f"训练进程异常退出，返回码: {return_code}"
            training_status['logs'].append(f"❌ 训练失败：{training_status['error']}")
            
    except Exception as e:
        training_status['status'] = 'error'
        training_status['error'] = str(e)
        training_status['logs'].append(f"❌ 监控异常：{str(e)}")
    finally:
        training_status['process'] = None


@app.route('/')
def index():
    return send_from_directory('static', 'finetune.html')


@app.route('/api/train/start', methods=['POST'])
def start_training():
    """开始训练 (包含核心修复逻辑)"""
    global training_status
    
    if training_status['status'] == 'training':
        return jsonify({'error': '已有训练任务在进行中'}), 400
    
    try:
        config = request.json
        logger.info(f"收到训练请求: {json.dumps(config, indent=2, ensure_ascii=False)}")
        
        if not config.get('model_name') and not config.get('model_path'):
            return jsonify({'error': '必须指定模型名称或路径'}), 400
        if not config.get('dataset'):
            return jsonify({'error': '必须指定数据集'}), 400
        
        task_id = f"train_{int(time.time())}"
        config_path = os.path.join(CONFIG_DIR, f'{task_id}.json')
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        cli_args = convert_config_to_cli_args(config)
        
        actual_model = config.get('model_path') or config.get('model_name')
        
        training_status = {
            'status': 'training',
            'task_id': task_id,
            'epoch': 0,
            'step': 0,
            'total_steps': 0,
            'loss': 0.0,
            'learning_rate': 0.0,
            'progress': 0.0,
            'logs': [
                f"🚀 任务ID: {task_id}",
                f"📝 模型: {actual_model}",
                f"⚙️  命令行: {' '.join(cli_args)}"
            ],
            'error': None,
            'process': None
        }
        
        # =========================================================
        # 核心修复: 解决设备映射冲突 (Problem 2)
        # =========================================================
        env = os.environ.copy()
        
        # 1. 强制关闭缓冲，防止卡死假象
        env['PYTHONUNBUFFERED'] = '1'
        
        # 2. 设置显卡 (默认卡1)
        cuda_device = str(config.get('cuda_device', '1'))
        
        # 3. 强制重置分布式环境
        # 当指定单卡时，必须将 WORLD_SIZE 设为 1，防止底层库去寻找其他节点导致挂起
        env['CUDA_VISIBLE_DEVICES'] = cuda_device
        env['WORLD_SIZE'] = '1'
        env['RANK'] = '0'
        env['LOCAL_RANK'] = '0'
        env['MASTER_ADDR'] = '127.0.0.1'
        env['MASTER_PORT'] = str(random.randint(20000, 29999))  # 随机端口避免冲突
        
        logger.info(f"环境配置: GPU={cuda_device}, PORT={env['MASTER_PORT']}")
        training_status['logs'].append(f"✅ 环境重置: 强制单卡模式 (GPU {cuda_device})")
        # =========================================================
        
        try:
            process = subprocess.Popen(
                cli_args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,  # 关键: 无缓冲
                env=env,
                start_new_session=True
            )
        except Exception as e:
            logger.error(f"启动失败: {e}")
            return jsonify({'error': f'无法启动: {str(e)}'}), 500
        
        training_status['process'] = process
        
        monitor_thread = threading.Thread(target=monitor_training_process, args=(process, task_id))
        monitor_thread.daemon = True
        monitor_thread.start()
        
        return jsonify({'success': True, 'task_id': task_id, 'message': '训练已启动'})
        
    except Exception as e:
        logger.error(f"启动异常: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/train/stop', methods=['POST'])
def stop_training():
    global training_status
    try:
        if training_status['status'] != 'training':
            return jsonify({'error': '没有正在进行的训练'}), 400
        
        process = training_status.get('process')
        if process:
            process.terminate()
            process.wait(timeout=10)
        
        training_status['status'] = 'idle'
        training_status['logs'].append("训练已被用户停止")
        return jsonify({'success': True, 'message': '训练已停止'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/gpu/status', methods=['GET'])
def get_gpu_status():
    try:
        gpu_info = {'available': False, 'device_count': 0, 'devices': []}
        try:
            import torch
            gpu_info['available'] = torch.cuda.is_available()
            gpu_info['device_count'] = torch.cuda.device_count()
            for i in range(gpu_info['device_count']):
                try:
                    torch.cuda.set_device(i)
                    mem_alloc = torch.cuda.memory_allocated(i) / 1024**3
                    mem_res = torch.cuda.memory_reserved(i) / 1024**3
                    gpu_info['devices'].append({
                        'id': i,
                        'name': torch.cuda.get_device_name(i),
                        'memory_allocated_gb': round(mem_alloc, 2),
                        'memory_reserved_gb': round(mem_res, 2)
                    })
                except:
                    gpu_info['devices'].append({'id': i, 'name': 'Unknown', 'error': 'Access failed'})
        except ImportError:
            gpu_info['error'] = 'PyTorch not installed'
        return jsonify(gpu_info)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/train/status', methods=['GET'])
def get_training_status():
    status_copy = training_status.copy()
    status_copy.pop('process', None)
    if len(status_copy['logs']) > 10:
        status_copy['logs'] = status_copy['logs'][-10:]
    return jsonify(status_copy)


@app.route('/api/export', methods=['POST'])
def export_model():
    try:
        config = request.json
        if not config.get('checkpoint_path') or not config.get('export_path'):
            return jsonify({'error': '缺少路径参数'}), 400
        
        checkpoint_path = clean_path(config['checkpoint_path'])
        export_path = clean_path(config['export_path'])
        
        args = ['llamafactory-cli', 'export']
        adapter_config_path = os.path.join(checkpoint_path, 'adapter_config.json')
        
        if os.path.exists(adapter_config_path):
            with open(adapter_config_path, 'r', encoding='utf-8') as f:
                adapter_data = json.load(f)
                base_path = config.get('base_model_path') or adapter_data.get('base_model_name_or_path')
                args.extend(['--model_name_or_path', clean_path(base_path)])
                args.extend(['--adapter_name_or_path', checkpoint_path])
        else:
            args.extend(['--model_name_or_path', checkpoint_path])
            
        args.extend(['--export_dir', export_path])
        args.extend(['--export_device', config.get('export_device', 'auto')])
        
        result = subprocess.run(args, capture_output=True, text=True, timeout=3600)
        
        if result.returncode == 0:
            return jsonify({'success': True, 'output': result.stdout})
        else:
            return jsonify({'error': '导出失败', 'details': result.stderr}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/datasets', methods=['GET'])
def list_datasets():
    try:
        dataset_dir = request.args.get('dataset_dir', './data')
        dataset_dir = clean_path(dataset_dir)
        info_path = os.path.join(dataset_dir, 'dataset_info.json')
        
        if os.path.exists(info_path):
            with open(info_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            datasets = [{'name': k, 'file_name': v.get('file_name', '')} for k, v in data.items()]
            return jsonify({'success': True, 'datasets': datasets})
        else:
            return jsonify({'success': False, 'message': '未找到 dataset_info.json'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/config/save', methods=['POST'])
def save_config():
    try:
        config = request.json
        name = config.get('config_name', f'config_{int(time.time())}')
        with open(os.path.join(CONFIG_DIR, f'{name}.json'), 'w') as f:
            json.dump(config, f, indent=2)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/config/list', methods=['GET'])
def list_configs():
    try:
        configs = [f[:-5] for f in os.listdir(CONFIG_DIR) if f.endswith('.json')]
        return jsonify({'success': True, 'configs': configs})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    if os.environ.get('WERKZEUG_RUN_MAIN') == 'true':
        print(f"Server: http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)