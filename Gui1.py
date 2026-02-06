import tkinter as tk
from tkinter import filedialog, ttk, messagebox, simpledialog
import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO
import serial
import serial.tools.list_ports
import threading
import time
import json
import os
import sys

# ---------------------- 全局配置 & 工具函数 ----------------------
# 创建配置文件保存目录，避免文件保存失败
CONFIG_DIR = "arm_configs"
if not os.path.exists(CONFIG_DIR):
    os.makedirs(CONFIG_DIR)

# 机械臂轨迹配置文件
TRAJ_FILE = os.path.join(CONFIG_DIR, "arm_trajectories.json")
# 坐标-轨迹绑定配置文件（自动保存，关闭不丢失）
COOR_TRAJ_BIND_FILE = os.path.join(CONFIG_DIR, "coor_traj_bind.json")

# 角度夹逼函数（舵机0-180°）
def clamp(n, min_val, max_val):
    return max(min_val, min(n, max_val))

# 坐标匹配夹逼函数（用于阈值判断）
def coor_clamp(n, center, threshold):
    return center - threshold <= n <= center + threshold

# 安全的串口写入函数
def safe_ser_write(ser, cmd):
    """串口安全写入，避免断开后崩溃"""
    try:
        if ser and ser.is_open:
            ser.write(cmd.encode('utf-8'))
        return True
    except Exception:
        return False

class YOLOv8ArmController:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLOv8检测+自定义坐标+ESP32机械臂 - 坐标整数稳定触发版（可调时长+手自分离）")
        self.root.geometry("1400x800")
        self.root.resizable(True, True)

        # ====================== 1. YOLOv8目标检测核心变量 ======================
        self.yolo_model = None
        self.detection_source = None  # image/video/camera
        self.source_path = None       # 图片/视频路径
        self.cap = None               # 摄像头/视频捕获对象
        self.is_yolo_running = False  # YOLO是否正在检测
        self.conf_threshold = tk.DoubleVar(value=0.5)  # YOLO置信度阈值
        self.tk_image = None          # tkinter显示图像缓存

        # ====================== 2. 自定义坐标标注核心变量 ======================
        self.CAM_WIDTH, self.CAM_HEIGHT = 640, 480  # 摄像头原始分辨率（坐标计算基准）
        self.canvas_width = 0         # 检测画布当前宽度
        self.canvas_height = 0        # 检测画布当前高度
        self.img_ratio = self.CAM_WIDTH / self.CAM_HEIGHT  # 画面宽高比（防拉伸）
        # 坐标系核心参数
        self.origin = None            # 原点像素坐标 (x,y)（基于原始摄像头画面）
        self.x_axis_point = None      # X轴正方向像素点（原始）
        self.y_axis_point = None      # Y轴正方向像素点（原始）
        self.coor_established = False # 坐标系是否建立完成
        self.scale = 1.0              # 自定义单位/像素
        self.x_axis_vec = None        # X轴单位方向向量
        self.y_axis_vec = None        # Y轴单位方向向量
        # 标注可视化配置
        self.MIN_DIST = 10            # 建系点最小距离（像素）
        self.MIN_ANGLE = 15           # X/Y轴最小夹角（度）
        self.FONT_SIZE = 0.5          # 标注字体大小
        self.LINE_WIDTH = 2           # 线条宽度
        self.CIRCLE_RADIUS = 5        # 建系点圆半径
        self.SCALE_INTERVAL = 5.0     # 坐标刻度间隔（自定义单位）
        self.SCALE_LINE_LEN = 10      # 刻度线长度
        self.SCALE_FONT_SIZE = 0.45   # 刻度字体大小
        self.X_AXIS_UNIT = 10.0       # X轴点代表的自定义单位
        self.Y_AXIS_UNIT = 10.0       # Y轴点代表的自定义单位

        # ====================== 3. ESP32四舵机机械臂核心变量 ======================
        # 串口相关
        self.ser = None
        self.is_ser_connected = False
        self.port_list = []
        self.baudrate = 115200
        # 4舵机角度缓存（核心，所有操作基于此）
        self.current_angles = {"base":90, "arm1":90, "arm2":90, "claw":90}
        # 滑块关联变量（仅界面显示）
        self.base_angle = tk.IntVar(value=90)
        self.arm1_angle = tk.IntVar(value=90)
        self.arm2_angle = tk.IntVar(value=90)
        self.claw_angle = tk.IntVar(value=90)
        # 轨迹相关
        self.trajectory_nodes = []    # 当前编辑轨迹节点
        self.trajectories = {}        # 所有保存的轨迹（名称-节点）
        self.is_traj_running = False  # 轨迹是否运行中
        self.is_traj_paused = False   # 轨迹是否暂停
        self.run_thread = None
        self.loop_run = tk.BooleanVar(value=False)  # 轨迹循环开关
        # 指令防抖（避免ESP32过载）
        self.last_send_time = 0
        self.send_interval = 0.02
        # 轨迹录制状态
        self.pause_record = True      # 初始暂停，可添加节点

        # ====================== 4. 坐标-轨迹绑定+匹配核心变量 ======================
        self.coor_traj_bind = {}      # 坐标-轨迹映射：{(x,y): 轨迹名称}
        self.selected_coor = None     # 当前选取的绑定坐标
        self.match_threshold = tk.DoubleVar(value=1.0)  # 坐标匹配阈值（±N单位）
        self.matched_traj_name = None # 当前YOLO检测匹配到的轨迹名称
        self.is_listening = False     # 串口监听标志
        self.listen_thread = None     # 串口监听线程

        # ==== 坐标整数稳定触发 核心变量（关键修改：时长由变量控制，可界面调节） ====
        self.last_coor_int = None     # 上一次的自定义坐标整数部分 (x_int, y_int)
        self.stable_start_time = None # 坐标整数开始稳定的时间戳
        self.is_triggered = False     # 是否已触发轨迹（防止重复触发）
        self.STABLE_DURATION = tk.DoubleVar(value=3.0)  # 关键修改：改为tk变量，支持界面调节
        self.traj_finished_flag = True # 轨迹是否运行完成，初始为True
        self.auto_trigger_enable = tk.BooleanVar(value=False)  # 自动触发总开关

        # 初始化流程：UI→加载配置→加载YOLO模型
        self.init_ui()
        self.load_all_config()        # 加载轨迹+坐标-轨迹绑定配置
        self.load_yolo_model()
        # 窗口关闭清理
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    # ---------------------- 初始化YOLO模型 ----------------------
    def load_yolo_model(self):
        """加载YOLOv8模型，替换为你的模型路径"""
        try:
            # 测试用官方模型：yolov8n.pt；替换为你的训练模型路径
            self.yolo_model = YOLO("D:/pytorchv8.0/runs/detect/train24/weights/best.pt")
            self.yolo_status_label.config(text="✅ YOLO模型加载成功", foreground="green")
        except Exception as e:
            err_msg = f"错误信息：{str(e)}\n请检查模型路径！\n若为官方模型，确保已联网下载yolov8n.pt"  
            messagebox.showerror("YOLO模型加载失败", err_msg)
            self.yolo_status_label.config(text="❌ YOLO模型加载失败", foreground="red")

    # ---------------------- 加载所有配置（轨迹+坐标-轨迹绑定） ----------------------
    def load_all_config(self):
        """加载机械臂轨迹和坐标-轨迹绑定配置"""
        self.load_trajectories()
        self.load_coor_traj_bind()

    def load_trajectories(self):
        """加载机械臂轨迹，兼容旧版3舵机节点"""
        if os.path.exists(TRAJ_FILE):
            try:
                with open(TRAJ_FILE, "r", encoding="utf-8") as f:
                    self.trajectories = json.load(f)
                # 兼容旧版3舵机节点，自动补夹爪90°
                new_trajs = {}
                for name, nodes in self.trajectories.items():
                    new_nodes = []
                    for node in nodes:
                        node = tuple(node)
                        # 兼容3舵机(底,一,二,延时)和4舵机(底,一,二,爪,延时)格式
                        if len(node)==4:
                            new_nodes.append((node[0],node[1],node[2],90,node[3]))
                        else:
                            new_nodes.append(node)
                    new_trajs[name] = new_nodes
                self.trajectories = new_trajs
                self.traj_combo['values'] = list(self.trajectories.keys())
                self.arm_status_label.config(text="✅ 配置加载成功：轨迹", foreground="green")
            except Exception as e:
                messagebox.showwarning("警告", f"加载轨迹失败：{str(e)}\n将使用空轨迹")
                self.trajectories = {}
        else:
            self.trajectories = {}

    def load_coor_traj_bind(self):
        """加载坐标-轨迹绑定配置"""
        if os.path.exists(COOR_TRAJ_BIND_FILE):
            try:
                with open(COOR_TRAJ_BIND_FILE, "r", encoding="utf-8") as f:
                    raw_data = json.load(f)
                # JSON不支持元组键，转换为元组："x,y" → (x,y)
                self.coor_traj_bind = {tuple(map(float, k.split(","))): v for k, v in raw_data.items()}
                self.update_coor_traj_listbox()
                self.arm_status_label.config(text="✅ 配置加载成功：坐标绑定", foreground="green")
            except Exception as e:
                messagebox.showwarning("警告", f"加载坐标-轨迹绑定失败：{str(e)}\n将使用空绑定")
                self.coor_traj_bind = {}
        else:
            self.coor_traj_bind = {}

    def save_coor_traj_bind_to_file(self):
        """保存坐标-轨迹绑定到文件（统一调用）"""
        try:
            raw_data = {f"{k[0]},{k[1]}": v for k, v in self.coor_traj_bind.items()}
            with open(COOR_TRAJ_BIND_FILE, "w", encoding="utf-8") as f:
                json.dump(raw_data, f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            messagebox.showerror("错误", f"保存坐标-轨迹绑定失败：{str(e)}")
            return False

    def save_trajectories_to_file(self):
        """保存轨迹到文件（统一调用）"""
        try:
            with open(TRAJ_FILE, "w", encoding="utf-8") as f:
                json.dump(self.trajectories, f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            messagebox.showerror("错误", f"保存轨迹失败：{str(e)}")
            return False

    # ---------------------- 核心UI初始化（分4大区域：检测+坐标+机械臂+绑定） ----------------------
    def init_ui(self):
        # 整体主框架（上下分栏）
        main_frame = ttk.PanedWindow(self.root, orient=tk.VERTICAL)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # ====================== 上半部分：YOLO检测+自定义坐标建系区（左右分栏） ======================
        top_frame = ttk.PanedWindow(main_frame, orient=tk.HORIZONTAL)
        main_frame.add(top_frame, weight=3)

        # 左侧：YOLO检测控制+显示区
        yolo_frame = ttk.LabelFrame(top_frame, text="YOLOv8目标检测区")
        top_frame.add(yolo_frame, weight=2)
        # YOLO检测控制子框架
        yolo_ctrl_frame = ttk.Frame(yolo_frame)
        yolo_ctrl_frame.pack(fill=tk.X, padx=5, pady=5)
        # 检测源选择
        ttk.Label(yolo_ctrl_frame, text="检测源：").pack(side=tk.LEFT, padx=5)
        self.source_var = tk.StringVar(value="camera")
        for src, txt in [("image","图片"), ("video","视频"), ("camera","摄像头")]:
            ttk.Radiobutton(yolo_ctrl_frame, text=txt, variable=self.source_var, 
                           value=src, command=self.switch_yolo_source).pack(side=tk.LEFT, padx=3)
        # YOLO操作按钮
        self.yolo_select_btn = ttk.Button(yolo_ctrl_frame, text="选择文件", command=self.select_yolo_source)
        self.yolo_select_btn.pack(side=tk.LEFT, padx=5)
        self.yolo_start_btn = ttk.Button(yolo_ctrl_frame, text="开始检测", command=self.start_yolo_detection)
        self.yolo_start_btn.pack(side=tk.LEFT, padx=5)
        self.yolo_stop_btn = ttk.Button(yolo_ctrl_frame, text="停止检测", command=self.stop_yolo_detection, state=tk.DISABLED)
        self.yolo_stop_btn.pack(side=tk.LEFT, padx=5)
        # YOLO置信度调节
        ttk.Label(yolo_ctrl_frame, text="置信度：").pack(side=tk.LEFT, padx=5)
        conf_scale = ttk.Scale(yolo_ctrl_frame, from_=0.1, to=1.0, variable=self.conf_threshold, 
                              orient=tk.HORIZONTAL, length=100)
        conf_scale.pack(side=tk.LEFT, padx=5)
        self.conf_label = ttk.Label(yolo_ctrl_frame, text=f"{self.conf_threshold.get():.1f}")
        self.conf_label.pack(side=tk.LEFT, padx=2)
        self.conf_threshold.trace_add("write", lambda *args: self.conf_label.config(text=f"{self.conf_threshold.get():.1f}"))
        # YOLO状态标签
        self.yolo_status_label = ttk.Label(yolo_ctrl_frame, text="YOLO初始化中...", font=("Arial",9,"bold"))
        self.yolo_status_label.pack(side=tk.RIGHT, padx=10)
        # YOLO检测显示画布（核心，建系点击也在此）
        self.detect_canvas = tk.Canvas(yolo_frame, bg="black", borderwidth=2, relief=tk.SUNKEN)
        self.detect_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.detect_canvas.bind("<Button-1>", self.on_cam_click)  # 画布点击建系
        self.detect_canvas.bind("<Configure>", self.on_canvas_resize)  # 画布缩放适配

        # 右侧：自定义坐标建系+匹配控制区
        coor_ctrl_frame = ttk.LabelFrame(top_frame, text="自定义坐标建系+匹配控制区（手自分离+可调稳定时长）")
        top_frame.add(coor_ctrl_frame, weight=1)
        # 建系控制
        build_coor_frame = ttk.LabelFrame(coor_ctrl_frame, text="三步建系控制")
        build_coor_frame.pack(fill=tk.X, padx=5, pady=5)
        self.reset_coor_btn = ttk.Button(build_coor_frame, text="重置坐标系", command=self.reset_coordinate, state=tk.DISABLED)
        self.reset_coor_btn.pack(side=tk.RIGHT, padx=5, pady=5)
        self.coor_status_label = ttk.Label(build_coor_frame, text="点击检测画布建系：原点→X轴→Y轴", foreground="orange", font=("Arial",9,"bold"))
        self.coor_status_label.pack(side=tk.LEFT, padx=5, pady=5)
        # 坐标选取+绑定控制
        bind_coor_frame = ttk.LabelFrame(coor_ctrl_frame, text="坐标-轨迹绑定（建系后可用）")
        bind_coor_frame.pack(fill=tk.X, padx=5, pady=5)
        self.select_coor_btn = ttk.Button(bind_coor_frame, text="选取绑定坐标", command=self.select_bind_coor, state=tk.DISABLED)
        self.select_coor_btn.pack(side=tk.LEFT, padx=5, pady=5)
        self.save_coor_traj_btn = ttk.Button(bind_coor_frame, text="保存坐标-轨迹绑定", command=self.save_coor_traj_bind, state=tk.DISABLED)
        self.save_coor_traj_btn.pack(side=tk.LEFT, padx=5, pady=5)
        self.del_coor_traj_btn = ttk.Button(bind_coor_frame, text="删除选中绑定", command=self.delete_coor_traj_bind, state=tk.NORMAL)
        self.del_coor_traj_btn.pack(side=tk.LEFT, padx=5, pady=5)
        # 坐标匹配控制（关键修改：新增稳定时长调节+优化布局）
        match_coor_frame = ttk.LabelFrame(coor_ctrl_frame, text="YOLO检测坐标匹配+触发控制")
        match_coor_frame.pack(fill=tk.X, padx=5, pady=5)
        # 第一行：自动触发开关+稳定时长调节（核心新增）
        match_row1 = ttk.Frame(match_coor_frame)
        match_row1.pack(fill=tk.X, padx=5, pady=2)
        self.auto_trigger_check = ttk.Checkbutton(match_row1, text="开启自动触发", variable=self.auto_trigger_enable,
                                                  onvalue=True, offvalue=False)
        self.auto_trigger_check.pack(side=tk.LEFT, padx=10)
        ttk.Label(match_row1, text="自动稳定时长（秒）：").pack(side=tk.LEFT, padx=5)
        stable_scale = ttk.Scale(match_row1, from_=0.5, to=10.0, variable=self.STABLE_DURATION, 
                               orient=tk.HORIZONTAL, length=100)
        stable_scale.pack(side=tk.LEFT, padx=5)
        self.stable_label = ttk.Label(match_row1, text=f"{self.STABLE_DURATION.get():.1f}")
        self.stable_label.pack(side=tk.LEFT, padx=2)
        self.STABLE_DURATION.trace_add("write", lambda *args: self.stable_label.config(text=f"{self.STABLE_DURATION.get():.1f}"))
        # 第二行：匹配阈值调节
        match_row2 = ttk.Frame(match_coor_frame)
        match_row2.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(match_row2, text="匹配阈值（±单位）：").pack(side=tk.LEFT, padx=5)
        match_scale = ttk.Scale(match_row2, from_=0.1, to=5.0, variable=self.match_threshold, 
                               orient=tk.HORIZONTAL, length=100)
        match_scale.pack(side=tk.LEFT, padx=5)
        self.match_label = ttk.Label(match_row2, text=f"{self.match_threshold.get():.1f}")
        self.match_label.pack(side=tk.LEFT, padx=2)
        self.match_threshold.trace_add("write", lambda *args: self.match_label.config(text=f"{self.match_threshold.get():.1f}"))
        # 匹配结果+一键手动触发（关键：手动触发独立按钮）
        self.match_result_label = ttk.Label(coor_ctrl_frame, text="当前无检测匹配", font=("Arial",9,"bold"), foreground="gray")
        self.match_result_label.pack(fill=tk.X, padx=10, pady=5)
        self.manual_trigger_btn = ttk.Button(coor_ctrl_frame, text="📢 手动触发匹配轨迹（无时间限制）", command=self.manual_trigger_matched_traj, state=tk.DISABLED)
        self.manual_trigger_btn.pack(fill=tk.X, padx=15, pady=10)
        # 坐标-轨迹绑定列表
        coor_traj_list_frame = ttk.LabelFrame(coor_ctrl_frame, text="已绑定坐标-轨迹列表")
        coor_traj_list_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        scroll_y = ttk.Scrollbar(coor_traj_list_frame, orient=tk.VERTICAL)
        self.coor_traj_listbox = tk.Listbox(coor_traj_list_frame, yscrollcommand=scroll_y.set, font=("Consolas",9), height=5)
        scroll_y.config(command=self.coor_traj_listbox.yview)
        scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        self.coor_traj_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        # ====================== 下半部分：ESP32机械臂控制区（左右分栏） ======================
        bottom_frame = ttk.PanedWindow(main_frame, orient=tk.HORIZONTAL)
        main_frame.add(bottom_frame, weight=2)

        # 左侧：机械臂单舵机手动控制区
        arm_manual_frame = ttk.LabelFrame(bottom_frame, text="ESP32四舵机手动控制区")
        bottom_frame.add(arm_manual_frame, weight=1)
        # 串口连接模块
        ser_conn_frame = ttk.LabelFrame(arm_manual_frame, text="串口连接")
        ser_conn_frame.pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(ser_conn_frame, text="串口：").grid(row=0, column=0, padx=5, pady=5)
        self.port_combo = ttk.Combobox(ser_conn_frame, values=self.port_list, width=12)
        self.port_combo.grid(row=0, column=1, padx=5, pady=5)
        ttk.Button(ser_conn_frame, text="刷新串口", command=self.refresh_ports).grid(row=0, column=2, padx=5, pady=5)
        self.ser_conn_btn = ttk.Button(ser_conn_frame, text="连接", command=self.toggle_ser_connect)
        self.ser_conn_btn.grid(row=0, column=3, padx=5, pady=5)
        # 4舵机滑块控制
        servo_ctrl_frame = ttk.LabelFrame(arm_manual_frame, text="单舵机逐动控制（0-180°）")
        servo_ctrl_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        # 底盘
        ttk.Label(servo_ctrl_frame, text="底盘：").grid(row=0, column=0, padx=5, pady=4, sticky=tk.W)
        base_slider = ttk.Scale(servo_ctrl_frame, from_=0, to=180, variable=self.base_angle,
                                command=lambda v: self.send_single_servo("base"), orient=tk.HORIZONTAL)
        base_slider.grid(row=0, column=1, padx=5, pady=4, sticky=tk.EW)
        self.base_label = ttk.Label(servo_ctrl_frame, text="90°", width=5)
        self.base_label.grid(row=0, column=2, padx=5, pady=4)
        # 一级臂
        ttk.Label(servo_ctrl_frame, text="一级臂：").grid(row=1, column=0, padx=5, pady=4, sticky=tk.W)
        arm1_slider = ttk.Scale(servo_ctrl_frame, from_=0, to=180, variable=self.arm1_angle,
                                command=lambda v: self.send_single_servo("arm1"), orient=tk.HORIZONTAL)
        arm1_slider.grid(row=1, column=1, padx=5, pady=4, sticky=tk.EW)
        self.arm1_label = ttk.Label(servo_ctrl_frame, text="90°", width=5)
        self.arm1_label.grid(row=1, column=2, padx=5, pady=4)
        # 二级臂
        ttk.Label(servo_ctrl_frame, text="二级臂：").grid(row=2, column=0, padx=5, pady=4, sticky=tk.W)
        arm2_slider = ttk.Scale(servo_ctrl_frame, from_=0, to=180, variable=self.arm2_angle,
                                command=lambda v: self.send_single_servo("arm2"), orient=tk.HORIZONTAL)
        arm2_slider.grid(row=2, column=1, padx=5, pady=4, sticky=tk.EW)
        self.arm2_label = ttk.Label(servo_ctrl_frame, text="90°", width=5)
        self.arm2_label.grid(row=2, column=2, padx=5, pady=4)
        # 夹爪
        ttk.Label(servo_ctrl_frame, text="夹爪：").grid(row=3, column=0, padx=5, pady=4, sticky=tk.W)
        claw_slider = ttk.Scale(servo_ctrl_frame, from_=0, to=180, variable=self.claw_angle,
                                command=lambda v: self.send_single_servo("claw"), orient=tk.HORIZONTAL)
        claw_slider.grid(row=3, column=1, padx=5, pady=4, sticky=tk.EW)
        self.claw_label = ttk.Label(servo_ctrl_frame, text="90°", width=5)
        self.claw_label.grid(row=3, column=2, padx=5, pady=4)
        servo_ctrl_frame.columnconfigure(1, weight=1)
        # 机械臂状态标签
        self.arm_status_label = ttk.Label(arm_manual_frame, text="❌ 串口未连接", foreground="red", font=("Arial",9,"bold"))
        self.arm_status_label.pack(fill=tk.X, padx=5, pady=5)

        # 右侧：机械臂轨迹录制+管理区
        arm_traj_frame = ttk.LabelFrame(bottom_frame, text="ESP32四舵机轨迹录制+管理区")
        bottom_frame.add(arm_traj_frame, weight=1)
        # 轨迹录制控制
        traj_record_frame = ttk.LabelFrame(arm_traj_frame, text="轨迹录制（暂停时可编辑）")
        traj_record_frame.pack(fill=tk.X, padx=5, pady=5)
        self.record_ctrl_btn = ttk.Button(traj_record_frame, text="开始录制", command=self.toggle_record, width=10)
        self.record_ctrl_btn.grid(row=0, column=0, padx=3, pady=5)
        ttk.Label(traj_record_frame, text="停留时间：").grid(row=0, column=1, padx=3, pady=5)
        self.delay_var = tk.DoubleVar(value=1.0)
        delay_spin = ttk.Spinbox(traj_record_frame, from_=0.1, to=10.0, increment=0.1, textvariable=self.delay_var, width=5)
        delay_spin.grid(row=0, column=2, padx=3, pady=5)
        ttk.Label(traj_record_frame, text="秒").grid(row=0, column=3, padx=0, pady=5)
        self.add_node_btn = ttk.Button(traj_record_frame, text="添加节点", command=self.add_trajectory_node, width=10)
        self.add_node_btn.grid(row=0, column=4, padx=3, pady=5)
        self.clear_traj_btn = ttk.Button(traj_record_frame, text="清空轨迹", command=self.clear_trajectory, width=10)
        self.clear_traj_btn.grid(row=0, column=5, padx=3, pady=5)
        # 节点编辑/删除
        self.del_node_btn = ttk.Button(traj_record_frame, text="删除节点", command=self.delete_selected_node, width=10, state=tk.DISABLED)
        self.del_node_btn.grid(row=1, column=4, padx=3, pady=5)
        self.edit_node_btn = ttk.Button(traj_record_frame, text="编辑节点", command=self.edit_selected_node, width=10, state=tk.DISABLED)
        self.edit_node_btn.grid(row=1, column=5, padx=3, pady=5)
        # 轨迹管理
        traj_manage_frame = ttk.LabelFrame(arm_traj_frame, text="轨迹管理")
        traj_manage_frame.pack(fill=tk.X, padx=5, pady=5)
        self.save_traj_btn = ttk.Button(traj_manage_frame, text="保存轨迹", command=self.save_trajectory, width=10, state=tk.DISABLED)
        self.save_traj_btn.grid(row=0, column=0, padx=3, pady=5)
        self.del_traj_btn = ttk.Button(traj_manage_frame, text="删除轨迹", command=self.delete_trajectory, width=10, state=tk.DISABLED)
        self.del_traj_btn.grid(row=0, column=1, padx=3, pady=5)
        ttk.Label(traj_manage_frame, text="已保存：").grid(row=0, column=2, padx=3, pady=5)
        self.traj_combo = ttk.Combobox(traj_manage_frame, values=list(self.trajectories.keys()), width=12)
        self.traj_combo.grid(row=0, column=3, padx=3, pady=5)
        self.load_traj_btn = ttk.Button(traj_manage_frame, text="加载轨迹", command=self.load_selected_trajectory, width=8, state=tk.DISABLED)
        self.load_traj_btn.grid(row=0, column=4, padx=3, pady=5)
        # 轨迹运行控制
        traj_run_frame = ttk.LabelFrame(arm_traj_frame, text="轨迹运行控制")
        traj_run_frame.pack(fill=tk.X, padx=5, pady=5)
        self.run_btn = ttk.Button(traj_run_frame, text="一键运行", command=self.toggle_run, width=12, state=tk.DISABLED)
        self.run_btn.grid(row=0, column=0, padx=5, pady=5)
        self.pause_btn = ttk.Button(traj_run_frame, text="暂停/继续", command=self.toggle_pause, width=12, state=tk.DISABLED)
        self.pause_btn.grid(row=0, column=1, padx=5, pady=5)
        self.stop_run_btn = ttk.Button(traj_run_frame, text="停止运行", command=self.stop_run, width=12, state=tk.DISABLED)
        self.stop_run_btn.grid(row=0, column=2, padx=5, pady=5)
        ttk.Checkbutton(traj_run_frame, text="循环运行", variable=self.loop_run).grid(row=1, column=0, columnspan=3, pady=2)
        # 轨迹节点列表
        traj_node_frame = ttk.LabelFrame(arm_traj_frame, text="当前轨迹节点（0个）")
        traj_node_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        scroll_y = ttk.Scrollbar(traj_node_frame, orient=tk.VERTICAL)
        self.node_listbox = tk.Listbox(traj_node_frame, yscrollcommand=scroll_y.set, font=("Consolas",9), height=6)
        scroll_y.config(command=self.node_listbox.yview)
        scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        self.node_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        # 绑定列表框选择事件，动态更新按钮状态
        self.node_listbox.bind('<<ListboxSelect>>', self.update_btn_state)
        self.traj_combo.bind('<<ComboboxSelected>>', self.update_btn_state)
        self.coor_traj_listbox.bind('<<ListboxSelect>>', self.update_btn_state)

        # 初始化串口列表
        self.refresh_ports()
        # 初始化检测源
        self.switch_yolo_source()
        # 初始更新按钮状态
        self.update_btn_state()

    def update_btn_state(self, *args):
        """根据当前状态动态更新所有按钮的可用/禁用状态"""
        # 坐标绑定相关
        has_coor_bind = len(self.coor_traj_bind) > 0
        self.del_coor_traj_btn.config(state=tk.NORMAL if has_coor_bind and self.coor_traj_listbox.curselection() else tk.DISABLED)
        
        # 轨迹节点相关
        has_nodes = len(self.trajectory_nodes) > 0
        has_node_sel = self.node_listbox.curselection()
        self.del_node_btn.config(state=tk.NORMAL if has_nodes and has_node_sel else tk.DISABLED)
        self.edit_node_btn.config(state=tk.NORMAL if has_nodes and has_node_sel else tk.DISABLED)
        self.save_traj_btn.config(state=tk.NORMAL if has_nodes else tk.DISABLED)
        self.run_btn.config(state=tk.NORMAL if has_nodes and self.is_ser_connected and not self.is_traj_running else tk.DISABLED)
        
        # 轨迹管理相关
        has_traj = len(self.trajectories) > 0
        has_traj_sel = self.traj_combo.get() in self.trajectories
        self.del_traj_btn.config(state=tk.NORMAL if has_traj and has_traj_sel else tk.DISABLED)
        self.load_traj_btn.config(state=tk.NORMAL if has_traj and has_traj_sel else tk.DISABLED)
        
        # 轨迹运行相关
        self.pause_btn.config(state=tk.NORMAL if self.is_traj_running else tk.DISABLED)
        self.stop_run_btn.config(state=tk.NORMAL if self.is_traj_running else tk.DISABLED)
        
        # 建系相关
        self.select_coor_btn.config(state=tk.NORMAL if self.coor_established and self.is_yolo_running else tk.DISABLED)
        self.reset_coor_btn.config(state=tk.NORMAL if self.coor_established else tk.DISABLED)

    # ---------------------- 一、YOLOv8检测相关方法 ----------------------
    def switch_yolo_source(self):
        """切换YOLO检测源"""
        self.stop_yolo_detection()
        self.detect_canvas.delete("all")
        # 控制文件选择按钮
        self.detection_source = self.source_var.get()
        if self.detection_source == "camera":
            self.yolo_select_btn.config(state=tk.DISABLED)
            self.yolo_status_label.config(text="✅ 已切换到摄像头，准备建系", foreground="green")
        else:
            self.yolo_select_btn.config(state=tk.NORMAL)
            self.yolo_status_label.config(text=f"✅ 已切换到{self.get_source_name()}，请选择文件", foreground="green")
        # 重置坐标稳定监测状态
        self.reset_stable_status()
        # 更新按钮状态
        self.update_btn_state()

    def get_source_name(self):
        """获取检测源中文名称"""
        return {"image":"图片", "video":"视频", "camera":"摄像头"}.get(self.detection_source, "未知")

    def select_yolo_source(self):
        """选择图片/视频文件"""
        self.stop_yolo_detection()
        file_types = [("图片文件","*.jpg *.jpeg *.png *.bmp")] if self.detection_source=="image" else [("视频文件","*.mp4 *.avi *.mov")]
        file_path = filedialog.askopenfilename(title=f"选择{self.get_source_name()}", filetypes=file_types)
        if file_path:
            self.source_path = file_path
            show_name = os.path.basename(file_path)
            self.yolo_status_label.config(text=f"✅ 已选择：{show_name}", foreground="green")
            if self.detection_source == "image":
                self.show_image(file_path)

    def show_image(self, image_path):
        """显示图片到检测画布"""
        try:
            image = Image.open(image_path)
            cw = self.detect_canvas.winfo_width() or 640
            ch = self.detect_canvas.winfo_height() or 480
            image.thumbnail((cw, ch), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(image)
            self.detect_canvas.delete("all")
            self.detect_canvas.create_image(cw//2, ch//2, image=self.photo, anchor=tk.CENTER)
            self.detect_canvas.photo = self.photo
        except Exception as e:
            messagebox.showerror("图片加载失败", f"错误：{str(e)}")

    def start_yolo_detection(self):
        """开始YOLO检测，校验前置条件"""
        if self.yolo_model is None:
            messagebox.showwarning("警告", "YOLO模型未加载成功！")
            return
        if self.detection_source in ["image","video"] and not self.source_path:
            messagebox.showwarning("警告", f"请先选择{self.get_source_name()}文件！")
            return
        self.is_yolo_running = True
        self.yolo_start_btn.config(state=tk.DISABLED)
        self.yolo_stop_btn.config(state=tk.NORMAL)
        self.yolo_status_label.config(text=f"▶️  正在{self.get_source_name()}检测...", foreground="blue")
        # 启动检测线程
        t = threading.Thread(target=self.run_yolo_detection, daemon=True)
        t.start()
        # 更新按钮状态
        self.update_btn_state()

    def stop_yolo_detection(self):
        """停止YOLO检测，释放资源"""
        self.is_yolo_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.yolo_start_btn.config(state=tk.NORMAL)
        self.yolo_stop_btn.config(state=tk.DISABLED)
        self.yolo_status_label.config(text=f"⏹️  {self.get_source_name()}检测已停止", foreground="orange")
        # 重置匹配和稳定监测状态
        self.matched_traj_name = None
        self.match_result_label.config(text="当前无检测匹配", foreground="gray")
        self.manual_trigger_btn.config(state=tk.DISABLED)
        self.reset_stable_status()
        # 更新按钮状态
        self.update_btn_state()

    def run_yolo_detection(self):
        """分发YOLO检测任务：图片/视频/摄像头"""
        try:
            if self.detection_source == "image":
                self.detect_image()
            elif self.detection_source == "video":
                self.detect_video()
            elif self.detection_source == "camera":
                self.detect_camera()
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("检测错误", f"错误：{str(e)}"))
            self.stop_yolo_detection()

    def detect_image(self):
        """图片检测（仅检测，不参与坐标匹配）"""
        results = self.yolo_model(self.source_path, conf=self.conf_threshold.get())
        annotated_img = results[0].plot()
        annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(annotated_img)
        cw = self.detect_canvas.winfo_width() or 640
        ch = self.detect_canvas.winfo_height() or 480
        image.thumbnail((cw, ch), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image)
        self.root.after(0, lambda: self.update_detect_canvas(self.photo))
        self.root.after(0, lambda: self.yolo_status_label.config(text=f"✅ 图片检测完成，{len(results[0].boxes)}个目标", foreground="green"))
        self.stop_yolo_detection()

    def detect_video(self):
        """视频检测（仅检测，不参与坐标匹配）"""
        self.cap = cv2.VideoCapture(self.source_path)
        while self.is_yolo_running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            results = self.yolo_model(frame, conf=self.conf_threshold.get())
            annotated_frame = results[0].plot()
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(annotated_frame)
            cw = self.detect_canvas.winfo_width() or 640
            ch = self.detect_canvas.winfo_height() or 480
            image.thumbnail((cw, ch), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(image)
            self.root.after(0, lambda img=self.photo: self.update_detect_canvas(img))
            time.sleep(0.03)
        self.stop_yolo_detection()

    # ==== 坐标整数提取+稳定状态重置 ====
    def coor_to_int(self, coor):
        """将自定义坐标(x,y)转换为整数部分元组"""
        return (int(coor[0]), int(coor[1]))

    def reset_stable_status(self):
        """重置坐标整数稳定监测的所有状态（无框/坐标变化/停止检测时调用）"""
        self.last_coor_int = None
        self.stable_start_time = None
        self.is_triggered = False
        self.traj_finished_flag = True

    def detect_camera(self):
        """摄像头实时检测（核心融合：YOLO检测+可调时长自动触发+手自分离）"""
        self.cap = cv2.VideoCapture(0)
        # 尝试设置分辨率，失败则使用摄像头默认分辨率
        if not self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.CAM_WIDTH):
            self.CAM_WIDTH = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        if not self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.CAM_HEIGHT):
            self.CAM_HEIGHT = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.img_ratio = self.CAM_WIDTH / self.CAM_HEIGHT
        if not self.cap.isOpened():
            self.root.after(0, lambda: messagebox.showerror("错误", "摄像头打开失败！\n请检查摄像头是否连接"))
            self.stop_yolo_detection()
            return
        self.root.after(0, lambda: self.yolo_status_label.config(text=f"▶️  摄像头检测中（{self.CAM_WIDTH}x{self.CAM_HEIGHT}）", foreground="blue"))
        while self.is_yolo_running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            # 镜像翻转（符合视觉习惯）
            frame = cv2.flip(frame, 1)
            # YOLO检测（仅检测，不保存结果，提升效率）
            results = self.yolo_model(frame, conf=self.conf_threshold.get(), verbose=False)
            annotated_frame = results[0].plot()
            # 初始化当前帧状态
            current_coor = None
            current_coor_int = None
            self.matched_traj_name = None

            # 建系完成后：计算目标坐标+监测整数稳定+匹配轨迹
            if self.coor_established and self.coor_traj_bind and len(results[0].boxes) > 0:
                for box in results[0].boxes:
                    if box.conf < self.conf_threshold.get():
                        continue
                    # 检测框中心像素坐标（原始摄像头画面）
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    # 转换为自定义坐标系坐标
                    current_coor = self.calc_coordinate(center_x, center_y)
                    current_coor_int = self.coor_to_int(current_coor)
                    # 绘制自定义坐标（含整数部分）在检测框上方
                    cv2.putText(annotated_frame, f"({current_coor[0]:.1f},{current_coor[1]:.1f}) [整：{current_coor_int[0]},{current_coor_int[1]}]", 
                                (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,255), 1)
                    
                    # ==== 核心：自动触发逻辑（时长可调，仅自动开关开启时生效） ====
                    if self.auto_trigger_enable.get():
                        if current_coor_int == self.last_coor_int:
                            # 坐标整数未变化：初始化计时/累计时长
                            if self.stable_start_time is None:
                                self.stable_start_time = time.time()
                                cv2.putText(annotated_frame, f"自动触发计时中...", (x1, y1-30),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,0), 1)
                            else:
                                # 计算稳定时长（取界面调节的实时值）
                                stable_duration = round(time.time() - self.stable_start_time, 1)
                                # 绘制当前稳定时长（动态更新）
                                cv2.putText(annotated_frame, f"稳定{stable_duration}s/{self.STABLE_DURATION.get():.1f}s", (x1, y1-30),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,0), 1)
                                # 稳定达标+轨迹完成+未触发 才自动执行
                                if stable_duration >= self.STABLE_DURATION.get() and not self.is_triggered and self.traj_finished_flag:
                                    # 坐标匹配
                                    for (bind_x, bind_y), traj_name in self.coor_traj_bind.items():
                                        if coor_clamp(current_coor[0], bind_x, self.match_threshold.get()) and \
                                           coor_clamp(current_coor[1], bind_y, self.match_threshold.get()):
                                            self.matched_traj_name = traj_name
                                            self.is_triggered = True
                                            self.traj_finished_flag = False
                                            # 绘制自动触发成功标记
                                            cv2.putText(annotated_frame, f"✅ 自动触发：{traj_name}", (x1, y1-50),
                                                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255), 1)
                                            # 自动执行轨迹
                                            if self.is_ser_connected and not self.is_traj_running:
                                                self.root.after(0, self.auto_execute_matched_traj)
                                            break
                        else:
                            # 坐标整数变化：重置自动触发计时（不影响手动触发）
                            self.stable_start_time = None
                            self.is_triggered = False
                            cv2.putText(annotated_frame, f"坐标变化，重置自动计时", (x1, y1-30),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,255), 1)
                    # 无论自动开关是否开启，都执行坐标匹配（为手动触发提供数据）
                    else:
                        for (bind_x, bind_y), traj_name in self.coor_traj_bind.items():
                            if coor_clamp(current_coor[0], bind_x, self.match_threshold.get()) and \
                               coor_clamp(current_coor[1], bind_y, self.match_threshold.get()):
                                self.matched_traj_name = traj_name
                                cv2.putText(annotated_frame, f"📢 匹配成功：{traj_name}（可手动触发）", (x1, y1-30),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,165,0), 1)
                                break
                    # 更新上一次的整数坐标
                    self.last_coor_int = current_coor_int
                    break  # 仅处理第一个检测框，多框可删除此break
            else:
                # 无检测框/未建系/无绑定：重置稳定状态
                self.reset_stable_status()

            # 更新匹配结果UI（手动触发按钮状态随匹配结果变化）
            self.root.after(0, self.update_match_result)
            # 绘制自定义坐标系
            annotated_frame = self.draw_coordinate_system(annotated_frame)
            # 适配画布尺寸并显示
            fit_w, fit_h = self.get_fit_size()
            frame_resized = cv2.resize(annotated_frame, (fit_w, fit_h), interpolation=cv2.INTER_AREA)
            frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(frame_rgb)
            self.tk_image = ImageTk.PhotoImage(image=img_pil)
            # 主线程更新画布
            offset_x = (self.canvas_width - fit_w) // 2
            offset_y = (self.canvas_height - fit_h) // 2
            self.root.after(0, lambda ox=offset_x, oy=offset_y, img=self.tk_image: self.update_camera_canvas(ox, oy, img))
            time.sleep(0.01)
        self.stop_yolo_detection()

    def update_detect_canvas(self, photo):
        """更新图片/视频检测画布"""
        self.detect_canvas.delete("all")
        cw = self.detect_canvas.winfo_width() or 640
        ch = self.detect_canvas.winfo_height() or 480
        self.detect_canvas.create_image(cw//2, ch//2, image=photo, anchor=tk.CENTER)
        self.detect_canvas.photo = photo

    def update_camera_canvas(self, offset_x, offset_y, img):
        """更新摄像头检测画布（左上角锚点，避免黑边）"""
        self.detect_canvas.delete("all")
        self.detect_canvas.create_image(offset_x, offset_y, anchor=tk.NW, image=img)
        self.detect_canvas.photo = img

    # ---------------------- 二、自定义坐标建系相关方法 ----------------------
    def on_canvas_resize(self, event):
        """画布缩放时更新适配参数"""
        if event.width == self.canvas_width and event.height == self.canvas_height:
            return
        self.canvas_width = event.width
        self.canvas_height = event.height

    def get_fit_size(self):
        """计算适配画布的尺寸，保持宽高比"""
        if self.canvas_width == 0 or self.canvas_height == 0:
            return self.CAM_WIDTH, self.CAM_HEIGHT
        canvas_ratio = self.canvas_width / self.canvas_height
        if canvas_ratio > self.img_ratio:
            fit_h = self.canvas_height
            fit_w = int(fit_h * self.img_ratio)
        else:
            fit_w = self.canvas_width
            fit_h = int(fit_w / self.img_ratio)
        return max(fit_w, 1), max(fit_h, 1)

    def canvas2cam(self, x, y):
        """画布坐标→原始摄像头像素坐标（排除黑边）"""
        if self.canvas_width == 0 or self.canvas_height == 0:
            return -1, -1
        fit_w, fit_h = self.get_fit_size()
        offset_x = (self.canvas_width - fit_w) // 2
        offset_y = (self.canvas_height - fit_h) // 2
        # 检查是否点击在实际画面内
        if x < offset_x or x > offset_x + fit_w or y < offset_y or y > offset_y + fit_h:
            return -1, -1
        # 映射为原始坐标
        cam_x = int((x - offset_x) * self.CAM_WIDTH / fit_w)
        cam_y = int((y - offset_y) * self.CAM_HEIGHT / fit_h)
        # 边界校验
        cam_x = clamp(cam_x, 0, self.CAM_WIDTH-1)
        cam_y = clamp(cam_y, 0, self.CAM_HEIGHT-1)
        return cam_x, cam_y

    def on_cam_click(self, event):
        """画布点击：摄像头模式下建系"""
        if self.detection_source != "camera" or not self.cap or not self.cap.isOpened():
            self.coor_status_label.config(text="❌ 仅摄像头模式可建系", foreground="red")
            return
        cam_x, cam_y = self.canvas2cam(event.x, event.y)
        if cam_x < 0 or cam_y < 0:
            self.coor_status_label.config(text="❌ 请点击摄像头画面区域（非黑边）", foreground="red")
            return
        # 执行三步建系
        self.mouse_callback_cor(cam_x, cam_y)
        # 建系后激活相关按钮
        self.update_btn_state()

    def mouse_callback_cor(self, x, y):
        """三步建系核心逻辑：原点→X轴→Y轴"""
        if self.origin is None:
            self.origin = (x, y)
            self.coor_status_label.config(text="✅ 第一步：已选原点O(0,0)，请点X轴正方向", foreground="green")
        elif self.x_axis_point is None:
            # 检查X轴点与原点距离
            pixel_dist = np.linalg.norm(np.array((x,y)) - np.array(self.origin))
            if pixel_dist < self.MIN_DIST:
                self.coor_status_label.config(text=f"❌ X轴点与原点过近（≥{self.MIN_DIST}像素）", foreground="red")
                return
            self.x_axis_point = (x, y)
            self.coor_status_label.config(text="✅ 第二步：已选X轴点，请点Y轴正方向（不共线）", foreground="green")
        elif self.y_axis_point is None:
            # 检查Y轴点与原点距离
            y_origin_dist = np.linalg.norm(np.array((x,y)) - np.array(self.origin))
            if y_origin_dist < self.MIN_DIST:
                self.coor_status_label.config(text=f"❌ Y轴点与原点过近（≥{self.MIN_DIST}像素）", foreground="red")
                return
            # 检查X/Y轴夹角
            x_vec = np.array(self.x_axis_point) - np.array(self.origin)
            y_vec = np.array((x,y)) - np.array(self.origin)
            cos_theta = np.dot(x_vec, y_vec) / (np.linalg.norm(x_vec) * np.linalg.norm(y_vec))
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            theta = np.arccos(cos_theta) * 180 / np.pi
            if min(theta, 180-theta) < self.MIN_ANGLE:
                self.coor_status_label.config(text=f"❌ X/Y轴夹角过小（≥{self.MIN_ANGLE}°）", foreground="red")
                return
            # 计算坐标系参数
            self.y_axis_point = (x, y)
            x_pixel_dist = np.linalg.norm(x_vec)
            self.scale = self.X_AXIS_UNIT / x_pixel_dist
            self.x_axis_vec = (x_vec[0]/x_pixel_dist, x_vec[1]/x_pixel_dist)
            self.y_axis_vec = (y_vec[0]/np.linalg.norm(y_vec), y_vec[1]/np.linalg.norm(y_vec))
            self.coor_established = True
            self.coor_status_label.config(text="✅ 坐标系建立完成！可选取坐标绑定轨迹", foreground="green")

    def calc_coordinate(self, x, y):
        """原始摄像头像素坐标→自定义坐标系坐标"""
        if not self.coor_established or self.origin is None:
            return (0.0, 0.0)
        click_vec = np.array((x - self.origin[0], y - self.origin[1]))
        x_unit = np.array(self.x_axis_vec)
        y_unit = np.array(self.y_axis_vec)
        x_coor = np.dot(click_vec, x_unit) * self.scale
        y_coor = np.dot(click_vec, y_unit) * self.scale
        return (round(x_coor, 1), round(y_coor, 1))

    def draw_coordinate_system(self, img):
        """在帧上绘制坐标系和刻度+触发状态提示"""
        if self.origin is not None:
            # 绘制原点
            cv2.circle(img, self.origin, self.CIRCLE_RADIUS, (0,0,255), -1)
            cv2.putText(img, "O(0,0)", (self.origin[0]+10, self.origin[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, self.FONT_SIZE, (0,0,255), self.LINE_WIDTH)
            # 绘制X轴
            if self.x_axis_point is not None:
                cv2.line(img, self.origin, self.x_axis_point, (255,0,0), self.LINE_WIDTH)
                cv2.circle(img, self.x_axis_point, self.CIRCLE_RADIUS-1, (255,0,0), -1)
                cv2.putText(img, f"X({self.X_AXIS_UNIT:.0f},0)", (self.x_axis_point[0]+10, self.x_axis_point[1]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, self.FONT_SIZE, (255,0,0), self.LINE_WIDTH)
                # 绘制Y轴和刻度（建系完成后）
                if self.y_axis_point is not None and self.coor_established:
                    cv2.line(img, self.origin, self.y_axis_point, (0,255,0), self.LINE_WIDTH)
                    cv2.circle(img, self.y_axis_point, self.CIRCLE_RADIUS-1, (0,255,0), -1)
                    cv2.putText(img, f"Y(0,{self.Y_AXIS_UNIT:.0f})", (self.y_axis_point[0]+10, self.y_axis_point[1]-10),
                                cv2.FONT_HERSHEY_SIMPLEX, self.FONT_SIZE, (0,255,0), self.LINE_WIDTH)
                    # 绘制刻度
                    self.draw_scale(img, self.x_axis_vec, self.origin, "X", (255,0,0))
                    self.draw_scale(img, self.y_axis_vec, self.origin, "Y", (0,255,0))
        # 绘制触发状态提示
        auto_status = "开启" if self.auto_trigger_enable.get() else "关闭"
        tip = f"自动触发：{auto_status} | 稳定时长：{self.STABLE_DURATION.get():.1f}s | 手动触发无时间限制"
        cv2.putText(img, tip, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
        return img

    def draw_scale(self, img, axis_vec, origin, axis_name, color):
        """绘制坐标系刻度"""
        scale_pixel = self.SCALE_INTERVAL / self.scale
        if scale_pixel <5:
            return
        text_offset = (8,15) if axis_name=="X" else (15,8)
        max_step = int(min(self.CAM_WIDTH, self.CAM_HEIGHT) / scale_pixel)
        for step in range(-max_step, max_step+1):
            if step ==0:
                continue
            px = int(origin[0] + step * scale_pixel * axis_vec[0])
            py = int(origin[1] + step * scale_pixel * axis_vec[1])
            if 0<=px<self.CAM_WIDTH and 0<=py<self.CAM_HEIGHT:
                scale_val = step * self.SCALE_INTERVAL
                val_text = f"{scale_val:.0f}" if scale_val.is_integer() else f"{scale_val:.1f}"
                # 刻度线向量
                scale_line_vec = (-axis_vec[1], axis_vec[0])
                line_start = (int(px - scale_line_vec[0]*self.SCALE_LINE_LEN//2), int(py - scale_line_vec[1]*self.SCALE_LINE_LEN//2))
                line_end = (int(px + scale_line_vec[0]*self.SCALE_LINE_LEN//2), int(py + scale_line_vec[1]*self.SCALE_LINE_LEN//2))
                cv2.line(img, line_start, line_end, color, 1)
                cv2.putText(img, val_text, (px+text_offset[0], py+text_offset[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, self.SCALE_FONT_SIZE, color, 1)

    def reset_coordinate(self):
        """重置坐标系"""
        self.origin = None
        self.x_axis_point = None
        self.y_axis_point = None
        self.coor_established = False
        self.scale = 1.0
        self.x_axis_vec = None
        self.y_axis_vec = None
        self.selected_coor = None
        self.coor_status_label.config(text="✅ 坐标系已重置，重新点击建系", foreground="green")
        self.save_coor_traj_btn.config(state=tk.DISABLED)
        # 重置稳定监测状态
        self.reset_stable_status()
        # 更新按钮状态
        self.update_btn_state()

    # ---------------------- 三、坐标-轨迹绑定+手自分离触发相关方法（核心修改） ----------------------
    def select_bind_coor(self):
        """选取要绑定轨迹的自定义坐标（画布点击选取）"""
        if not self.coor_established:
            messagebox.showwarning("警告", "请先完成坐标系建立！")
            return
        if not self.is_yolo_running or self.detection_source != "camera":
            messagebox.showwarning("警告", "请先启动摄像头检测！")
            return
        self.coor_status_label.config(text="📌 请在摄像头画面点击选取绑定坐标", foreground="purple")
        # 重新绑定点击事件为选取坐标
        self.detect_canvas.unbind("<Button-1>")
        self.detect_canvas.bind("<Button-1>", self.on_select_coor_click)

    def on_select_coor_click(self, event):
        """画布点击选取绑定坐标"""
        cam_x, cam_y = self.canvas2cam(event.x, event.y)
        if cam_x <0 or cam_y <0:
            self.coor_status_label.config(text="❌ 请点击摄像头画面区域（非黑边）", foreground="red")
            return
        # 转换为自定义坐标
        self.selected_coor = self.calc_coordinate(cam_x, cam_y)
        self.coor_status_label.config(text=f"📌 已选取绑定坐标：{self.selected_coor}", foreground="purple")
        self.save_coor_traj_btn.config(state=tk.NORMAL)
        # 恢复点击事件为建系（防止误操作）
        self.detect_canvas.unbind("<Button-1>")
        self.detect_canvas.bind("<Button-1>", self.on_cam_click)

    def save_coor_traj_bind(self):
        """保存坐标-轨迹绑定关系"""
        if self.selected_coor is None:
            messagebox.showwarning("警告", "请先选取绑定坐标！")
            return
        if not self.trajectories:
            messagebox.showwarning("警告", "暂无保存的机械臂轨迹，请先录制并保存轨迹！")
            return
        # 选择要绑定的轨迹（下拉选择，避免手动输入错误）
        traj_names = list(self.trajectories.keys())
        if not traj_names:
            return
        # 创建选择窗口
        select_win = tk.Toplevel(self.root)
        select_win.title("选择绑定轨迹")
        select_win.geometry("300x150")
        select_win.transient(self.root)
        select_win.grab_set()
        ttk.Label(select_win, text=f"将坐标{self.selected_coor}绑定到：", font=("Arial",10)).pack(pady=15)
        traj_var = tk.StringVar(value=traj_names[0])
        traj_combo = ttk.Combobox(select_win, textvariable=traj_var, values=traj_names, width=20)
        traj_combo.pack(pady=5)
        # 确认绑定
        def confirm_bind():
            traj_name = traj_var.get()
            self.coor_traj_bind[self.selected_coor] = traj_name
            self.update_coor_traj_listbox()
            self.save_coor_traj_bind_to_file()
            self.coor_status_label.config(text=f"✅ 坐标{self.selected_coor}已绑定轨迹：{traj_name}", foreground="green")
            self.save_coor_traj_btn.config(state=tk.DISABLED)
            select_win.destroy()
        ttk.Button(select_win, text="确认绑定", command=confirm_bind, width=15).pack(pady=10)

    def update_coor_traj_listbox(self):
        """更新坐标-轨迹绑定列表"""
        self.coor_traj_listbox.delete(0, tk.END)
        for coor, traj_name in self.coor_traj_bind.items():
            self.coor_traj_listbox.insert(tk.END, f"({coor[0]:4.1f},{coor[1]:4.1f}) → {traj_name.ljust(10)}")

    def delete_coor_traj_bind(self):
        """删除选中的坐标-轨迹绑定"""
        selected_idx = self.coor_traj_listbox.curselection()
        if not selected_idx:
            messagebox.showwarning("警告", "请先选择要删除的绑定关系！")
            return
        # 获取选中的绑定项
        coor_list = list(self.coor_traj_bind.keys())
        del_coor = coor_list[selected_idx[0]]
        del self.coor_traj_bind[del_coor]
        self.update_coor_traj_listbox()
        self.save_coor_traj_bind_to_file()
        self.coor_status_label.config(text=f"🗑️  已删除坐标{del_coor}的绑定关系", foreground="orange")

    def update_match_result(self):
        """更新匹配结果UI，手动触发按钮随匹配结果启用/禁用"""
        if self.matched_traj_name:
            self.match_result_label.config(text=f"✅ 匹配成功：{self.matched_traj_name}", foreground="red", font=("Arial",9,"bold"))
            self.manual_trigger_btn.config(state=tk.NORMAL if self.is_ser_connected else tk.DISABLED)
        else:
            self.match_result_label.config(text="❌ 当前无检测匹配", foreground="gray", font=("Arial",9,"bold"))
            self.manual_trigger_btn.config(state=tk.DISABLED)

    def auto_execute_matched_traj(self):
        """自动触发执行轨迹（内部调用，带状态判断）"""
        if not self.matched_traj_name or self.matched_traj_name not in self.trajectories:
            return
        # 加载匹配的轨迹并运行
        self.trajectory_nodes = self.trajectories[self.matched_traj_name].copy()
        self.update_node_listbox()
        self.toggle_run()
        self.arm_status_label.config(text=f"▶️  自动触发轨迹：{self.matched_traj_name}", foreground="purple")

    def manual_trigger_matched_traj(self):
        """手动触发匹配轨迹（核心：无时间限制，完全独立，点击即执行）"""
        if not self.is_ser_connected:
            messagebox.showwarning("警告", "请先连接ESP32串口！")
            return
        if not self.matched_traj_name or self.matched_traj_name not in self.trajectories:
            messagebox.showwarning("警告", "无有效匹配轨迹！")
            return
        if self.is_traj_running:
            messagebox.showwarning("警告", "当前已有轨迹在运行，请先停止！")
            return
        # 手动触发跳过所有自动计时，直接加载并运行轨迹
        self.trajectory_nodes = self.trajectories[self.matched_traj_name].copy()
        self.update_node_listbox()
        self.toggle_run()
        self.arm_status_label.config(text=f"📢 手动触发轨迹：{self.matched_traj_name}（无时间限制）", foreground="orange")
        # 手动触发后重置自动触发的状态（避免自动触发重复执行）
        self.reset_stable_status()

    # ---------------------- 四、ESP32机械臂串口+舵机控制相关方法 ----------------------
    def refresh_ports(self):
        """刷新串口列表"""
        try:
            self.port_list = [port.device for port in serial.tools.list_ports.comports()]
            self.port_combo['values'] = self.port_list
            if self.port_list:
                self.port_combo.current(0)
                self.arm_status_label.config(text="✅ 检测到可用串口", foreground="green")
            else:
                self.arm_status_label.config(text="❌ 未检测到可用串口", foreground="red")
        except Exception as e:
            self.port_list = []
            self.port_combo['values'] = []
            messagebox.showwarning("警告", f"刷新串口失败：{str(e)}")
            self.arm_status_label.config(text="❌ 串口刷新失败", foreground="red")

    def toggle_ser_connect(self):
        """串口连接/断开"""
        if not self.is_ser_connected:
            if not self.port_list:
                messagebox.showwarning("警告", "未检测到可用串口！")
                return
            port = self.port_combo.get()
            if not port:
                messagebox.showwarning("警告", "请选择要连接的串口！")
                return
            try:
                self.ser = serial.Serial(port=port, baudrate=self.baudrate, timeout=0.1)
                self.is_ser_connected = True
                self.ser_conn_btn.config(text="断开")
                self.arm_status_label.config(text=f"✅ 正在连接{port}，初始化舵机...", foreground="green")
                # 强制发送初始指令，同步ESP32舵机角度
                self.force_send_init_cmd()
                # 启动串口监听
                self.is_listening = True
                self.listen_thread = threading.Thread(target=self.listen_serial, daemon=True)
                self.listen_thread.start()
                self.arm_status_label.config(text=f"✅ 已连接{port}，舵机就绪", foreground="green")
            except Exception as e:
                messagebox.showerror("串口连接失败", f"错误：{str(e)}\n请检查串口是否被占用")
        else:
            self.stop_run()
            self.is_listening = False
            if self.ser and self.ser.is_open:
                self.ser.close()
            self.is_ser_connected = False
            self.ser_conn_btn.config(text="连接")
            self.arm_status_label.config(text="❌ 串口已断开", foreground="red")
        # 更新按钮状态
        self.update_btn_state()

    def force_send_init_cmd(self):
        """强制发送初始指令，同步ESP32舵机角度"""
        base = f"{self.current_angles['base']:03d}"
        arm1 = f"{self.current_angles['arm1']:03d}"
        arm2 = f"{self.current_angles['arm2']:03d}"
        claw = f"{self.current_angles['claw']:03d}"
        cmd = f"B{base}A1{arm1}A2{arm2}C{claw}\n"
        safe_ser_write(self.ser, cmd)

    def listen_serial(self):
        """串口监听，同步ESP32回传的舵机角度"""
        while self.is_listening and self.is_ser_connected:
            if self.ser and self.ser.in_waiting >0:
                try:
                    data = self.ser.readline().decode('utf-8', errors='ignore').strip()
                    if data.startswith("STATUS:"):
                        # 解析回传状态：STATUS:base,arm1,arm2,claw
                        status = data.split(":", 1)[1].split(",")
                        if len(status)==4:
                            base, arm1, arm2, claw = map(int, status)
                            # 角度夹逼，防止异常值
                            base = clamp(base, 0, 180)
                            arm1 = clamp(arm1, 0, 180)
                            arm2 = clamp(arm2, 0, 180)
                            claw = clamp(claw, 0, 180)
                            self.current_angles = {"base":base, "arm1":arm1, "arm2":arm2, "claw":claw}
                            # 非轨迹运行时同步界面，避免轨迹运行时界面闪烁
                            if not self.is_traj_running:
                                self.root.after(0, self.base_angle.set, base)
                                self.root.after(0, self.arm1_angle.set, arm1)
                                self.root.after(0, self.arm2_angle.set, arm2)
                                self.root.after(0, self.claw_angle.set, claw)
                                self.root.after(0, self.base_label.config, {"text":f"{base}°"})
                                self.root.after(0, self.arm1_label.config, {"text":f"{arm1}°"})
                                self.root.after(0, self.arm2_label.config, {"text":f"{arm2}°"})
                                self.root.after(0, self.claw_label.config, {"text":f"{claw}°"})
                    elif data and len(data) < 100:  # 过滤过长的无效数据
                        self.root.after(0, self.arm_status_label.config, {"text":f"📝 日志：{data}", "foreground":"blue"})
                except Exception as e:
                    pass  # 忽略解析错误，避免监听线程崩溃
            time.sleep(0.01)

    def send_single_servo(self, servo_name):
        """单舵机逐动发送指令，带防抖和格式强化"""
        if not self.is_ser_connected or self.is_traj_running:
            return
        # 指令防抖
        current_time = time.time()
        if current_time - self.last_send_time < self.send_interval:
            return
        self.last_send_time = current_time
        # 夹逼角度并更新缓存
        target_angle = clamp(int(eval(f"self.{servo_name}_angle.get()")), 0, 180)
        self.current_angles[servo_name] = target_angle
        # 强制3位补零，指令格式：B090A1090A2090C090\n
        base = f"{self.current_angles['base']:03d}"
        arm1 = f"{self.current_angles['arm1']:03d}"
        arm2 = f"{self.current_angles['arm2']:03d}"
        claw = f"{self.current_angles['claw']:03d}"
        cmd = f"B{base}A1{arm1}A2{arm2}C{claw}\n"
        # 安全发送指令
        if safe_ser_write(self.ser, cmd):
            # 更新界面标签
            eval(f"self.{servo_name}_label.config(text=f'{target_angle}°')")
        else:
            self.arm_status_label.config(text="❌ 指令发送失败，串口已断开", foreground="red")
            self.toggle_ser_connect()

    # ---------------------- 五、ESP32机械臂轨迹录制+管理相关方法 ----------------------
    def toggle_record(self):
        """轨迹录制暂停/继续"""
        if not self.is_ser_connected:
            messagebox.showwarning("警告", "请先连接ESP32串口！")
            return
        self.pause_record = not self.pause_record
        if self.pause_record:
            self.record_ctrl_btn.config(text="开始录制")
            self.add_node_btn.config(state=tk.NORMAL)
            self.arm_status_label.config(text="✅ 录制暂停，可添加/编辑节点", foreground="green")
        else:
            self.record_ctrl_btn.config(text="暂停录制")
            self.add_node_btn.config(state=tk.DISABLED)
            self.arm_status_label.config(text="▶️  录制中，不可添加节点", foreground="blue")
        # 更新按钮状态
        self.update_btn_state()

    def add_trajectory_node(self):
        """添加当前舵机角度为轨迹节点"""
        if not self.is_ser_connected:
            messagebox.showwarning("警告", "请先连接串口！")
            return
        if not self.pause_record:
            messagebox.showwarning("警告", "录制中不可添加节点，请先暂停！")
            return
        # 从缓存获取角度（确保是最新的）
        base = self.current_angles['base']
        arm1 = self.current_angles['arm1']
        arm2 = self.current_angles['arm2']
        claw = self.current_angles['claw']
        delay = round(self.delay_var.get(), 1)
        # 角度夹逼，防止异常值
        base = clamp(base, 0, 180)
        arm1 = clamp(arm1, 0, 180)
        arm2 = clamp(arm2, 0, 180)
        claw = clamp(claw, 0, 180)
        self.trajectory_nodes.append((base, arm1, arm2, claw, delay))
        self.update_node_listbox()
        self.arm_status_label.config(text=f"📌 已添加节点{len(self.trajectory_nodes)}，停留{delay}秒", foreground="blue")
        # 更新按钮状态
        self.update_btn_state()

    def clear_trajectory(self):
        """清空当前轨迹节点"""
        if not self.trajectory_nodes:
            return
        self.trajectory_nodes = []
        self.update_node_listbox()
        self.arm_status_label.config(text="🗑️  已清空当前轨迹", foreground="orange")
        # 更新按钮状态
        self.update_btn_state()

    def update_node_listbox(self):
        """更新轨迹节点列表"""
        self.node_listbox.delete(0, tk.END)
        node_count = len(self.trajectory_nodes)
        self.node_listbox.master.config(text=f"当前轨迹节点（共{node_count}个）")
        for idx, (base, arm1, arm2, claw, delay) in enumerate(self.trajectory_nodes, 1):
            self.node_listbox.insert(tk.END, f"节点{idx:2d}：底{base:3d} 一{arm1:3d} 二{arm2:3d} 爪{claw:3d} 停{delay:4.1f}s")

    def delete_selected_node(self):
        """删除选中的轨迹节点"""
        selected_idx = self.node_listbox.curselection()
        if not selected_idx:
            messagebox.showwarning("警告", "请先选择要删除的节点！")
            return
        del self.trajectory_nodes[selected_idx[0]]
        self.update_node_listbox()
        self.arm_status_label.config(text=f"🗑️  已删除选中节点，剩余{len(self.trajectory_nodes)}个", foreground="orange")
        # 更新按钮状态
        self.update_btn_state()

    def edit_selected_node(self):
        """编辑选中的轨迹节点"""
        selected_idx = self.node_listbox.curselection()
        if not selected_idx:
            messagebox.showwarning("警告", "请先选择要编辑的节点！")
            return
        idx = selected_idx[0]
        base, arm1, arm2, claw, delay = self.trajectory_nodes[idx]
        # 创建编辑窗口
        edit_win = tk.Toplevel(self.root)
        edit_win.title(f"编辑节点{idx+1}")
        edit_win.geometry("350x280")
        edit_win.transient(self.root)
        edit_win.grab_set()
        # 界面布局
        ttk.Label(edit_win, text=f"编辑节点{idx+1}（0-180°）", font=("Arial",10,"bold")).pack(pady=10)
        # 底盘
        ttk.Frame(edit_win).pack(fill=tk.X, padx=20)
        ttk.Label(edit_win, text="底盘：").pack(side=tk.LEFT, padx=5)
        base_var = tk.IntVar(value=base)
        ttk.Spinbox(edit_win, from_=0, to=180, textvariable=base_var, width=10).pack(side=tk.LEFT, padx=5)
        # 一级臂
        ttk.Frame(edit_win).pack(fill=tk.X, padx=20, pady=5)
        ttk.Label(edit_win, text="一级臂：").pack(side=tk.LEFT, padx=5)
        arm1_var = tk.IntVar(value=arm1)
        ttk.Spinbox(edit_win, from_=0, to=180, textvariable=arm1_var, width=10).pack(side=tk.LEFT, padx=5)
        # 二级臂
        ttk.Frame(edit_win).pack(fill=tk.X, padx=20, pady=5)
        ttk.Label(edit_win, text="二级臂：").pack(side=tk.LEFT, padx=5)
        arm2_var = tk.IntVar(value=arm2)
        ttk.Spinbox(edit_win, from_=0, to=180, textvariable=arm2_var, width=10).pack(side=tk.LEFT, padx=5)
        # 夹爪
        ttk.Frame(edit_win).pack(fill=tk.X, padx=20, pady=5)
        ttk.Label(edit_win, text="夹爪：").pack(side=tk.LEFT, padx=5)
        claw_var = tk.IntVar(value=claw)
        ttk.Spinbox(edit_win, from_=0, to=180, textvariable=claw_var, width=10).pack(side=tk.LEFT, padx=5)
        # 停留时间
        ttk.Frame(edit_win).pack(fill=tk.X, padx=20, pady=5)
        ttk.Label(edit_win, text="停留时间：").pack(side=tk.LEFT, padx=5)
        delay_var = tk.DoubleVar(value=delay)
        ttk.Spinbox(edit_win, from_=0.1, to=10.0, increment=0.1, textvariable=delay_var, width=10).pack(side=tk.LEFT, padx=5)
        # 保存按钮
        def save_edit():
            new_base = clamp(base_var.get(),0,180)
            new_arm1 = clamp(arm1_var.get(),0,180)
            new_arm2 = clamp(arm2_var.get(),0,180)
            new_claw = clamp(claw_var.get(),0,180)
            new_delay = round(delay_var.get(),1)
            self.trajectory_nodes[idx] = (new_base, new_arm1, new_arm2, new_claw, new_delay)
            self.update_node_listbox()
            self.arm_status_label.config(text=f"✏️  已编辑节点{idx+1}", foreground="blue")
            edit_win.destroy()
        ttk.Button(edit_win, text="保存修改", command=save_edit, width=15).pack(pady=15)

    def save_trajectory(self):
        """保存当前轨迹"""
        if not self.trajectory_nodes:
            messagebox.showwarning("警告", "当前无轨迹节点，无法保存！")
            return
        # 获取轨迹名称
        traj_name = simpledialog.askstring("保存轨迹", "请输入轨迹名称：", initialvalue=f"轨迹{len(self.trajectories)+1}")
        if not traj_name or traj_name.strip()=="":
            return
        traj_name = traj_name.strip()
        # 保存轨迹
        self.trajectories[traj_name] = self.trajectory_nodes.copy()
        self.traj_combo['values'] = list(self.trajectories.keys())
        if self.save_trajectories_to_file():
            self.arm_status_label.config(text=f"💾 已保存轨迹：{traj_name}", foreground="green")
        # 更新按钮状态
        self.update_btn_state()

    def delete_trajectory(self):
        """删除选中的保存轨迹"""
        selected = self.traj_combo.get()
        if not selected or selected not in self.trajectories:
            messagebox.showwarning("警告", "请选择要删除的轨迹！")
            return
        # 二次确认
        if not messagebox.askyesno("确认删除", f"是否确定删除轨迹「{selected}」？"):
            return
        del self.trajectories[selected]
        self.traj_combo['values'] = list(self.trajectories.keys())
        self.traj_combo.set("")
        if self.save_trajectories_to_file():
            self.arm_status_label.config(text=f"❌ 已删除轨迹：{selected}", foreground="orange")
        # 更新按钮状态
        self.update_btn_state()

    def load_selected_trajectory(self):
        """加载选中的保存轨迹"""
        selected = self.traj_combo.get()
        if not selected or selected not in self.trajectories:
            messagebox.showwarning("警告", "请选择有效的轨迹！")
            return
        self.trajectory_nodes = self.trajectories[selected].copy()
        self.update_node_listbox()
        self.arm_status_label.config(text=f"📂 已加载轨迹：{selected}", foreground="green")
        # 更新按钮状态
        self.update_btn_state()

    # ---------------------- 六、ESP32机械臂轨迹运行相关方法 ----------------------
    def toggle_run(self):
        """轨迹运行/停止"""
        if not self.is_ser_connected:
            messagebox.showwarning("警告", "请先连接串口！")
            return
        if not self.trajectory_nodes:
            messagebox.showwarning("警告", "当前无轨迹节点，无法运行！")
            return
        if not self.is_traj_running:
            self.is_traj_running = True
            self.is_traj_paused = False
            self.run_btn.config(state=tk.DISABLED)
            self.pause_btn.config(state=tk.NORMAL, text="暂停")
            self.stop_run_btn.config(state=tk.NORMAL)
            self.root.config(cursor="wait")
            loop_tip = "【循环】" if self.loop_run.get() else ""
            self.arm_status_label.config(text=f"▶️  {loop_tip}轨迹启动中...", foreground="purple")
            # 启动轨迹运行线程
            self.run_thread = threading.Thread(target=self.run_trajectory, daemon=True)
            self.run_thread.start()
        else:
            self.stop_run()
        # 更新按钮状态
        self.update_btn_state()

    def run_trajectory(self):
        """轨迹运行核心逻辑，支持循环+运行完成标记，插值平滑运行"""
        total_nodes = len(self.trajectory_nodes)
        while self.is_traj_running:
            for idx, (t_base, t_arm1, t_arm2, t_claw, delay) in enumerate(self.trajectory_nodes, 1):
                if not self.is_traj_running:
                    break
                # 暂停时阻塞
                while self.is_traj_paused and self.is_traj_running:
                    time.sleep(0.1)
                    self.root.after(0, lambda: self.arm_status_label.config(text="⏸️  轨迹已暂停", foreground="orange"))
                if not self.is_traj_running:
                    break
                # 获取当前角度（确保是最新的）
                c_base = self.current_angles['base']
                c_arm1 = self.current_angles['arm1']
                c_arm2 = self.current_angles['arm2']
                c_claw = self.current_angles['claw']
                # 计算插值步数，确保每一步都平滑
                steps = [abs(t_base-c_base), abs(t_arm1-c_arm1), abs(t_arm2-c_arm2), abs(t_claw-c_claw)]
                max_steps = max(steps) if sum(steps) > 0 else 1
                # 逐步插值转动，避免舵机突变
                for step in range(max_steps + 1):
                    if not self.is_traj_running or self.is_traj_paused:
                        break
                    # 计算当前步的角度（线性插值）
                    s_base = clamp(round(c_base + (t_base - c_base) * step / max_steps), 0, 180)
                    s_arm1 = clamp(round(c_arm1 + (t_arm1 - c_arm1) * step / max_steps), 0, 180)
                    s_arm2 = clamp(round(c_arm2 + (t_arm2 - c_arm2) * step / max_steps), 0, 180)
                    s_claw = clamp(round(c_claw + (t_claw - c_claw) * step / max_steps), 0, 180)
                    # 发送指令（3位补零，确保ESP32解析正确）
                    cmd = f"B{s_base:03d}A1{s_arm1:03d}A2{s_arm2:03d}C{s_claw:03d}\n"
                    safe_ser_write(self.ser, cmd)
                    # 更新缓存和界面（仅主线程更新）
                    self.current_angles = {"base":s_base, "arm1":s_arm1, "arm2":s_arm2, "claw":s_claw}
                    self.root.after(0, self.base_angle.set, s_base)
                    self.root.after(0, self.arm1_angle.set, s_arm1)
                    self.root.after(0, self.arm2_angle.set, s_arm2)
                    self.root.after(0, self.claw_angle.set, s_claw)
                    self.root.after(0, self.base_label.config, {"text":f"{s_base}°"})
                    self.root.after(0, self.arm1_label.config, {"text":f"{s_arm1}°"})
                    self.root.after(0, self.arm2_label.config, {"text":f"{s_arm2}°"})
                    self.root.after(0, self.claw_label.config, {"text":f"{s_claw}°"})
                    # 更新运行状态
                    loop_tip = "【循环】" if self.loop_run.get() else ""
                    self.root.after(0, self.arm_status_label.config, {
                        "text":f"▶️  {loop_tip}运行中：节点{idx}/{total_nodes} 步{step}/{max_steps}",
                        "foreground":"purple"
                    })
                    time.sleep(0.015)  # 舵机转动间隔，避免过快
            # 节点停留（最后一个节点也停留）
            if self.is_traj_running and not self.is_traj_paused:
                start = time.time()
                loop_tip = "【循环】" if self.loop_run.get() else ""
                while (time.time() - start) < delay and self.is_traj_running and not self.is_traj_paused:
                    self.root.after(0, self.arm_status_label.config, {
                        "text":f"⏳  {loop_tip}停留中：剩余{round(delay - (time.time()-start),1)}s",
                        "foreground":"blue"
                    })
                    time.sleep(0.1)
            # 未开启循环则退出运行
            if not self.loop_run.get():
                break
        # 运行结束恢复状态 + 标记轨迹完成，允许重新触发
        self.root.after(0, self.stop_run)
        self.root.after(0, lambda: setattr(self, 'traj_finished_flag', True))
        self.root.after(0, lambda: setattr(self, 'is_triggered', False))

    def toggle_pause(self):
        """轨迹暂停/继续"""
        if not self.is_traj_running:
            return
        self.is_traj_paused = not self.is_traj_paused
        if self.is_traj_paused:
            self.pause_btn.config(text="继续")
            self.arm_status_label.config(text="⏸️  轨迹已暂停", foreground="orange")
        else:
            loop_tip = "【循环】" if self.loop_run.get() else ""
            self.pause_btn.config(text="暂停")
            self.arm_status_label.config(text=f"▶️  {loop_tip}轨迹继续运行", foreground="purple")

    def stop_run(self):
        """停止轨迹运行，恢复所有状态"""
        self.is_traj_running = False
        self.is_traj_paused = False
        self.run_btn.config(text="一键运行", state=tk.NORMAL)
        self.pause_btn.config(state=tk.DISABLED, text="暂停/继续")
        self.stop_run_btn.config(state=tk.DISABLED)
        self.root.config(cursor="")
        if self.is_ser_connected:
            self.arm_status_label.config(text="✅ 轨迹已停止，舵机就绪", foreground="green")
        # 轨迹停止后，重置触发标记，允许重新检测/手动触发
        self.is_triggered = False
        self.traj_finished_flag = True
        # 更新按钮状态
        self.update_btn_state()

    # ---------------------- 窗口关闭清理 ----------------------
    def on_closing(self):
        """窗口关闭时彻底清理资源，防止内存泄漏"""
        # 停止YOLO检测，释放摄像头
        self.stop_yolo_detection()
        # 停止轨迹运行
        self.stop_run()
        # 关闭串口监听和串口
        self.is_listening = False
        if self.ser and self.ser.is_open:
            self.ser.close()
        # 释放OpenCV资源
        cv2.destroyAllWindows()
        # 销毁主窗口
        self.root.destroy()

# ---------------------- 程序入口 ----------------------
if __name__ == "__main__":
    # 自动安装依赖（首次运行），增加异常捕获
    required_packages = [
        "ultralytics", "opencv-python", "Pillow", 
        "pyserial", "numpy", "tkinter"
    ]
    try:
        import ultralytics, cv2, PIL, serial, numpy, tkinter
    except ImportError as e:
        print(f"检测到缺失依赖：{e.name}，正在自动安装...")
        print("⚠️  安装过程可能需要1-5分钟，请耐心等待（需联网）")
        try:
            import subprocess
            # 升级pip
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            # 安装依赖
            for pkg in required_packages:
                subprocess.check_call([sys.executable, "-m", "pip", "install", pkg], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("✅ 所有依赖安装完成，正在启动程序...")
        except Exception as install_err:
            print(f"❌ 依赖安装失败：{str(install_err)}")
            print("请手动执行以下命令安装依赖：")
            print("pip install ultralytics opencv-python Pillow pyserial numpy")
            input("按回车键退出...")
            sys.exit(1)
    # 启动GUI主程序
    root = tk.Tk()
    app = YOLOv8ArmController(root)
    root.mainloop()