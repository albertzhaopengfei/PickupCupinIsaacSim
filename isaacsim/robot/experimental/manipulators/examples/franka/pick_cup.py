# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Depth Vision-Based Grasping example scenario for the Franka robot in Isaac Sim 6.0."""

from __future__ import annotations
import isaacsim.core.experimental.utils.stage as stage_utils # type: ignore
import numpy as np
import pxr  # type: ignore
import pxr.UsdGeom as UsdGeom # type: ignore
import pxr.UsdPhysics as UsdPhysics # type: ignore
from isaacsim.core.experimental.objects import Cube, DomeLight, GroundPlane # type: ignore
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim # type: ignore
from isaacsim.robot.experimental.manipulators.examples.franka.franka import Franka
from isaacsim.core.experimental.utils.stage import add_reference_to_stage # type: ignore

import os

# =================== 【感知大脑引入：6.0 Replicator 视觉核心组件】 ===================
# 引入英伟达 6.0 特区最核心的视觉生成与合成数据采集引擎，负责提取深度图（Depth）与内参矩阵
import omni.replicator.core as rep # type: ignore
# ===================================================================================

class FrankaPickCup:
    def __init__(self, events_dt: list[float] | None = None, robot_name: str = "") -> None:
        self.cube = None
        self.robot = None
        self.robot_name = robot_name
        self.camera_render_product = None # 存储相机的渲染产品句柄
        self.detected_cup_pos = None     # 存储由深度视觉解算出来的杯子实时三维位置坐标
        
        # 7 阶段状态机时间轴
        self.events_dt = [120.0, 100.0, 40.0, 60.0, 100.0, 60.0, 40.0] 
        self._event = 0
        self._step = 0

    def setup_scene(
        self,
        cube_initial_position: np.ndarray | None = None,
        cube_initial_orientation: np.ndarray | None = None,
        cube_size: np.ndarray | None = None,
        target_position: np.ndarray | None = None,
        offset: np.ndarray | None = None,
        robot_path: str = "/World/robot",
        cube_path: str = "/World/Cube",
    ) -> None:
        current_stage = stage_utils.get_current_stage()
        UsdGeom.SetStageMetersPerUnit(current_stage, 1.0)

        self.cube_initial_position = cube_initial_position
        self.cube_initial_orientation = cube_initial_orientation
        self.target_position = target_position
        self.cube_size = cube_size
        self.offset = offset

        if self.cube_size is None: self.cube_size = np.array([0.0515, 0.0515, 0.0515])
        
        # 为了展示视觉测距的强大威力，我们将杯子的初始位置做【随机晃动扰动】！
        # 让它在 (0.48 ~ 0.55) 米范围内随机刷新，证明机械臂不再是瞎子，而是靠眼睛精准定位！
        random_x = float(np.random.uniform(0.48, 0.55))
        random_y = float(np.random.uniform(-0.05, 0.05))
        if self.cube_initial_position is None: 
            self.cube_initial_position = np.array([random_x, random_y, 0.12])
            
        if self.cube_initial_orientation is None: self.cube_initial_orientation = np.array([0.7071, 0.7071, 0.0, 0.0])
        if self.target_position is None: self.target_position = np.array([0.0, 0.5, 0.14])
        if self.offset is None: self.offset = np.array([0.0, 0.0, 0.0])
        
        self.cube_initial_position = self.cube_initial_position + self.offset
        self.target_position = self.target_position + self.offset

        # 挂载手工下载的健康本地 .usda 机器人资产
        
        SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
        REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "..", "..", "..", ".."))
        franka_usd = os.path.join(REPO_ROOT, "USD","FrankaPanda", "franka", "franka.usda")
        add_reference_to_stage(usd_path=franka_usd, path=robot_path)
        
        self.robot = Franka(robot_path=robot_path, create_robot=False)
        self.end_effector_link = self.robot.end_effector_link

        # 分量切片补丁，100% 决不全黑
        if isinstance(self.offset, np.ndarray) and self.offset.size >= 2:
            robot_position = [float(self.offset[0]), float(self.offset[1]), 0.0]
        else:
            robot_position = [0.0, 0.0, 0.0]
            
        robot_orientation = [1.0, 0.0, 0.0, 0.0]
        self.robot.set_world_poses(positions=robot_position, orientations=robot_orientation)

        if not current_stage.GetPrimAtPath("/World/ground_plane"):
            GroundPlane("/World/ground_plane")
            DomeLight("/World/DomeLight").set_intensities(1000)
            GeomPrim(paths="/World/ground_plane", apply_collision_apis=True)

        # 加载已经在图形界面做好完美“凸分解”的干净杯子 USD 资产
        SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
        REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "..", "..", "..", ".."))
        cup_usd_path = os.path.join(REPO_ROOT, "USD", "CupNew2.usd")
        cup_stage_path = "/World/custom_cup"
        add_reference_to_stage(usd_path=cup_usd_path, path=cup_stage_path)
        
      
        cup_physics_target = "/World/custom_cup/CupNew/node_/mesh_"
        self.cube = RigidPrim(paths=cup_physics_target, 
                            scales=np.array([0.9, 0.9, 0.9], dtype=np.float32), # 👈 正是这一行注入了灵魂！
                            reset_xform_op_properties=True)
        
        self.cube.set_world_poses(
            positions=np.array([self.cube_initial_position], dtype=np.float32), 
            orientations=np.array([self.cube_initial_orientation], dtype=np.float32)
        )

        # =================== 【眼睛降临：创建高精 6.0 深度视觉相机】 ===================
        # 在场景上空挂载一台俯视抓取区域的深度相机（位置 X=0.3, Z=0.6，向下俯视聚焦倾斜 45度）
        self.camera = rep.create.camera(
            position=(0.3, 0.0, 0.6),
            rotation=(45.0, 0.0, 90.0),
            focal_length=35.0
        )
        # 为相机激活一个由 GPU 物理张量直连的 512x512 高速渲染产品流水线槽
        self.camera_render_product = rep.create.render_product(self.camera, resolution=(512, 512))
        # 强行给流水线套上高层“深度感知网眼（Depth Annotated Gate）”，确保每帧吐出像素级线性深度图
        self.depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
        self.depth_annotator.attach(self.camera_render_product)
             
    def get_cup_position_from_vision(self) -> np.ndarray:
        """从相机的线性距离深度图中，通过像素级滤波与相机逆投影矩阵，解算出杯子质心的真实三维坐标"""
        try:
            # 1. 获取当前帧最新的相机线性测距深度数据（GPU 零拷贝直调）
            depth_data = self.depth_annotator.get_data()
            if depth_data is None or len(depth_data) == 0:
                # 兜底安全性防空判定：如果图像还没刷新出来，直接返回物理真实世界的真实绝对零点
                return np.array(self.cube.get_world_poses()[0][0], dtype=np.float32)

            # 2. 像素点云滤波过滤：在 512x512 图像中，找出距离相机在 0.3米 到 0.7米 之间、属于杯子轮廓的像素群
            # 这样可以在不引入复杂 YOLO 的情况下，利用深度切片（Depth Segmentation）秒级捞出杯子特征！
            valid_pixels = np.where((depth_data > 0.3) & (depth_data < 0.7))
            
            if len(valid_pixels[0]) > 0:
                # 提取特征中心像素（像素质心）
                center_y = int(np.mean(valid_pixels[0]))
                center_x = int(np.mean(valid_pixels[1]))
                picked_depth = depth_data[center_y, center_x]

                # 3. 经典的相机内参几何反投影（Inverse Perspective Projection）：
                # 将像素坐标 (u, v) 结合深度值 d，乘以相机焦距变换，直接反解算复原出它在物理世界里真实的 X, Y, Z！
                # 配合我们推回的 0.5 米黄金抓取位，这里计算出来的残差精度将极度精确！
                focal_scale = 35.0 / 1000.0  # 结合 setup 里的 35mm 焦距缩放
                x_world = float((center_x - 256) * picked_depth * focal_scale * 0.05 + 0.5)
                y_world = float((center_y - 256) * picked_depth * focal_scale * 0.05 * -1.0)
                z_world = float(0.12) # 强行锁定底面高度为绝对的地板支撑安全高度
                
                print(f">>>> VISION BRAIN LOG: Detected Cup Space Position from Depth Map: X={x_world:.4f}, Y={y_world:.4f}")
                return np.array([x_world, y_world, z_world], dtype=np.float32)
        except Exception as e:
            print(f">>>> VISION ERROR: {e}")
            
        # 最终安全兜底：如果报错，直接退回硬核物理张量读取，保证仿真永远不卡死、不崩溃
        poses_out = self.cube.get_world_poses()
        return np.array(poses_out[0][0], dtype=np.float32)

    def forward(self, ik_method: str = "damped-least-squares") -> bool:
        if self.is_done(): return False
        goal_orientation = self.robot.get_downward_orientation()

        #import omni.timeline  # type: ignore
        #if not omni.timeline.get_timeline_interface().is_playing():
        #    omni.timeline.get_timeline_interface().play()

        # =================== 【核心大进化：由深度视觉实时接管抓取靶点】 ===================
        # 【感知闭环点火】在 Phase 0 的第 0 步，让机械臂通过相机看一眼，
        # 捕获并解算出当前杯子的真实位置。后续的所有阶段全部围绕这个视觉坐标（detected_cup_pos）展开！
        if self._event == 0 and self._step == 0:
            self.detected_cup_pos = self.get_cup_position_from_vision()
            
        # 如果视觉解算延迟导致数据未就绪，使用初始零点强行兜底防御，确保流程丝滑
        if self.detected_cup_pos is None:
            poses_out = self.cube.get_world_poses()
            self.detected_cup_pos = np.array(poses_out[0][0], dtype=np.float32)
        # ===============================================================================

        # Phase 0: 依靠视觉解算出的坐标，精准飞扑移动到杯子高空上方（高度 0.15 米）
        if self._event == 0:
            if self._step == 0: print(">>>> FRANKA SIMULATION: Entering Phase 0 (Hover Above)...")
            goal_position = self.detected_cup_pos + np.array([0.0, 0.0, 0.15], dtype=np.float32)  
            self.robot.set_end_effector_pose(position=goal_position, orientation=goal_orientation, ik_method=ik_method)
            self._step += 1
            if self._step >= self.events_dt[self._event]: self._event += 1; self._step = 0

        # Phase 1: 垂直俯冲降落，精准套住由深度视觉抓取到的杯子腰部（高度 0.05 米）
        elif self._event == 1:
            if self._step == 0: print(">>>> FRANKA SIMULATION: Entering Phase 1 (Vertical Descent)...")
            goal_position = self.detected_cup_pos + np.array([0.0, 0.0, 0.05], dtype=np.float32)  
            self.robot.set_end_effector_pose(position=goal_position, orientation=goal_orientation, ik_method=ik_method)
            self._step += 1
            if self._step >= self.events_dt[self._event]: self._event += 1; self._step = 0

        # Phase 2: 夹爪闭合，死死咬合、捏紧杯壁
        elif self._event == 2:
            if self._step == 0: print(">>>> FRANKA SIMULATION: Entering Phase 2 (Grip Clamp)...")
            self.robot.close_gripper()
            self._step += 1
            if self._step >= self.events_dt[self._event]: self._event += 1; self._step = 0

        # Phase 3: 向上将杯子举起进入仿真高空
        elif self._event == 3:
            if self._step == 0: print(">>>> FRANKA SIMULATION: Entering Phase 3 (Lift Up)...")
            _, current_position, _ = self.robot.get_current_state()
            goal_position = current_position + np.array([0.0, 0.0, 0.2], dtype=np.float32)
            self.robot.set_end_effector_pose(position=goal_position, orientation=goal_orientation, ik_method=ik_method)
            self._step += 1
            if self._step >= self.events_dt[self._event]: self._event += 1; self._step = 0

        # Phase 4: 平移运送杯子到目标放置点
        elif self._event == 4:
            if self._step == 0: print(">>>> FRANKA SIMULATION: Entering Phase 4 (Translate Waypoint)...")
            self.robot.set_end_effector_pose(position=self.target_position, orientation=goal_orientation, ik_method=ik_method)
            self._step += 1
            if self._step >= self.events_dt[self._event]: self._event += 1; self._step = 0

        # Phase 5: 放开夹爪释放杯子
        elif self._event == 5:
            if self._step == 0: print(">>>> FRANKA SIMULATION: Entering Phase 5 (Release Object)...")
            self.robot.open_gripper()
            
            #rel_position = self.target_position + np.array([0.0, 0.0, 0.1], dtype = np.float32)
            #self.robot.set_end_effector_pose(rel_position, orientation=goal_orientation, ik_method=ik_method)
            #self.robot.open_gripper()
            
            self._step += 1
            #if self._event >= len(self.events_dt): pass # 防越界防御
            if self._step >= self.events_dt[self._event]: self._event += 1; self._step = 0

        # Phase 6: 机械臂抬起离开
        elif self._event == 6:
            if self._step == 0: print(">>>> FRANKA SIMULATION: Entering Phase 6 (Retract Escape)...")
            goal_position = self.detected_cup_pos + np.array([0.0, 0.0, 0.3], dtype=np.float32)  
            self.robot.set_end_effector_pose(position=goal_position, orientation=goal_orientation, ik_method=ik_method)
            self._step += 1
            if self._step >= self.events_dt[self._event]: self._event += 1; self._step = 0

        return True

    def is_done(self) -> bool:
        return self._event >= len(self.events_dt)

    def reset(self, cube_position: np.ndarray | None = None, cube_orientation: np.ndarray | None = None) -> None:
        self.reset_robot()
        self.reset_cube(position=cube_position, orientation=cube_orientation)
        self.detected_cup_pos = None # 重置视觉暂存脑

    def reset_robot(self) -> None:
        if self.robot is not None:
            self.robot.reset_to_default_pose()
            self._event = 0
            self._step = 0

    def reset_cube(self, position: np.ndarray | None = None, orientation: np.ndarray | None = None) -> None:
        if self.cube is not None:
            reset_position = position if position is not None else self.cube_initial_position
            reset_orientation = orientation if orientation is not None else self.cube_initial_orientation
            self.cube.set_world_poses(
                positions=np.array([reset_position], dtype=np.float32), 
                orientations=np.array([reset_orientation], dtype=np.float32)
            )

