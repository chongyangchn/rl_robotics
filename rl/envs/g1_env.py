import mujoco
import numpy as np
import torch

class G1Env:
    def __init__(self, xml_path):
        # -------- 1. 加载模型 --------
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)


        # -------- 2. 动作重复与时间步长 --------
        self.action_repeat = 2 
        self.dt = self.model.opt.timestep * self.action_repeat


        # ---------- 3 动作与控制相关信息 + 观测量信息----------
        self.num_joints = self.model.nq - 7     # 关节数量：29
        self.action_dim = self.model.nu         # 动作维度29 (双腿：6 × 2 = 12 ；腰部：3；双臂：7 × 2 = 14；) (合计：12 + 3 + 14 = 29)
        self.obs_dim = 11 + 2 + 2 * self.num_joints + self.action_dim   

        # 关节限位
        self.joint_low = self.model.actuator_ctrlrange[:, 0] # 获取XML中定义的关节限位
        self.joint_high = self.model.actuator_ctrlrange[:, 1] # 获取XML中定义的关节限位
        self.joint_qpos_idx = slice(7, self.model.nq)  # 关节位置索引（跳过基座 7 维）
        self.joint_qvel_idx = slice(6, self.model.nv)  # 关节速度索引（跳过基座 6 维）

        
        print(f"[Env] Loaded G1 | 控制量维度={self.action_dim} | 观测量维度={self.obs_dim} | 时间步长{self.dt:.3f}s")




    # 1、获取观测量
    def _get_obs(self):
        """
        观测量的信息
        mujoco返回的数据是numpy类型，计算时是tensor类型，数据转换最好在rolloutbuffer里进行
        MuJoCo (CPU)  →  _get_obs()  →  RolloutBuffer  →  PPO update (GPU)
        在 buffer 里存 numpy，更新时批量转
        """
        # 观测量信息：
        # 基座与传感器
        base_height = self.data.qpos[2:3]
        base_quant = self.data.qpos[3:7]
        torso_angvel = self.qvel[3:6]
        torso_acc = np.zeros(3)
        joint_pos = self.data.qpos[7:]  # (29,)
        joint_vel = self.data.qvel[6:]  # (29,)

        obs = np.concatenate([
            base_height,
            base_quant,
            torso_angvel,
            torso_acc,
            joint_pos,
            joint_vel
        ])
        return obs
    
      
    def _is_done(self):
        height = self.data.qpos[2]

        if height < 0.6 or height > 1.0:
            return True
        
        return False
    
    # def 

    # 环境重置
    def reset(self):
        """重置仿真状态"""
        # 1. 物理重置
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)


    # 环境交互
    def step(self, action):


        action = np.clamp(action, -1.0, 1.0)

        obs = self._get_obs()
        reward = self._caculate_reward()
        is_done = self._is_done()
        info = {}

        return obs, reward, is_done, info

    def _caculate_reward(self):
        total_reward = 0
        return total_reward


    
        
