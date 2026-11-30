| 维度 | 建议取值 |
|---|---|
| 手臂方式 | 单臂、双臂同步、双臂异步、交接 |
| 物体数量 | 1、2、3+ |
| 目标类型 | 绝对位置、相对位置、容器、堆叠、开合、动态接触 |
| 姿态要求 | 无、方向约束、精确对齐 |
| 语义辨别 | 无、颜色、尺寸、材质、物体类别 |
| 时间结构 | 单阶段、两阶段、长序列 |
| 动力学 | 准静态、持续运动、冲击/倾倒 |
| 轨迹统计 | 帧数、夹爪切换次数、双臂切换次数、动作路径长度 |



| 关系 | 任务例子 | 用来研究什么 |
|---|---|---|
| 同技能、不同物体 | click_bell ↔ click_alarmclock、handover_block ↔ handover_mic、open_laptop ↔ open_microwave | 正迁移、技能复用 |
| 相同技能、不同长度 | stack_blocks_two ↔ stack_blocks_three、stack_bowls_two ↔ stack_bowls_three | 长时序扩展、课程学习 |
| 相似输入、不同目标 | place_a2b_left ↔ place_a2b_right、place_object_scale ↔ place_object_stand | 条件目标冲突、语言是否真正控制动作 |
| 相似动作、不同约束 | shake_bottle ↔ shake_bottle_horizontally、blocks_ranking_rgb ↔ blocks_ranking_size | 方向与语义条件干扰 |
| 不相关任务 | click_bell ↔ place_burger_fries ↔ open_microwave | 模型容量和通用梯度干扰 |


|  | 单臂 | 双臂/交接 |
|---|---|---|
| 原子任务 | 基础抓取、按压、单物体放置 | 数量可能较少 |
| 复合任务 | 开合、工具、动态、单臂多阶段 | 双臂搬运、多物体、交接 |
