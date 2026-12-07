# REE-PINNs 增强方案

## 改进目标

在现有纯物理驱动的 PINNs 基础上，集成实测稀土数据、黏土矿物、基岩类型、pH 等地质化学数据，实现物理约束与数据驱动的双驱动建模，提升稀土分布预测精度。

## 改进方程（考虑空间异质性）

$$\frac{\partial C}{\partial t} = D(x) \cdot \frac{\partial^2 C}{\partial z^2} - u \cdot \frac{\partial C}{\partial z} - k_{ads}(x) \cdot C + S(x)$$

其中:

- $D(x) = D_0 \cdot f_{clay}(clay) \cdot f_{bedrock}(bedrock)$
- $k_{ads}(x) = k_0 \cdot g_{clay}(clay) \cdot g_{pH}(pH)$

假设: 黏土含量越高，吸附越强，LREE/HREE 比值越高

target_ratio = 1.0 + clay_content * self.clay_fractionation_factor

假设: pH 影响稀土的吸附解吸平衡

实际关系需要根据地球化学模型确定。
