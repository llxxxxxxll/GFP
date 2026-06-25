\# sfGFP荧光亮度突变筛选预测代码

本项目基于ESM2蛋白预训练模型提取氨基酸序列特征，随机森林回归预测荧光亮度，批量生成突变序列并筛选最优候选。



\## 1. 环境搭建

\### 1.1 新建虚拟环境（推荐，避免库冲突）

Windows：

python -m venv env

env\\Scripts\\activate



Mac/Linux：

python3 -m venv env

source env/bin/activate



\### 1.2 安装全部依赖包

pip install -r requirements.txt



\## 2. 文件说明

\- main.py：完整运行主程序，包含训练、突变生成、特征提取、亮度预测、候选筛选、结果导出全流程

\- requirements.txt：项目全部依赖库版本

\- my\_top\_brightness\_candidates.csv：程序运行后自动输出的最优突变结果文件



\## 3. 运行代码

激活虚拟环境后，直接执行：

python main.py

运行完毕自动生成CSV候选结果文件。



\## 4. 可调参数（在main.py最上方常量区域修改）

1\. N\_CANDIDATES\_TO\_GENERATE：生成突变序列总数量

2\. TOP\_N\_SELECT：最终保留亮度最高的序列条数

3\. MAX\_MUTATIONS：单条序列最多突变位点数量

4\. sfGFP\_WT\_sequence：野生型模板氨基酸序列



\## 复现说明

仓库代码完整闭环，安装依赖后直接运行即可完整复现AI蛋白设计、预测、筛选全流程。

