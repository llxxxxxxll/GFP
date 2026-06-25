import os
import re
import random
import warnings
import numpy as np
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# 忽略警告
warnings.filterwarnings('ignore')

# ====================== 全局常量配置（自行修改为你电脑解压后的真实路径） ======================
# 本地解压后的文件夹路径，r""避免转义符报错
DATA_DIR = r"C:\Users\lenovo\Desktop\2026Protein Design"
TRAIN_DATA_FILE = os.path.join(DATA_DIR, "GFP_data.xlsx")
WT_SEQ_FILE = os.path.join(DATA_DIR, "AAseqs of 5 GFP proteins_20260511.txt")
EXCLUSION_FILE = os.path.join(DATA_DIR, "Exclusion_List.csv")

# ESM模型与突变参数
ESM_MODEL_NAME = "esm2_t12_35M_UR50D"
MAX_MUTATIONS = 6
N_CANDIDATES_TO_GENERATE = 500
TOP_N_SELECT = 6

# 硬件自动选择GPU/CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'Using device: {DEVICE}')

# 固定随机种子，保证实验复现
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
print("Loading training data...")
try:
    # 先查看全部sheet名称，找不到Brightness时可替换sheet名
    excel_check = pd.ExcelFile(TRAIN_DATA_FILE)
    print("Excel内所有工作表：", excel_check.sheet_names)
    gfp_df = pd.read_excel(TRAIN_DATA_FILE, sheet_name='Brightness')
    print(f"Loaded {len(gfp_df)} rows from {TRAIN_DATA_FILE}")
except FileNotFoundError:
    print(f"Error: Training data file not found at {TRAIN_DATA_FILE}")
    exit()
print("Loading WT protein sequence...")
sfGFP_WT_sequence = None
try:
    with open(WT_SEQ_FILE, 'r') as f:
        header = ""
        seq_lines = []
        for line in f:
            if line.startswith('>'):
                # 判断上一条序列是否为目标sfGFP
                if "sfGFP" in header and seq_lines:
                    sfGFP_WT_sequence = "".join(seq_lines).strip()
                    break
                # 重置，读取新序列头
                header = line.strip()
                seq_lines = []
            else:
                seq_lines.append(line.strip())
        # 处理文件末尾最后一条序列
        if sfGFP_WT_sequence is None and "sfGFP" in header and seq_lines:
            sfGFP_WT_sequence = "".join(seq_lines).strip()
    print(f"Found sfGFP WT sequence (Length: {len(sfGFP_WT_sequence)})")
except FileNotFoundError:
    print(f"Error: WT sequence file not found at {WT_SEQ_FILE}")
    exit()# —— 2.3 加载排除列表 ——
print("Loading exclusion list...")
try:
    exclusion_df = pd.read_csv(EXCLUSION_FILE)
    # 匹配CSV真实列名 Sequence
    exclusion_sequences = set(exclusion_df['Sequence'].astype(str))
    print(f"Loaded {len(exclusion_sequences)} sequences into exclusion list.")
except FileNotFoundError:
    print(f"Error: Exclusion list file not found at {EXCLUSION_FILE}")
    exclusion_sequences = set()
    print("Warning: Proceeding without an exclusion list.")
except KeyError:
    print(f"Error: Column 'Sequence' not found in {EXCLUSION_FILE}")
    exclusion_sequences = set()
    print("Warning: Proceeding without an exclusion list.")
# —— 2.4 预处理训练数据 ——
print("Preprocessing training data...")
# 筛选GFP type等于sfGFP的数据
sfGFP_train_df = gfp_df[gfp_df['GFP type'] == 'sfGFP'].copy()
print(f"Filtered down to {len(sfGFP_train_df)} sfGFP entries.")
# 定义函数：根据突变字符串生成完整序列
def generate_mutated_sequence(mutation_str, wt_sequence):
    """
    根据突变描述字符串和野生型序列生成突变后的完整序列。
    mutation_str: e.g., "WT", "G101A", "A12B:C34D"
    wt_sequence: 野生型氨基酸序列字符串
    """
    if not isinstance(mutation_str, str) or not wt_sequence:
        return None
    if mutation_str.strip().upper() == 'WT':
        return wt_sequence

    # 转列表，氨基酸字符可修改
    sequence = list(wt_sequence)
    mutations = mutation_str.split(':')
    valid_mutation_count = 0

    try:
        for mut in mutations:
            match = re.match(r'([A-Z])(\d+)([A-Z-.*])$', mut.strip(), re.IGNORECASE)
            if match:
                original_aa, pos, new_aa = match.groups()
                pos = int(pos) - 1  # 转为程序0起始索引

                # 校验突变位置合法性
                if pos < 0 or pos >= len(sequence):
                    print(f"Warning: Invalid position {pos+1} in mutation '{mut}' for sequence length {len(sequence)}. Skip")
                    continue

                # 校验原始氨基酸是否匹配（仅告警不阻断）
                if sequence[pos].upper() != original_aa.upper():
                    print(f"Warning: Original AA mismatch at position {pos+1} in mutation '{mut}'. Expected {sequence[pos]}")
                    pass

                # 终止密码子*，返回无效序列
                if new_aa == '*':
                    print(f"Warning: Stop codon '*' mutation '{mut}' encountered. Treating as invalid sequence")
                    return None
                # 不变突变（如G101G），不做修改
                elif new_aa == '-':
                    new_aa = sequence[pos]
                # 执行突变
                sequence[pos] = new_aa.upper()
                valid_mutation_count += 1
            else:
                print(f"Warning: Could not parse mutation '{mut}'. Skipping.")
                pass

        # 无有效突变返回None
        if valid_mutation_count == 0 and mutations:
            return None
        return "".join(sequence)
    except Exception as e:
        print(f"Error processing mutation string '{mutation_str}': {e}")
        return None
# 应用函数生成完整突变序列，新增full_sequence列
sfGFP_train_df['full_sequence'] = sfGFP_train_df['aaMutations'].apply(
    lambda x: generate_mutated_sequence(x, sfGFP_WT_sequence)
)

# 清理数据：删除序列为空/亮度缺失行
original_len = len(sfGFP_train_df)
# 删除序列为空、亮度缺失的行
sfGFP_train_df.dropna(subset=['full_sequence', 'Brightness'], inplace=True)
# 亮度强制转为数值，无法转换的变成NaN后删除
sfGFP_train_df['Brightness'] = pd.to_numeric(sfGFP_train_df['Brightness'], errors='coerce')
sfGFP_train_df.dropna(subset=['Brightness'], inplace=True)

print(f"Removed {original_len - len(sfGFP_train_df)} rows due to invalid sequences or brightness.")
print(f"Final training set size: {len(sfGFP_train_df)}")
import time
import torch
import numpy as np
import traceback
import pandas as pd

def get_esm_embeddings(sequences, model, alphabet, batch_converter, device, batch_size):
    """
    在指定设备(CPU或GPU)上生成ESM嵌入（平均池化）。
    将输入数据和模型都移动到 `device`。
    """
    embeddings = []
    num_sequences = len(sequences)
    num_batches = (num_sequences + batch_size - 1) // batch_size
    model.eval()  # 确保模型在评估模式
    model = model.to(device)  # 确保模型在目标设备

    print(f"正在为 {num_sequences} 个序列生成嵌入，共 {num_batches} 个批次（批次大小: {batch_size}，设备: {device}）...")
    start_time_embed = time.time()

    with torch.no_grad():  # 对推理速度和内存至关重要
        for i in range(0, num_sequences, batch_size):
            batch_seqs = sequences[i:i + batch_size]
            batch_labels = [f"seq_{j + i}" for j in range(len(batch_seqs))]  # 每个批次项的唯一标签
            data = list(zip(batch_labels, batch_seqs))

            try:
                # 1. 准备批次
                _, _, batch_tokens = batch_converter(data)
                # 将令牌移动到目标设备 (GPU or CPU)
                batch_tokens = batch_tokens.to(device)

                # 2. 获取表示（只需要最后一层）
                # results = model(batch_tokens, repr_layers=[model.num_layers], return_contacts=False) # 旧版fair-esm写法
                # 适配新版 fair-esm (>=2.0.0)
                results = model(batch_tokens, repr_layers=[model.num_layers])
                token_representations = results["representations"][model.num_layers]

                # 3. 对序列长度进行平均池化（忽略CLS/EOS/PAD令牌）
                # token_representations形状: [batch_size, seq_len+2, embed_dim]
                seq_repr_list = []
                for j, seq in enumerate(batch_seqs):
                    # +1 是因为 batch_converter 添加了 <cls> token
                    actual_len = len(seq)
                    # 从索引 1 开始到 actual_len 结束（不包括 <eos> 和 padding）
                    seq_tokens_repr = token_representations[j, 1 : actual_len + 1, :]
                    seq_repr = seq_tokens_repr.mean(dim=0)  # 对实际序列长度的表示进行平均
                    seq_repr_list.append(seq_repr)

                batch_seq_repr = torch.stack(seq_repr_list, dim=0)  # [batch_size, embed_dim]

                # 4. 存储结果（移回CPU以聚合和后续处理，如转Numpy）
                embeddings.append(batch_seq_repr.cpu())

                if (i // batch_size + 1) % 10 == 0 or (i // batch_size + 1) == num_batches:  # 每10个批次或最后一个批次打印
                    elapsed_time = time.time() - start_time_embed
                    print(f"  已处理批次 {i // batch_size + 1}/{num_batches}... (耗时: {elapsed_time:.2f} 秒)")

            except RuntimeError as e:
                if "CUDA out of memory" in str(e) and device == torch.device("cuda"):
                    print(f"\n处理批次 {i // batch_size + 1} 时发生CUDA内存不足错误: {e}")
                    print(f"当前批次大小: {batch_size}。尝试减小批次大小或使用更小的模型。")
                    embed_dim = model.embed_dim
                    error_placeholder = torch.full((len(batch_seqs), embed_dim), float('nan'), device='cpu')
                    embeddings.append(error_placeholder)
                    torch.cuda.empty_cache()  # 释放显存
                else:
                    print(f"处理批次 {i // batch_size + 1} 时发生运行时错误: {e}")
                    print("=====完整错误堆栈=====")
                    print(traceback.format_exc())
                    embed_dim = model.embed_dim
                    error_placeholder = torch.full((len(batch_seqs), embed_dim), float('nan'), device='cpu')
                    embeddings.append(error_placeholder)
            except Exception as e:
                # 捕获所有未知异常，打印完整堆栈定位问题
                print(f"处理批次 {i // batch_size + 1} 时发生未知错误: {e}")
                print("=====完整错误堆栈=====")
                print(traceback.format_exc())
                embed_dim = model.embed_dim
                error_placeholder = torch.full((len(batch_seqs), embed_dim), float('nan'), device='cpu')
                embeddings.append(error_placeholder)

    total_embed_time = time.time() - start_time_embed
    print(f"嵌入生成在 {total_embed_time:.2f} 秒内完成。")
    if num_sequences > 0:
        print(f"平均每个序列耗时: {total_embed_time / num_sequences:.4f} 秒")

    if not embeddings:
        return torch.tensor([])  # 无数据返回空张量

    # 拼接所有批次嵌入，兼容部分批次NaN报错场景
    try:
        full_embeddings = torch.cat(embeddings, dim=0)
    except RuntimeError as e:
        print(f"连接嵌入批次时出错: {e}")
        print("这可能发生在批次处理出错导致维度不匹配时。请检查之前的错误信息。")
        try:
            embed_dim = model.embed_dim  # 获取模型嵌入维度
            valid_embeddings = [emb for emb in embeddings if isinstance(emb, torch.Tensor) and emb.ndim == 2 and emb.shape[-1] == embed_dim]
            if valid_embeddings:
                print("尝试仅连接有效的嵌入批次...")
                full_embeddings = torch.cat(valid_embeddings, dim=0)
            else:
                print("没有有效的嵌入批次可以连接。")
                return torch.tensor([])
        except Exception as concat_err:
            print(f"尝试连接有效嵌入时再次出错: {concat_err}")
            print(traceback.format_exc())
            return torch.tensor([])

    return full_embeddings  # 返回CPU上的完整嵌入张量


# ======================== 主执行流程（解决#注释、小写、非法字符清洗核心逻辑） ========================
# --------------- 1. 【序列清洗：截断#及后面全部注释、统一大写、清除数字空格符号】 ---------------
# 截断#和后面所有PDB注释文本
sampled_train_df["full_sequence"] = sampled_train_df["full_sequence"].str.split("#").str[0]
# 删除数字、冒号、空格，全部氨基酸转为大写
sampled_train_df["full_sequence"] = sampled_train_df["full_sequence"].str.replace(r"[0-9: ]", "", regex=True).str.upper()
# 合法氨基酸集合（兼容模糊残基X/B/Z，ESM原生支持）
valid_amino_acids = set("ACDEFGHIKLMNPQRSTVWYXBZ")
# 过滤空序列、包含非法字符的行
sampled_train_df = sampled_train_df[
    sampled_train_df["full_sequence"].apply(lambda s: len(s) > 0 and all(char in valid_amino_acids for char in s))
].copy()
print(f"清洗过滤后剩余可用序列数量：{len(sampled_train_df)}")

train_sequences_to_embed = sampled_train_df['full_sequence'].tolist()

# 初始化训练集X、y
X = None
y = None

if train_sequences_to_embed:
    # 调用ESM嵌入函数生成张量
    train_embeddings_tensor = get_esm_embeddings(
        train_sequences_to_embed,
        esm_model,
        alphabet,
        batch_converter,
        DEVICE,
        batch_size=BATCH_SIZE
    )

    if train_embeddings_tensor.numel() > 0:  # 判断嵌入张量非空
        print(f"生成的嵌入张量形状: {train_embeddings_tensor.shape}")
        # 转为numpy适配sklearn
        train_embeddings_np = train_embeddings_tensor.numpy()

        # 检测所有存在NaN的行（批次报错填充的NaN）
        nan_rows_mask = np.isnan(train_embeddings_np).any(axis=1)
        if np.any(nan_rows_mask):
            num_nan_rows = nan_rows_mask.sum()
            print(f"警告: 在嵌入中发现 {num_nan_rows} 行NaN值（批次推理失败），正在移除")
            valid_indices_bool = ~nan_rows_mask
            # 保留原始索引，保证df和嵌入对齐
            original_indices = sampled_train_df.index[valid_indices_bool]
            train_embeddings_np = train_embeddings_np[valid_indices_bool]
            sampled_train_df_filtered = sampled_train_df.loc[original_indices]

            print(f"过滤NaN后嵌入数据行数: {train_embeddings_np.shape[0]}")
            print(f"过滤NaN后DataFrame行数: {len(sampled_train_df_filtered)}")

            # 过滤后无数据直接终止
            if train_embeddings_np.shape[0] == 0:
                print("\n错误: 移除NaN值后没有剩余数据。无法继续。")
                X, y = None, None
            else:
                # 校验嵌入与标签行数匹配
                if train_embeddings_np.shape[0] == len(sampled_train_df_filtered):
                    X = train_embeddings_np
                    y = sampled_train_df_filtered['Brightness'].values
                    print(f"\n准备好的X（嵌入）形状: {X.shape}, y（亮度标签）形状: {y.shape}")
                    print("步骤3 (嵌入生成) 完成。")
                else:
                    print(f"\n错误: NaN过滤后嵌入行数与DataFrame行数不匹配，无法训练")
                    X, y = None, None
        else:
            # 无NaN，直接使用原始数据
            print("嵌入中未检测到NaN值。")
            X = train_embeddings_np
            y = sampled_train_df['Brightness'].values
            print(f"\n准备好的X（嵌入）形状: {X.shape}, y（亮度标签）形状: {y.shape}")
            print("步骤3 (嵌入生成) 完成。")
    else:
        print("\n嵌入过程未能生成有效的嵌入张量（全部批次推理失败）。")
        X, y = None, None
else:
    print("\n清洗/预处理后没有可用的序列进行嵌入。")
    X, y = None, None

# ======================== 内存清理（释放模型、张量、DataFrame，释放GPU显存） ========================
print("\n正在清理内存...")
# 删除ESM模型相关对象
del esm_model, alphabet, batch_converter
# 删除张量、numpy数组
if 'train_embeddings_tensor' in locals() and isinstance(train_embeddings_tensor, torch.Tensor):
    del train_embeddings_tensor
if 'train_embeddings_np' in locals():
    del train_embeddings_np
# 删除df副本
if 'sampled_train_df' in locals():
    del sampled_train_df
if 'sampled_train_df_filtered' in locals():
    del sampled_train_df_filtered

# GPU清空缓存
if DEVICE == torch.device("cuda"):
    print("清空CUDA缓存...")
    torch.cuda.empty_cache()
print("内存清理完成。")

# ======================== 模型训练入口判断 ========================
if X is not None and y is not None:
    print(f"\n数据准备就绪，可以进行模型训练。X shape: {X.shape}, y shape: {y.shape}")
    # 下方为示例训练代码，按需取消注释使用
    # from sklearn.model_selection import train_test_split
    # from sklearn.ensemble import RandomForestRegressor
    # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    # model = RandomForestRegressor(n_estimators=100, random_state=SEED)
    # model.fit(X_train, y_train)
    # print("模型训练完成。")
    # score = model.score(X_test, y_test)
    # print(f"模型在测试集上的 R^2 分数: {score:.4f}")
else:
    print("\n数据准备失败，无法进行模型训练。请检查之前的日志输出。")
import re
import pandas as pd

def generate_mutated_sequence(mutation_str, wt_sequence):
    """
    根据突变描述字符串和野生型序列生成突变后的完整序列。
    mutation_str: e.g., "WT", "G101A", "A12B:C34D"
    wt_sequence: 野生型氨基酸序列字符串
    """
    # 基础参数校验
    if not isinstance(mutation_str, str) or not wt_sequence:
        return None
    # 野生型标识直接返回原序列
    if mutation_str.strip().upper() == 'WT':
        return wt_sequence

    sequence = list(wt_sequence)
    mutations = mutation_str.split(':')  # 多突变用冒号分隔
    valid_mutation_count = 0

    try:
        for mut in mutations:
            # 正则匹配突变格式：如 G101A、T203*、V163.
            match = re.match(r'([A-Z])(\d+)([A-Z*.])$', mut.strip(), re.IGNORECASE)
            if match:
                original_aa, pos, new_aa = match.groups()
                pos = int(pos) - 1  # 1位编号转0位索引

                # 校验位置是否超出序列范围
                if pos < 0 or pos >= len(sequence):
                    # print(f"Warning: Invalid position {pos+1} in mutation '{mut}' for sequence length {len(sequence)}. Skip")
                    continue

                # 校验原始氨基酸是否匹配（仅告警，不阻断）
                if sequence[pos].upper() != original_aa.upper():
                    # print(f"Warning: Original AA mismatch at position {pos+1} in mutation '{mut}'. Expected {sequence[pos]}")
                    pass

                # 处理终止密码子*：直接返回None标记无效序列
                if new_aa == '*':
                    # print(f"Warning: Stop codon '*' mutation '{mut}' encountered. Treating as deletion or invalid sequence")
                    return None
                # 处理点号.：同义突变，保留原氨基酸
                elif new_aa == '.':
                    new_aa = sequence[pos]

                # 执行替换并计数有效突变
                sequence[pos] = new_aa.upper()
                valid_mutation_count += 1
            else:
                # 突变格式无法解析则跳过
                # print(f"Warning: Could not parse mutation '{mut}'. Skipping.")
                pass

        # 拼接突变后完整序列返回
        return "".join(sequence)

    except Exception as e:
        # print(f"Error processing mutation string '{mutation_str}': {e}")
        return None


# ===================== 数据处理部分 =====================
# 批量生成突变全长序列
avGFP_train_df['full_sequence'] = avGFP_train_df['aaMutations'].apply(
    lambda x: generate_mutated_sequence(x, avGFP_WT_sequence)
)

# 数据清洗：剔除无效样本
original_len = len(avGFP_train_df)
# 删除序列生成失败、亮度为空的行
avGFP_train_df.dropna(subset=['full_sequence', 'Brightness'], inplace=True)
# 亮度转为数值类型，无法转换的置为NaN后删除
avGFP_train_df['Brightness'] = pd.to_numeric(avGFP_train_df['Brightness'], errors='coerce')
avGFP_train_df.dropna(subset=['Brightness'], inplace=True)

# 输出清洗统计信息
print(f"Removed {original_len - len(avGFP_train_df)} rows due to invalid sequences or brightness.")
print(f"Final training set size: {len(avGFP_train_df)}")

import time
import torch
import esm
import numpy as np
import pandas as pd
import random
import re
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# ===================== 【1】全局常量配置区 =====================
# ESM模型
ESM_MODEL_NAME_CPU = "esm2_t6_8M_UR50D"
ESM_MODEL_NAME_GPU = "esm2_t30_150M_UR50D"
CPU_BATCH_SIZE = 8
GPU_BATCH_SIZE = 16
MAX_TRAIN_SAMPLES_FOR_EMBEDDING = 5000
SEED = 42

# 随机森林参数
TEST_SPLIT_RATIO = 0.2
RF_N_EST = 100
RF_MAX_DEPTH = 20
RF_MIN_LEAF = 3

# 候选突变生成参数
N_CANDIDATES_TO_GENERATE = 1000
MAX_MUTATIONS = 4
TOP_N_SELECT = 100

# 突变位点（1-based）
candidate_position_pool = [22, 31, 51, 63, 75, 93, 94, 98, 137, 143, 149, 157]
candidate_position_pool_0based = [p - 1 for p in candidate_position_pool]

# 标准20种氨基酸
amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
valid_aa_set = set(amino_acids)

# sfGFP野生型序列，请替换为你的真实全长序列
sfGFP_WT_sequence = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLSYGIQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQN"

# 排除序列列表，填入需要过滤掉的序列字符串
exclusion_sequences = []

# ===================== 【2】设备自动检测 =====================
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    ESM_MODEL_NAME = ESM_MODEL_NAME_GPU
    BATCH_SIZE = GPU_BATCH_SIZE
    print("检测到CUDA GPU，将使用GPU进行计算。")
else:
    DEVICE = torch.device("cpu")
    ESM_MODEL_NAME = ESM_MODEL_NAME_CPU
    BATCH_SIZE = CPU_BATCH_SIZE
    print("未检测到CUDA GPU或CUDA不可用，将使用CPU进行计算。")

print(f"正在使用设备: {DEVICE}")
print(f"训练阶段加载ESM模型: {ESM_MODEL_NAME}")
print(f"训练批次大小: {BATCH_SIZE}")

# ===================== 【3】训练数据采样 =====================
# 读取训练数据集，请修改csv文件路径
# avGFP_train_df = pd.read_csv("train_data.csv")
# 注意：运行前取消上面注释，放置你的训练csv文件

print("\n正在检查训练数据大小以进行采样...")
if len(avGFP_train_df) > MAX_TRAIN_SAMPLES_FOR_EMBEDDING:
    print(f"训练数据量{len(avGFP_train_df)}超过上限{MAX_TRAIN_SAMPLES_FOR_EMBEDDING}，执行采样...")
    sampled_train_df = avGFP_train_df.sample(n=MAX_TRAIN_SAMPLES_FOR_EMBEDDING, random_state=SEED)
    print(f"采样后训练数据量：{len(sampled_train_df)}")
else:
    print(f"训练数据量{len(avGFP_train_df)}在限制范围内，使用全部数据")
    sampled_train_df = avGFP_train_df.copy()

# ===================== 【4】加载训练ESM模型 =====================
print(f"\n正在加载ESM模型: {ESM_MODEL_NAME} 到设备 {DEVICE}...")
start_time = time.time()
try:
    esm_model, alphabet = esm.pretrained.load_model_and_alphabet(ESM_MODEL_NAME)
    esm_model.eval()
    esm_model = esm_model.to(DEVICE)
    batch_converter = alphabet.get_batch_converter()
    print(f"ESM模型在 {time.time() - start_time:.2f} 秒内成功加载。")
except Exception as e:
    print(f"加载ESM模型时出错: {e}")
    print("请确保已安装 'fair-esm' 库（pip install fair-esm）且模型名称正确。")
    print("对于GPU使用，请确保已安装与CUDA兼容的PyTorch版本。")
    exit()

# ===================== ESM嵌入提取函数（方案2固定层6，无model_name参数） =====================
def get_esm_embeddings(seq_list, model, alphabet, batch_conv, dev, batch_size):
    all_embeds = []
    target_layer = 6  # 固定适配esm2_t6_8M_UR50D，输出320维特征
    batch_labels = [(str(i), seq) for i, seq in enumerate(seq_list)]
    for start_idx in range(0, len(batch_labels), batch_size):
        batch_data = batch_labels[start_idx:start_idx+batch_size]
        _, _, tokens = batch_conv(batch_data)
        tokens = tokens.to(dev)
        with torch.no_grad():
            output = model(tokens, repr_layers=[target_layer], return_contacts=False)
        token_repr = output["representations"][target_layer]
        seq_len = (tokens != alphabet.padding_idx).sum(1)
        for i in range(len(batch_data)):
            avg_emb = token_repr[i, 1:seq_len[i]-1].mean(0)
            all_embeds.append(avg_emb.cpu())
    return torch.stack(all_embeds)

# ===================== 【5】训练随机森林 =====================
# X = get_esm_embeddings(sampled_seq_list, esm_model, alphabet, batch_converter, DEVICE, BATCH_SIZE)
# y = sampled_train_df["target"]

# --- 4.1 划分训练验证集 ---
if len(X) > 10:
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=TEST_SPLIT_RATIO, random_state=SEED)
    print(f"Split data into training ({len(X_train)}) and validation ({len(X_val)}) sets.")
else:
    print("Dataset too small for validation split, using all data for training.")
    X_train, y_train = X, y
    X_val, y_val = None, None

# --- 4.2 训练随机森林回归器 ---
print("\nTraining Random Forest Regressor...")
rf_model = RandomForestRegressor(
    n_estimators=RF_N_EST,
    random_state=SEED,
    n_jobs=-1,
    max_depth=RF_MAX_DEPTH,
    min_samples_leaf=RF_MIN_LEAF
)
rf_model.fit(X_train, y_train)
print("Random Forest training complete.")

# ===================== 【6】候选序列生成 =====================
def generate_single_candidate(wt_sequence, position_pool_0based, max_mutations):
    num_mutations = random.randint(1, max_mutations)
    positions_to_mutate = random.sample(position_pool_0based, num_mutations)
    mutated_sequence = list(wt_sequence)
    mutation_details = []
    for pos in positions_to_mutate:
        original_aa = wt_sequence[pos]
        possible_new_aas = [aa for aa in amino_acids if aa != original_aa]
        new_aa = random.choice(possible_new_aas)
        mutated_sequence[pos] = new_aa
        mutation_details.append(f"{original_aa}{pos+1}{new_aa}")
    raw_seq = "".join(mutated_sequence)
    mut_sort_str = ":".join(sorted(mutation_details, key=lambda x: int(re.search(r'\d+', x).group())))
    return raw_seq, mut_sort_str

print(f"\nGenerating {N_CANDIDATES_TO_GENERATE} candidate sequences...")
candidate_sequences = {}
generated_count = 0
attempts = 0
max_attempts = N_CANDIDATES_TO_GENERATE * 5

while generated_count < N_CANDIDATES_TO_GENERATE and attempts < max_attempts:
    attempts += 1
    seq, mut_str = generate_single_candidate(sfGFP_WT_sequence, candidate_position_pool_0based, MAX_MUTATIONS)
    if seq not in candidate_sequences and seq != sfGFP_WT_sequence:
        candidate_sequences[seq] = mut_str
        generated_count += 1
        if generated_count % (N_CANDIDATES_TO_GENERATE // 10) == 0:
            print(f"  Generated {generated_count}/{N_CANDIDATES_TO_GENERATE} unique candidates...")

if generated_count < N_CANDIDATES_TO_GENERATE:
    print(f"Warning: Could only generate {generated_count} unique candidates after {attempts} attempts.")

candidate_list = list(candidate_sequences.keys())
mutation_list = [candidate_sequences[seq] for seq in candidate_list]
print(f"Generated a total of {len(candidate_list)} unique candidate sequences.")

# ===================== 【7】预测模块（无任何序列清洗代码） =====================
# 加载预测用ESM模型（固定8M，输出320维匹配RF）
PREDICTION_ESM_MODEL_NAME = "esm2_t6_8M_UR50D"
print(f"\n尝试加载用于预测的 ESM 模型: {PREDICTION_ESM_MODEL_NAME}")
start_time = time.time()
try:
    esm_model_pred, alphabet_pred = esm.pretrained.load_model_and_alphabet(PREDICTION_ESM_MODEL_NAME)
    batch_converter_pred = alphabet_pred.get_batch_converter()
    DEVICE_pred = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    esm_model_pred.to(DEVICE_pred)
    esm_model_pred.eval()
    print(f"用于预测的 ESM 模型 '{PREDICTION_ESM_MODEL_NAME}' 已加载到 {DEVICE_pred}，耗时 {time.time() - start_time:.2f}")
except Exception as e:
    print(f"加载 ESM 模型 {PREDICTION_ESM_MODEL_NAME} 时出错: {e}")
    print("请确保 'fair-esm' 已安装，模型名称正确，并且有足够的内存。")
    exit()

# --- 7.1 生成ESM嵌入【无#截断、无非法字符过滤清洗】 ---
print("\n使用预测模型为候选序列生成 ESM 嵌入...")
candidate_embeddings_np = np.array([])

if candidate_list:
    prediction_batch_size = CPU_BATCH_SIZE
    if DEVICE_pred == torch.device("cuda"):
        prediction_batch_size = 8
        print(f"检测到 GPU，使用 GPU 批次大小: {prediction_batch_size}")
    else:
        print(f"使用 CPU 批次大小: {prediction_batch_size}")

    # 直接传入原始候选列表，删除多余model_name传参
    candidate_embeddings_tensor = get_esm_embeddings(
        candidate_list,
        esm_model_pred,
        alphabet_pred,
        batch_converter_pred,
        DEVICE_pred,
        batch_size=prediction_batch_size
    )

    candidate_embeddings_np = candidate_embeddings_tensor.cpu().numpy()
    print(f"候选序列嵌入的形状: {candidate_embeddings_np.shape}")
    print(f"单条嵌入特征维度：{candidate_embeddings_np.shape[1]}")

    # NaN过滤逻辑保留
    if np.isnan(candidate_embeddings_np).any():
        print("警告：在候选序列嵌入中发现 NaN 值。将移除相应的候选序列。")
        nan_mask = np.isnan(candidate_embeddings_np).any(axis=1)
        original_count = len(candidate_list)
        candidate_list = [seq for i, seq in enumerate(candidate_list) if not nan_mask[i]]
        mutation_list = [mut for i, mut in enumerate(mutation_list) if not nan_mask[i]]
        candidate_embeddings_np = candidate_embeddings_np[~nan_mask]
        print(f"因 NaN 嵌入移除了 {original_count - len(candidate_list)} 个候选序列。")
        print(f"剩余候选序列数量: {len(candidate_list)}")
        print(f"过滤后的候选序列嵌入形状: {candidate_embeddings_np.shape}")
else:
    print("上一步没有生成候选序列，跳过预测。")

# ===================== 【8】预测亮度 =====================
predicted_brightness = []
if candidate_embeddings_np.shape[0] > 0 and len(candidate_list) == len(predicted_brightness):
    print("\n正在为候选序列预测亮度...")
    try:
        predicted_brightness = rf_model.predict(candidate_embeddings_np)
        print("预测完成。")
    except ValueError as ve:
        print(f"随机森林模型预测期间出错: {ve}")
        print("请确认用于预测的 ESM 模型生成的特征维度与训练 rf_model 时使用的维度一致。")
        predicted_brightness = []
    except Exception as e:
        print(f"随机森林模型预测期间发生未知错误: {e}")
        predicted_brightness = []
else:
    if not candidate_list:
        print("没有可用的候选序列进行预测。")
    elif candidate_embeddings_np.shape[0] == 0 and candidate_list:
        print("生成了候选序列，但未能生成有效的嵌入向量进行预测。")
    elif len(candidate_list) != candidate_embeddings_np.shape[0]:
        print("错误：经过 NaN 过滤后，候选序列数量与嵌入向量数量不匹配。")

# ===================== 【9】组合结果并筛选 =====================
final_candidates_formatted = pd.DataFrame()

# 只有在成功生成预测并且数量与候选列表匹配时才继续
if len(candidate_list) > 0 and len(predicted_brightness) > 0 and len(candidate_list) == len(predicted_brightness):
    # 创建包含序列、突变和预测值的 DataFrame
    results_df = pd.DataFrame({
        'Sequence': candidate_list,
        'Mutations': mutation_list,
        'PredictedBrightness': predicted_brightness
    })

    # 过滤掉排除列表中的序列
    print(f"\n根据排除列表（{len(exclusion_sequences)} 个序列）进行过滤...")
    initial_candidate_count = len(results_df)
    # 确保比较的是字符串类型
    results_df = results_df[~results_df['Sequence'].astype(str).isin(exclusion_sequences)]
    removed_count = initial_candidate_count - len(results_df)
    if removed_count > 0:
        print(f"移除了 {removed_count} 个在排除列表中的序列。")
    else:
        print("候选列表中的序列均不在排除列表中。")

    # 按预测亮度降序排序
    results_df = results_df.sort_values(by='PredictedBrightness', ascending=False)

    # 选择 Top N 个结果
    final_candidates = results_df.head(TOP_N_SELECT).copy()
    print(f"\n预测出的 Top {min(TOP_N_SELECT, len(final_candidates))} 个候选序列（已排除）:")

    if not final_candidates.empty:
        # 为了更清晰地展示，可以添加一个 ID 列
        final_candidates.insert(0, 'Sequence ID', [f'Candidate_{i+1}' for i in range(len(final_candidates))])
        # 调整列顺序以符合提交格式要求
        final_candidates_formatted = final_candidates[['Sequence ID', 'Mutations', 'Sequence', 'PredictedBrightness']]
        # 使用 display 或 print 显示 DataFrame
        try:
            from IPython.display import display
            display(final_candidates_formatted)
        except ImportError:
            print(final_candidates_formatted.to_string())
    else:
        print("经过过滤和筛选后，没有剩余的候选序列。")
elif not candidate_list:
    print("\n没有生成候选序列或候选序列在预测前已被过滤掉。")
elif not predicted_brightness:
    print("\n预测步骤失败或没有产生结果。请检查之前的错误信息。")
else:
    print("\n错误：最终候选序列数量与预测结果数量不匹配。无法继续处理。")

# ===================== 【10】清理预测模型占用的内存 =====================
print("\n清理预测模型内存...")
del esm_model_pred, alphabet_pred, batch_converter_pred
if 'candidate_embeddings_tensor' in locals():
    del candidate_embeddings_tensor
if 'candidate_embeddings_np' in locals():
    del candidate_embeddings_np
if DEVICE_pred == torch.device("cuda"):
    print("清空CUDA缓存...")
    torch.cuda.empty_cache()
print("预测模型清理完成。")

# ===================== 【11】导出比赛提交CSV =====================
# --- 7.1 准备提交格式（示例） ---
# 比赛要求提交 CSV，包含 'Sequence ID', 'Mutations', 'Full Sequence'
# 我们已经有了类似格式的 DataFrame 'final_candidates_formatted'

# 如果需要保存为 CSV 文件：
output_filename = "my_top_brightness_candidates.csv"
if not final_candidates_formatted.empty:
    # 选择需要的列
    submission_df = final_candidates_formatted[['Sequence ID', 'Mutations', 'Sequence']].copy()
    # 重命名列以完全匹配比赛要求
    submission_df.rename(columns={'Sequence': 'Full Sequence'}, inplace=True)
    submission_df.to_csv(output_filename, index=False)
    print(f"\nSuccessfully saved top {len(submission_df)} candidates to {output_filename}")
else:
    print("\nNo final candidates to save.")