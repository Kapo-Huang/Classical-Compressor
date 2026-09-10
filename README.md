# Classic Compression Toolkit

面向 `SZ3`、`ZFP`、`TTHRESH` 的压缩运行与验证仓库。

## 项目内容

- 保留三个压缩器的上游源码目录：`src/SZ3`、`src/zfp`、`src/tthresh`
- 保留统一的 Python 包装层：`src/SZ3/sz3_cli.py`、`src/zfp/zfp_cli.py`、`src/tthresh/tthresh_cli.py`
- 保留公共工具与测试：`src/compression_cli_common.py`、`src/validate_compression_render.py`、`src/tests`
- 已移除 INR 训练/推理代码、旧实验配置、样例输出和构建缓存

## 目录结构

```text
classicCompression/
├─ README.md
├─ requirements.txt
└─ src/
   ├─ compression_cli_common.py
   ├─ validate_compression_render.py
   ├─ tests/
   ├─ SZ3/
   ├─ zfp/
   └─ tthresh/
```

## 环境

运行时依赖：

```bash
pip install -r requirements.txt
```

开发/测试依赖：

```bash
pip install pytest
```

`src/validate_compression_render.py` 依赖外部渲染与图像评估脚本；如果要计算 `LPIPS`，还需要在对应环境中额外安装其脚本所需依赖（通常包括 `torch`、`lpips` 及渲染侧依赖）。

## 构建压缩器

### SZ3

```bash
cmake -S src/SZ3 -B src/SZ3/build
cmake --build src/SZ3/build --config Release
```

可执行文件通常位于 `src/SZ3/build/tools/sz3/sz3`（Windows 下为 `sz3.exe`）。

### ZFP

```bash
cmake -S src/zfp -B src/zfp/build
cmake --build src/zfp/build --config Release
```

可执行文件通常位于 `src/zfp/build/bin/zfp`（Windows 下为 `zfp.exe`）。

### TTHRESH

```bash
cmake -S src/tthresh -B src/tthresh/build
cmake --build src/tthresh/build --config Release
```

可执行文件通常位于 `src/tthresh/build/tthresh`（Windows 下为 `tthresh.exe`）。

## 运行压缩

三个包装器都会：

- 读取 `.npy` 输入
- 调用原生压缩器完成压缩/解压
- 输出重建 `.npy`
- 生成统一结构的结果 JSON

输出目录会按需自动创建，默认不再跟踪到 Git。

### SZ3

```bash
python src/SZ3/sz3_cli.py --config src/SZ3/configs/volRendering_H2.yaml
```

配置字段：

```yaml
input: ../path/to/data.npy
sz3: build/tools/sz3/sz3
psnr: 40.0
shape: [600, 248, 248]

compressed: outputs/case.sz3pkg
recon: outputs/case_recon.npy
result_json: outputs/case_result.json
```

### ZFP

```bash
python src/zfp/zfp_cli.py --config src/zfp/configs/volRendering_H2.yaml
```

配置字段：

```yaml
input: ../path/to/data.npy
zfp: build/bin/zfp
psnr: 40.0
# tolerance: 0.01
# rate: 8.0
shape: [600, 248, 248]

compressed: outputs/case.zfp
recon: outputs/case_recon.npy
result_json: outputs/case_result.json
```

`psnr`、`tolerance`、`rate` 三选一。

### TTHRESH

```bash
python src/tthresh/tthresh_cli.py --config src/tthresh/configs/volRendering_H2.yaml
```

配置字段：

```yaml
input: ../path/to/data.npy
tthresh: build/tthresh
psnr: 40.0
shape: [600, 248, 248]

compressed: outputs/case.tthresh
recon: outputs/case_recon.npy
result_json: outputs/case_result.json
```

## 结果验证

`src/validate_compression_render.py` 用于：

1. 从压缩结果 JSON 发现 artifact
2. 调用对应原生压缩器解压
3. 调用外部 `render_task.py` 渲染预测图和 GT 图
4. 调用外部 `image_level_validation.py` 计算 `PSNR/SSIM/LPIPS`

该脚本不再硬编码旧 INR/Vis 仓库路径，运行时必须显式传入外部资源路径。

### artifact 目录约定

建议先把待验证文件集中到一个目录，例如：

```text
artifacts/
├─ target_GT_SZ3_result.json
├─ target_GT.sz3pkg
├─ target_HPlus_ZFP_result.json
├─ target_HPlus.zfp
└─ ...
```

### 示例命令

```bash
python src/validate_compression_render.py \
  --artifacts-root artifacts \
  --gt-root /path/to/gt \
  --result-root /path/to/render_results \
  --render-script /path/to/render_task.py \
  --image-validation-script /path/to/image_level_validation.py \
  --transfer-function-root /path/to/render_config/Ionization
```

可选参数：

- `--tmp-root`：临时目录；默认是 `<result-root>/.tmp/compression_render`
- `--viewport-root`：视口配置根目录；默认复用 `--transfer-function-root`
- `--cases`、`--methods`：过滤 case 和压缩器
- `--timestamp` / `--timestamps`：只验证指定时间步
- `--keep-temp`：保留中间文件

## Ionization 目标压缩率搜索

`src/search_ionization_target_ratio.py` 使用相对误差的对数空间二分法，为 `SZ3` 和 `TTHRESH` 搜索接近指定压缩率的参数。默认处理 Ionization 的 `GT`、`H+`、`H2`、`He`、`PD` 五个完整 `float32` 场，目标压缩率为 `170000`、`90000`、`45000`、`22500`，容忍范围为 ±5%。

```bash
python src/search_ionization_target_ratio.py
```

成功结果按压缩率写入 `runs/ionization_ratio_search/cr_<target>/`，文件名与验证脚本兼容；根目录中的 `search_state.json` 支持中断后自动续跑。搜索中间文件会被删除。默认在未命中容忍范围时保留最接近结果；使用 `--miss-policy delete` 可严格删除未命中 artifact。

```bash
# 仅搜索 GT 的 SZ3，且将未命中的最接近结果也删除
python src/search_ionization_target_ratio.py \
  --cases GT --methods sz3 --miss-policy delete

# 从已有状态恢复（默认已启用）；需要重做选定任务时使用 --force
python src/search_ionization_target_ratio.py --resume
python src/search_ionization_target_ratio.py --cases GT --methods tthresh --force
```

注意：每个 Ionization 输入约 13.75 GiB。SZ3 需要临时 raw 文件；TTHRESH 对完整四维张量的保守峰值内存需求超过 100 GiB，脚本会给出资源提示并始终串行运行。

## 测试

```bash
pytest src/tests
```

当前测试覆盖：

- 配置解析
- 压缩命令构造
- `ZFP` 包装器模式切换
- `validate_compression_render.py` 的 artifact 发现、缓存判定和路径解析

## 说明

- 本仓库不再包含 INR 训练/推理能力。
- 构建目录、输出目录和压缩产物默认视为本地产物，不再纳入版本控制。
- 三个压缩器目录仍保留完整上游源码树，便于后续编译、比对和二次开发。


## VarExpert-compatible target PSNR search

`src/search_target_psnr.py` computes PSNR with the same formula used by
`VarExpert-INR/src/var_expert_inr/evaluation/metrics.py`. Each target
variable must independently fall inside the requested inclusive PSNR interval.
The default data root is the adjacent `VarExpert-INR/data/Volume` directory.

Run one command per compressor from PowerShell:

```powershell
& 'D:\Anaconda3\envs\realpde\python.exe' .\src\search_target_psnr.py --method sz3 --datasets ionization,combustion --ionization-target-psnr 51.9830 --ionization-tolerance 2 --combustion-target-psnr 43.07 --combustion-tolerance 2 --output-root .\runs\target_psnr_search\sz3
```

```powershell
& 'D:\Anaconda3\envs\realpde\python.exe' .\src\search_target_psnr.py --method zfp --datasets ionization,combustion --ionization-target-psnr 51.9830 --ionization-tolerance 2 --combustion-target-psnr 43.07 --combustion-tolerance 2 --output-root .\runs\target_psnr_search\zfp
```

```powershell
& 'D:\Anaconda3\envs\realpde\python.exe' .\src\search_target_psnr.py --method tthresh --datasets ionization,combustion --ionization-target-psnr 51.9830 --ionization-tolerance 2 --combustion-target-psnr 43.07 --combustion-tolerance 2 --output-root .\runs\target_psnr_search\tthresh
```

Each successful command creates 5 Ionization and 13 Combustion compressed
files. Reconstruction files and rejected compressed candidates are removed
immediately; only small JSON state/summary files and native logs are retained
outside the two artifact directories. Use `--force` to discard matching
saved search state and repeat the selected method.
