# xtier_86kd：8 × RTX PRO 6000D（84GB）DeepSeek-V4.1-Flash 全栈推理加速与实测

本项目记录并公开了在 **8 × NVIDIA RTX PRO 6000D 84GB（Blackwell SM120，总显存 `669 GB`，双路 Xeon 6737P + 1 TiB DDR5 + 无 NVSwitch / 无 PCIe Switch）** 上部署 **`DeepSeek-V4.1-Flash-1017` + `DSpark`** 的全显存 `TP8 + Attention-DP8` 推理优化成果。

> **开源边界说明（Open-Core 展示仓）**：
> - **本公开仓库包含**：最终 Wave 4 全量 56 格（`8K → 1M × 1 → 64`）与 70 分钟真实 `@deepseek-ai/dsh` 编程压测战报、全部脱敏原始 JSON 数据、公开可复现的压测脚本（`bench/`）、[**五大核心支柱实现方法与关键算法伪代码（`docs/ARCHITECTURE.md`）**](docs/ARCHITECTURE.md)，以及两项生产问题独立修复源码：SGLang 长会话多模态前缀缓存修复（[`patches/sglang_mm_wide_pad_shared_prefix.py`](patches/sglang_mm_wide_pad_shared_prefix.py) / [`patches/sglang-mm-wide-pad-shared-prefix.patch`](patches/sglang-mm-wide-pad-shared-prefix.patch)）与多协议 DP8 粘滞路由器（[`patches/tf500_dp_router.py`](patches/tf500_dp_router.py)）。
> - **保留闭源部分**：底层 SM120 CUDA/Triton 内核、零侵入运行时调度与通信钩子、DeepInfer 逐字节对齐补丁、10 形状 MXFP8 静态路由表以及生产网关与控制台源码保留在私有研发仓库中，本仓库不公开相关生产源码。

---

## 一、最终全量实测结果（Wave 4 生产默认栈）

> **核心指标与验证门禁**：
> - **显存与容量**：每卡权重仅 **`52.39 GiB`**，全局 FP4 主 KV 容量 **`108.29M` tok**（每 DP `13.54M`，少 99 GB 显存下反超市面 96G×8 方案 **`6.0×`**）。
> - **吞吐表现**：满载冷 Prefill 峰值 **`38,570 tok/s`**（`128K×64`，`2.43×`）；64 并发持续 Decode 窗口 **`5,415 tok/s`** / 稳态全重叠 **`6,492 tok/s`**（`8K–128K @ 64` 均值反超市面 96G×8 **`+85.9%`**，峰值 **`+91.1%`**，并独占通关 `512K×64`、`1M×32`、`1M×64` 三大爆池禁区）。
> - **精度与稳定性**：完全对标官方 DeepInfer 量化语义，3 段代码 PPL = **`2.0736`**（相对原生偏差 `+0.279%`，远优于 `±0.5%` 红线）；768 tok 贪婪解码 SHA-256 **100% 逐位一致**；内部真机 CUDA 单测 **`39/39` 全绿**；累计逾 5 小时全量 56 格 + 70 分钟 `dsh` 压测 **0 OOM、0 乱码、`cap len: 1.00` = `0 / 15,833` 批**。

### 1. 长上下文全矩阵测速（`8K → 1M` × `1 → 64` 并发，全 56 格含 `1M × 64`，单位 `tok/s`）

每格两行：**`P 总 / 单`**（8 卡冷 Prefill 总吞吐 / 每流均值，0 缓存）与 **`D 总 / 单`**（同步并发 Decode 窗口总吞吐 / 每流中位）。详细分析见 [最终实测报告](bench/reports/16-wave4-无损加速与全量实测报告.md)，原始脱敏数据见 [`final-matrix-56.json`](bench/reports/data/final-matrix-56.json)。

| 上&#8288;下&#8288;文 | 1&nbsp;并&#8288;发 | 2&nbsp;并&#8288;发 | 4&nbsp;并&#8288;发 | 8&nbsp;并&#8288;发 | 16&nbsp;并&#8288;发 | 32&nbsp;并&#8288;发 | 64&nbsp;并&#8288;发 |
|:---|:---|:---|:---|:---|:---|:---|:---|
| <b>8K</b> | P&nbsp;总&#8288;<b>10,335</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;10,335<br>D&nbsp;总&#8288;<b>255</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;255.3 | P&nbsp;总&#8288;<b>11,725</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;5,863<br>D&nbsp;总&#8288;<b>450</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;233.8 | P&nbsp;总&#8288;<b>17,814</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,454<br>D&nbsp;总&#8288;<b>781</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;210.2 | P&nbsp;总&#8288;<b>25,609</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;3,201<br>D&nbsp;总&#8288;<b>1,365</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;198.0 | P&nbsp;总&#8288;<b>29,597</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;1,850<br>D&nbsp;总&#8288;<b>2,116</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;161.7 | P&nbsp;总&#8288;<b>33,755</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;1,055<br>D&nbsp;总&#8288;<b>3,226</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;123.2 | P&nbsp;总&#8288;<b>35,638</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;557<br>D&nbsp;总&#8288;<b>5,415</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;102.4 |
| <b>16K</b> | P&nbsp;总&#8288;<b>10,995</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;10,995<br>D&nbsp;总&#8288;<b>240</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;240.3 | P&nbsp;总&#8288;<b>13,158</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;6,579<br>D&nbsp;总&#8288;<b>420</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;210.6 | P&nbsp;总&#8288;<b>19,862</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,965<br>D&nbsp;总&#8288;<b>676</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;198.5 | P&nbsp;总&#8288;<b>27,682</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;3,460<br>D&nbsp;总&#8288;<b>1,287</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;213.5 | P&nbsp;总&#8288;<b>33,416</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,088<br>D&nbsp;总&#8288;<b>1,903</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;160.6 | P&nbsp;总&#8288;<b>35,733</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;1,117<br>D&nbsp;总&#8288;<b>3,063</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;115.5 | P&nbsp;总&#8288;<b>36,652</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;573<br>D&nbsp;总&#8288;<b>4,918</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;99.7 |
| <b>32K</b> | P&nbsp;总&#8288;<b>11,365</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;11,365<br>D&nbsp;总&#8288;<b>226</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;225.7 | P&nbsp;总&#8288;<b>17,680</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;8,840<br>D&nbsp;总&#8288;<b>484</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;244.5 | P&nbsp;总&#8288;<b>21,589</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;5,397<br>D&nbsp;总&#8288;<b>779</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;210.6 | P&nbsp;总&#8288;<b>30,847</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;3,856<br>D&nbsp;总&#8288;<b>1,229</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;185.1 | P&nbsp;总&#8288;<b>36,274</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,267<br>D&nbsp;总&#8288;<b>2,004</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;153.5 | P&nbsp;总&#8288;<b>37,397</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;1,169<br>D&nbsp;总&#8288;<b>3,093</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;119.9 | P&nbsp;总&#8288;<b>38,009</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;594<br>D&nbsp;总&#8288;<b>4,965</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;96.3 |
| <b>64K</b> | P&nbsp;总&#8288;<b>12,124</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;12,124<br>D&nbsp;总&#8288;<b>238</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;237.5 | P&nbsp;总&#8288;<b>18,083</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;9,042<br>D&nbsp;总&#8288;<b>373</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;202.9 | P&nbsp;总&#8288;<b>24,336</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;6,084<br>D&nbsp;总&#8288;<b>702</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;186.6 | P&nbsp;总&#8288;<b>36,218</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,527<br>D&nbsp;总&#8288;<b>1,346</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;180.6 | P&nbsp;总&#8288;<b>37,509</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,344<br>D&nbsp;总&#8288;<b>1,955</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;137.1 | P&nbsp;总&#8288;<b>38,066</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;1,190<br>D&nbsp;总&#8288;<b>3,065</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;107.2 | P&nbsp;总&#8288;<b>38,496</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;602<br>D&nbsp;总&#8288;<b>4,657</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;85.4 |
| <b>128K</b> | P&nbsp;总&#8288;<b>12,306</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;12,306<br>D&nbsp;总&#8288;<b>235</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;234.5 | P&nbsp;总&#8288;<b>16,917</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;8,458<br>D&nbsp;总&#8288;<b>425</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;224.0 | P&nbsp;总&#8288;<b>26,595</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;6,649<br>D&nbsp;总&#8288;<b>637</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;178.6 | P&nbsp;总&#8288;<b>37,189</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,649<br>D&nbsp;总&#8288;<b>1,330</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;178.9 | P&nbsp;总&#8288;<b>38,000</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,375<br>D&nbsp;总&#8288;<b>2,010</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;148.0 | P&nbsp;总&#8288;<b>38,289</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;1,196<br>D&nbsp;总&#8288;<b>3,152</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;113.5 | P&nbsp;总&#8288;<b>38,570</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;603<br>D&nbsp;总&#8288;<b>4,586</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;88.0 |
| <b>256K</b> | P&nbsp;总&#8288;<b>12,140</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;12,140<br>D&nbsp;总&#8288;<b>247</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;246.6 | P&nbsp;总&#8288;<b>17,160</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;8,580<br>D&nbsp;总&#8288;<b>362</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;195.2 | P&nbsp;总&#8288;<b>26,221</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;6,555<br>D&nbsp;总&#8288;<b>681</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;185.4 | P&nbsp;总&#8288;<b>36,812</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,602<br>D&nbsp;总&#8288;<b>1,145</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;156.7 | P&nbsp;总&#8288;<b>37,952</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,372<br>D&nbsp;总&#8288;<b>1,760</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;127.7 | P&nbsp;总&#8288;<b>38,156</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;1,192<br>D&nbsp;总&#8288;<b>2,545</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;101.0 | P&nbsp;总&#8288;<b>38,135</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;596<br>D&nbsp;总&#8288;<b>2,764</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;91.1&nbsp;(&#8288;48&#8288;+&#8288;16&#8288;) |
| <b>512K</b> | P&nbsp;总&#8288;<b>11,596</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;11,596<br>D&nbsp;总&#8288;<b>217</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;216.8 | P&nbsp;总&#8288;<b>16,823</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;8,411<br>D&nbsp;总&#8288;<b>326</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;183.8 | P&nbsp;总&#8288;<b>25,841</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;6,460<br>D&nbsp;总&#8288;<b>592</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;171.6 | P&nbsp;总&#8288;<b>36,649</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,581<br>D&nbsp;总&#8288;<b>1,026</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;158.3 | P&nbsp;总&#8288;<b>37,305</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,332<br>D&nbsp;总&#8288;<b>1,621</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;115.9 | P&nbsp;总&#8288;<b>37,460</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;1,171<br>D&nbsp;总&#8288;<b>2,380</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;88.2 | P&nbsp;总&#8288;<b>37,475</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;586<br>D&nbsp;总&#8288;<b>2,236</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;88.5&nbsp;(&#8288;2&#8288;×&#8288;32&#8288;) |
| <b>1M</b> | P&nbsp;总&#8288;<b>10,627</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;10,627<br>D&nbsp;总&#8288;<b>216</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;216.3 | P&nbsp;总&#8288;<b>15,688</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;7,844<br>D&nbsp;总&#8288;<b>280</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;171.2 | P&nbsp;总&#8288;<b>24,601</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;6,150<br>D&nbsp;总&#8288;<b>504</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;142.0 | P&nbsp;总&#8288;<b>35,353</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,419<br>D&nbsp;总&#8288;<b>892</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;147.3 | P&nbsp;总&#8288;<b>35,751</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,234<br>D&nbsp;总&#8288;<b>1,304</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;101.3 | P&nbsp;总&#8288;<b>35,733</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;1,117<br>D&nbsp;总&#8288;<b>1,242</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;101.9&nbsp;(&#8288;2&#8288;×&#8288;16&#8288;) | P&nbsp;总&#8288;<b>35,744</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;558<br>D&nbsp;总&#8288;<b>1,229</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;102.4&nbsp;(&#8288;4&#8288;×&#8288;16&#8288;) |

> **说明**：
> - 全部 56 格均采用统一的两阶段测法（Phase 1 冷 Prefill 测冷算速度，Phase 2 同波全并发同步解码测 Decode 速度），`1M` 实测上下文为 `1,043,456` tok（预留 `1,280` 输出空间，总长 `1,044,736 ≤ 1,048,576`），全场 56/56 格 0 OOM，最低空闲显存 `1,064 MiB/卡`。
> - 标有 **`(48+16)` / `(2×32)` / `(2×16)` / `(4×16)`** 的 4 格总上下文超过单波 `~16.7M` FP4-Indexer 上限，系统按满波容量自动分波完成全部请求（例如 `1M×64` 分 4 波 × 16 路并发，共 `66.78M` prompt token，64/64 全部通过）；因此这 4 格的 **`D 总`** 对应的是**每波内同时解码的 48 / 32 / 16 路聚合速度**（而非 64 路同时解码），`D 单` 则是每路实际解码中位速度。
> - 稳态全重叠窗口 Decode 峰值更高：`8K×64` **`6,492 tok/s`**、`16K×64` **`6,105 tok/s`**、`32K×64` **`5,944 tok/s`**、`128K×64` **`5,552 tok/s`**、`512K×64` **`2,850 tok/s`**、`1M×64` **`1,818 tok/s`**。

### 2. 真实 `@deepseek-ai/dsh` 编程任务压测（`1 → 64` 并发，每档 10 分钟，共 70 分钟，速度单位 `tok/s`）

每路独立代码沙箱真实执行读代码 / 审计 / 写单测 / 跑 `unittest`，经前缀粘滞代理实测（7 档合计 **`6,873`** 次成功请求、**`90`** 个完整编程任务、**`0`** OOM）。原始脱敏数据见 [`final-dsh-1-64.json`](bench/reports/data/final-dsh-1-64.json)。

| 并&#8288;发 | 总&nbsp;Prefill<br>(&#8288;冷&#8288;算&nbsp;/&nbsp;含&#8288;缓&#8288;存&#8288;) | 单&#8288;路&#8288;冷&#8288;算&nbsp;Prefill<br>(&#8288;P50&#8288;) | 端&#8288;到&#8288;端&#8288;总&#8288;输&#8288;出<br>(&#8288;整&#8288;机&#8288;均&#8288;速&#8288;) | 单&#8288;路&nbsp;Decode<br>(&#8288;P50&nbsp;/&nbsp;均&#8288;值&nbsp;/&nbsp;P90&#8288;) | 首&#8288;字&nbsp;TTFT<br>(&#8288;P50&#8288;) | 单&#8288;字&nbsp;TPOT<br>(&#8288;P50&#8288;) | 前&#8288;缀&#8288;命&#8288;中 | 上&#8288;下&#8288;文&#8288;长&#8288;度<br>(&#8288;P50&nbsp;/&nbsp;Max&#8288;) | 成&#8288;功&#8288;请&#8288;求&nbsp;/&nbsp;OOM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| <b>1</b> | 84&nbsp;&#8288;/&#8288;&nbsp;4,161 | 1,470 | <b>66.1</b> | <b>254.9</b>&nbsp;&#8288;/&#8288;&nbsp;<b>259.7</b>&nbsp;&#8288;/&#8288;&nbsp;314.9 | 0.38&nbsp;s | 3.92&nbsp;ms | 98.0% | 55.8K&nbsp;&#8288;/&#8288;&nbsp;72.4K | 51&nbsp;&#8288;/&#8288;&nbsp;0 |
| <b>2</b> | 533&nbsp;&#8288;/&#8288;&nbsp;41,324 | 1,301 | <b>240.6</b> | <b>239.3</b>&nbsp;&#8288;/&#8288;&nbsp;<b>240.8</b>&nbsp;&#8288;/&#8288;&nbsp;285.6 | 0.42&nbsp;s | 4.18&nbsp;ms | 98.7% | 82.1K&nbsp;&#8288;/&#8288;&nbsp;169.0K | 279&nbsp;&#8288;/&#8288;&nbsp;0 |
| <b>4</b> | 953&nbsp;&#8288;/&#8288;&nbsp;48,439 | 1,528 | <b>432.3</b> | <b>202.1</b>&nbsp;&#8288;/&#8288;&nbsp;<b>210.7</b>&nbsp;&#8288;/&#8288;&nbsp;273.6 | 0.40&nbsp;s | 4.95&nbsp;ms | 98.0% | 58.0K&nbsp;&#8288;/&#8288;&nbsp;136.5K | 481&nbsp;&#8288;/&#8288;&nbsp;0 |
| <b>8</b> | 1,692&nbsp;&#8288;/&#8288;&nbsp;88,237 | 1,252 | <b>706.0</b> | <b>164.3</b>&nbsp;&#8288;/&#8288;&nbsp;<b>170.7</b>&nbsp;&#8288;/&#8288;&nbsp;222.9 | 0.65&nbsp;s | 6.09&nbsp;ms | 98.1% | 60.5K&nbsp;&#8288;/&#8288;&nbsp;166.5K | 790&nbsp;&#8288;/&#8288;&nbsp;0 |
| <b>16</b> | 2,908&nbsp;&#8288;/&#8288;&nbsp;110,392 | 953 | <b>1,202.5</b> | <b>124.3</b>&nbsp;&#8288;/&#8288;&nbsp;<b>130.6</b>&nbsp;&#8288;/&#8288;&nbsp;178.4 | 0.95&nbsp;s | 8.05&nbsp;ms | 97.4% | 47.3K&nbsp;&#8288;/&#8288;&nbsp;161.1K | 1,190&nbsp;&#8288;/&#8288;&nbsp;0 |
| <b>32</b> | 4,880&nbsp;&#8288;/&#8288;&nbsp;167,398 | 564 | <b>1,759.5</b> | <b>95.2</b>&nbsp;&#8288;/&#8288;&nbsp;<b>100.9</b>&nbsp;&#8288;/&#8288;&nbsp;139.2 | 1.31&nbsp;s | 10.51&nbsp;ms | 97.1% | 46.3K&nbsp;&#8288;/&#8288;&nbsp;117.7K | 2,109&nbsp;&#8288;/&#8288;&nbsp;0 |
| <b>64</b> | 9,307&nbsp;&#8288;/&#8288;&nbsp;126,018 | 309 | <b>1,891.5</b> | <b>75.2</b>&nbsp;&#8288;/&#8288;&nbsp;<b>85.3</b>&nbsp;&#8288;/&#8288;&nbsp;126.4 | 3.43&nbsp;s | 13.30&nbsp;ms | 92.6% | 36.5K&nbsp;&#8288;/&#8288;&nbsp;149.5K | 1,973&nbsp;&#8288;/&#8288;&nbsp;0 |

> **说明**：`端到端总输出（整机均速）` = `10 分钟内实际生成的总输出 token ÷ 600 秒`（含 Agent 本地读写文件与执行 `unittest` 耗时）；`单路 Decode` 为单次流式生成时的用户实时看字速率。7 档全程最低空闲显存 `2,864–6,306 MiB/卡`，最高温度 `56°C`。

---

## 二、核心实现方法与伪代码导读

> 完整架构图、设计权衡与算法伪代码详见 👉 [**`docs/ARCHITECTURE.md`（五大核心支柱实现方法与伪代码）**](docs/ARCHITECTURE.md)

| 优化支柱 | 核心思路摘要 | 关键实测收益 | 原理与伪代码 |
|---|---|---|---|
| **1. Attention DP8 + 混合 FP4 主 KV** | 8 卡各自独立维护 RadixCache 消除单头 MLA 镜像浪费，主 KV 采用 4-bit 量化 + SWA FP8 (`tails=384`) + DP8 实测变长验证成本表 | 主 KV 从 `5.25M` 扩至 **`108.29M`（20.6×）**，彻底打破 64 并发倒挂 | [详见支柱一](docs/ARCHITECTURE.md#二支柱一attention-dp8--混合-fp4-主-kv-池) |
| **2. DeepInfer 精度对齐 + `FP32-mid` 读核** | A1/A2/A3/A7 逐字节对标官方语义；修复 Split-K 中间缓冲提前截断 BF16 导致的二次舍入噪声，并仅按实际分块发有效线程 | 读核误差 **`-29%`** 且提速 **`+18%`**；PPL **`2.0736`**，15,833 批 **0 乱码** | [详见支柱二](docs/ARCHITECTURE.md#三支柱二官方-deepinfer-精度对齐与-fp32-mid-split-k-读核) |
| **3. SM120 原生算子与 10 形状 MXFP8 表** | 唤醒 SM120 原生 `MXMMA e3m4`、权重紧缩 `pad(512→128)`、真机扫描固化 10 形状逐比特零误差 MXFP8 静态表、`wo_a` 消反量化 | 8 卡净省 **`39.84 GiB`** 显存、MoE **`2.35×`**、慢核调用 **`-91.5%`** | [详见支柱三](docs/ARCHITECTURE.md#四支柱三sm120-原生算子紧凑对齐与-10-形状-mxfp8-路由) |
| **4. 跨槽 FP8 + 共享大页 + Wave 4 零空转** | `S1a` 图内打包 FP8 减半跨 UPI 字节；`S3` 节点内 2 MiB 共享大页 Engram 异步预取；Wave 4 锁步空闲间隔清零 + 带 `ncclGroupStart` 深度守卫的等长原生 NCCL；无 Switch 实证熔断 EP8 | 跨 UPI 字节 **`-48.4%`**，冷 Prefill 冲顶 **`38,570 tok/s`**，单步省 `2.31 ms` | [详见支柱四](docs/ARCHITECTURE.md#五支柱四跨槽-fp8-减半-s1a共享大页-engram-s3-与-wave-4-无损快路径) |
| **5. 真实 Agent 全链路护航** | `:8000` 网关跳过共享 `system/tools` 做 BLAKE2b 前缀粘滞路由 + 过载降级；混跑任意卡 Decode 时自动压块 `2048`；双路 112 核绑卡 + 16 核隔离 | 真实 `dsh` 命中 **`24.1% → 98.7%`**，32 并发均速 **`100.9 tok/s` 破百** | [详见支柱五](docs/ARCHITECTURE.md#六支柱五真实-agent-生产护航粘滞路由--保护分块--numa-绑核) |

### 生产 Bug 修复：长会话多模态插图导致 Prefill 全量重算（已修复）

- **问题现象**：长文本多轮对话（例如 `300K–420K` token）中突然插入图片（`0→1` 图）或继续追加新图片（`1→2` 图）时，即使网关前缀粘滞路由已命中原 DP Rank，KV Prefix Cache 命中仍会跌落至 **`0`**，触发整段历史上下文全量冷 Prefill 重算（`420K` 场景 TTFT `~27–39s`）。
- **根因定位**：上游 SGLang `python/sglang/srt/managers/schedule_batch.py` 中的 `Req.bind_multimodal_cache_namespace()` 对所有含 `mm_items` 的请求无条件覆写 `self.cache_salt = "sglang-mm-v1:" + hash(user_salt, ordered_mm_identities)`，强行把“纯文本会话”与“插图/增图后的同一会话”隔离到不同的 RadixCache / HiCache 命名空间。
- **修复方案**（独立修复源码：[`patches/sglang_mm_wide_pad_shared_prefix.py`](patches/sglang_mm_wide_pad_shared_prefix.py)，标准 diff 补丁：[`patches/sglang-mm-wide-pad-shared-prefix.patch`](patches/sglang-mm-wide-pad-shared-prefix.patch)）：
  - DeepSeek-V4.1 已通过 `pad_mm_tokens` 向 `origin_input_ids` 每个图片区间写入 `4 × 62-bit`（**248-bit**）SHA-256 宽哨兵并在前向推理前还原回原始 `image_token_id`（不影响 Engram 与视觉路由）。
  - 补丁在 `bind_multimodal_cache_namespace()` 中校验全部 `mm_items` 均已逐位写入完整 `>= 4` token 宽哨兵后，保留原始 `self._user_cache_salt`，让图片之前的全部文本及历史图片 KV 正常命中复用。
  - 对 `<4` token 短媒体、缺失 `offsets` 或未宽哨兵填充的请求自动回退原 `sglang-mm-v1:` 命名空间隔离；提供 `SGLANG_MM_WIDE_PAD_SHARED_PREFIX=0` 一键回退开关。
- **核心修复源码**（`python/sglang/srt/managers/schedule_batch.py` → `Req.bind_multimodal_cache_namespace`）：
  ```python
  def bind_multimodal_cache_namespace(self) -> None:
      if self.multimodal_inputs is not None and self.multimodal_inputs.mm_items:
          import os

          if os.environ.get("SGLANG_MM_WIDE_PAD_SHARED_PREFIX", "1") != "0":
              ids = self.origin_input_ids
              n_ids = len(ids)
              fully_wide_padded = bool(n_ids)
              for item in self.multimodal_inputs.mm_items:
                  item.set_pad_value()
                  pads = item.padding_values()
                  if len(pads) < 4 or not item.offsets:
                      fully_wide_padded = False
                      break
                  for start, end in item.offsets:
                      span_end = min(end + 1, n_ids)
                      if (
                          start < 0
                          or span_end - start < len(pads)
                          or tuple(ids[start : start + len(pads)]) != pads
                      ):
                          fully_wide_padded = False
                          break
                  if not fully_wide_padded:
                      break
              if fully_wide_padded:
                  self.cache_salt = self._user_cache_salt
                  return

          identities = tuple(
              item.cache_key for item in self.multimodal_inputs.mm_items
          )
          self.cache_salt = (
              "sglang-mm-v1:"
              + structured_digest((self._user_cache_salt, identities)).hex()
          )
  ```
- **应用方法（任选其一）**：
  ```bash
  # 方式 1：直接打源码补丁（或将上方函数替换进 schedule_batch.py）
  cd <sglang_root>
  patch -p1 < /path/to/xtier_86kd/patches/sglang-mm-wide-pad-shared-prefix.patch

  # 方式 2：零侵入运行时挂载（放入 sitecustomize.py 或启动入口）
  # PYTHONPATH=/path/to/xtier_86kd/patches
  # python -c "from sglang_mm_wide_pad_shared_prefix import install; install()"
  ```
- **离线验证结果（`80/80` 全绿）**：覆盖 `UnifiedTreeCore` 与 `RadixCache` × `page_size=1/16/64/128`：`0→1` 插图前缀命中从 **`0` → `99.1%`**（`14,336 / 14,461` @ `page_size=128`），`1→2` 增图从 **`0` → `99.9%`**（`14,720 / 14,741`）；同位置同尺寸不同图片 **0 误命中**；多租户 `cache_salt` 隔离、短媒体回退、回退开关、Engram 还原与 HiCache SHA-256 键隔离全部通过。

### 生产 Bug 修复：多协议 DP8 粘滞路由（`/v1/messages`、`/v1/responses`、`/v1/completions`）

- **问题现象**：在 `TP8 + Attention-DP8`（8 个独立 RadixCache）或多实例部署下，仅 `/v1/chat/completions` 粘滞路由生效，而 Anthropic `/v1/messages`（Claude Code）、OpenAI `/v1/responses`（Codex）以及 `<4096` 字符增量 `/v1/completions` 粘滞命中率极低（线上修复前 `/v1/messages` 仅 **4.7%**，`/v1/responses` **0%**）。
- **根因定位**：
  1. 旧版 `ROUTABLE_PATHS` 遗漏 `"/v1/messages"`，请求直接 `passthrough` 跳过 `X-Data-Parallel-Rank` 注入；
  2. Claude Code 每轮会将 `"cache_control": {"type": "ephemeral"}` 从旧消息/工具挪到最新一轮，并可能动态追加工具（`ToolSearch`），原始前缀哈希在 `messages[0]` 即断链；
  3. `/v1/responses` 缺少 `input: list[dict]` 解析、首轮字符串 ↔ 次轮 `input_text` 块归一化、`status`/`id` 易变字段剥离，以及 `prompt_cache_key` / `previous_response_id` 会话亲和；
  4. `/v1/completions` 原按固定 `4096` 字符切块，短续写无公共前缀边界。
- **修复源码**（纯标准库、零外部依赖，可直接替换或对照合并）：[`patches/tf500_dp_router.py`](patches/tf500_dp_router.py)
  - 补全 `ROUTABLE_PATHS`（含 `/v1/messages`）并统一 `path.rstrip("/")`；
  - 递归剥离 `cache_control`、`status` 与 Responses 消息 `id`，统一字符串与 `text`/`input_text`/`output_text` 单文本块表示，放宽 Responses 项上限至 `512`；
  - 四级粘滞查找（跳过纯 `system`/`developer` 防 Rank 0 热点）：`previous_response_id` → 含 `tools` 精确前缀 → 显式会话键（`prompt_cache_key`、`conversation`、Claude Code `_session_`、`session_id`/`x-session-id` 等 Header）→ 忽略 `tools` 前缀兜底；
  - `/v1/completions` 改用渐进边界（`256 / 1024 / 4096...` 字符、`64 / 256 / 1024...` token IDs）；
  - SGLang 侧无需改动（已验证 `sglang/srt/entrypoints/anthropic/serving.py` 会将 `raw_request` 转发给 `openai_serving_chat`，原生消费 `X-Data-Parallel-Rank`）。
- **快速自测与接入注意**：
  ```bash
  # 运行内置多协议自测（覆盖 Claude Code / Codex / Completions / 防 system 热点）
  python patches/tf500_dp_router.py
  ```
  - 代理层需保持**单进程运行**（内存 LRU 不跨 worker 共享）；判断 >64 KB 请求体是否解析 JSON 时同步改用 `path.rstrip("/") in ROUTABLE_PATHS`；释放租约时可透传 `response_id=extract_response_id(...)`；若高并发回放出现 `overload_fallback`，可调大 `TF500_PROXY_STICKY_MAX_SKEW`（默认 `4`）。
  - 行为开关（均通过环境变量零改代码生效）：
    - `TF500_PROXY_STICKY_FALLBACK_MIGRATE=0|1`（默认 **`0`**：`overload_fallback` 仅溢出当前单笔请求，**不改写原会话 LRU 归属**，下一轮自动回到原 rank 继续吃热前缀，避免一次抖动导致永久搬家与反复冷重算）；
    - `TF500_PROXY_STICKY_MISS_POLICY=least_loaded|hash`（默认 `least_loaded` 保证单进程精准均衡；多副本代理或频繁重启容器可设 `hash`，按 `session_keys[0]` / 首条非 system 前缀稳定锚点确定性取模并保留过载保护）；
    - `TF500_PROXY_STICKY_NOKEY_RANK=-1|0..7`（默认 `-1` 走负载均衡；设 `0..7` 可将无键/纯 system 短请求收敛至指定 rank）。
  - 统计侧注意：SGLang `/v1/messages` 在 `cached_tokens == 0` 时会按 Anthropic 规范省略 `cache_read_input_tokens` 字段（开启 `--enable-cache-report` 且真实命中 `> 0` 时正常返回）。
- **线上实测收益**：修复上线后 `/v1/messages`（Claude Code）粘滞命中率从 **4.7% → 99.5%**、真实 KV 缓存命中 **`99.3%`**；`/v1/responses` 真实 KV 缓存命中 **`97.7%`**。

---

## 三、评测复现工具（适用于任意 OpenAI 兼容推理服务）

本仓库公开完整评测脚手架，你可以用同一口径测试任意 OpenAI 兼容后端：

```bash
# 1. 两阶段冷 Prefill + 并发 Decode 基准测速
python bench/bench_serving.py --host 127.0.0.1 --port 8000 --concurrencies 1,4,8,16,32,64 --two-phase

# 2. 多轮并发 Agent 回放基准（检验前缀粘滞缓存与多轮延迟）
python bench/agent_replay.py --host 127.0.0.1 --port 8000 --concurrency 16 --turns 4

# 3. 长上下文全矩阵两阶段测速脚本（参考 LocalMaxxing 8K–1M 口径）
python bench/localmaxxing_c/remote_bench_localmaxxing_c.py
```

---

## 四、公开仓库目录结构

```text
xtier_86kd/
├── README.md                                  # 项目总览、56 格终版战报、70 分钟 dsh 实测与实现导读
├── LICENSE                                    # Apache-2.0（覆盖本公开仓库文档、报告与评测脚本）
├── docs/
│   └── ARCHITECTURE.md                        # 五大核心支柱架构图、实现方法与关键算法伪代码
├── patches/
│   ├── sglang_mm_wide_pad_shared_prefix.py    # SGLang 长会话多模态插图前缀缓存修复源码（可直接替换或运行时 install()）
│   ├── sglang-mm-wide-pad-shared-prefix.patch # 同等修复的标准 unified diff 补丁（80/80 验证通过）
│   └── tf500_dp_router.py                     # 多协议 DP8 粘滞路由器源码（支持 Chat / Messages / Responses / Completions）
└── bench/
    ├── bench_serving.py                       # 多并发两阶段冷 Prefill / Decode 基准工具
    ├── agent_replay.py                        # 多轮并发 Agent 回放与日志分析工具
    ├── compare_results.py                     # 压测结果对比脚本
    ├── localmaxxing_c/
    │   ├── remote_bench_localmaxxing_c.py     # 8K–1M × 1–64 统一两阶段矩阵测速工具
    │   └── run_extreme_cells_overlap.py       # 极限长上下文满波重测工具
    └── reports/
        ├── 16-wave4-无损加速与全量实测报告.md    # 最终 Wave 4 全量实测与验证门禁报告
        └── data/                              # 6 份脱敏原始 JSON 实测数据（56 格 / dsh / PPL / 门禁）
```

---

## 五、许可证

本公开仓库中的文档、实测报告、数据与评测脚本采用 Apache-2.0 协议开源，详见 [`LICENSE`](LICENSE)。核心加速引擎与私有运行时补丁不包含在本仓库中。
