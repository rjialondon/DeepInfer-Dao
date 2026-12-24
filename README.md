# DeepInfer-Dao · 斗转星移

这是 DeepSeek-AI 的 DeepInfer 推理框架的社区道码移植版。项目逐个选取能与原版对拍的 Python 或 C++ 源文件，把业务逻辑迁到同目录的 `.dao`，保留原有调用入口。运行时由香炉（Xianglu）执行道码。所用上游快照为 `7008148`，在本仓可用 `e52cbdd` 检出迁移前的源码。[上游快照](https://github.com/deepseek-ai/DeepInfer/tree/700814822b63fd04b73146b7deb346380cd90351) · [采集版本记录](DeepInfer-下载记录.json)

本仓逐件交付已验收的移植成品，尚未迁移的业务沿用上游快照实现。道码和香炉仍在迭代，本批成品配套道码提交 `b076cdb214d3` 构建的香炉。问口返回「是／非」，旧版香炉与本批道码不兼容。香炉由道观发布。复跑所用的这一版可从望天仓库下载，按平台选择成品并核对 SHA-256。香炉源码目前在私仓维护，计划随道码主仓一同开源。[本批香炉版本与指纹](DeepInfer/doc/scheduler-dao.md#get-the-runtime)

DeepInfer-Dao is a community port of DeepInfer to Dao. The port preserves the original call sites and compares results against a pinned upstream snapshot. [English build and runtime guide](DeepInfer/README.md)

## 已验证的范围

主仓登记的 298 个业务源文件中有 **48 个**完成了迁移和调用验证，涉及请求调度与缓存块管理、V4 注意力与专家层、模型执行、采样和权重加载。对拍时给原版和道码版相同的输入，比较返回值、缓存写入，以及出错前的状态。[调度与块管理](DeepInfer/doc/scheduler-dao.md) · [注意力与专家层](DeepInfer/doc/attention-dao.md) · [采样与 DFlash](DeepInfer/doc/target-sampling-dao.md) · [模型执行](DeepInfer/doc/deepseek-dao.md)

图文分段路由、文本长度标记和张量合并已接入道码。空输入保留零长标记，图片按出现顺序合并。CPU 对拍覆盖了同一字典重复传入、处理中途更换处理器和拼接失败后的输入状态。Python 保留分段对象，Torch 执行张量操作。[路由](DeepInfer/deepinfer/ve/processor/mm_processor.dao) · [文本段](DeepInfer/deepinfer/ve/processor/text_processor.dao) · [合并](DeepInfer/deepinfer/ve/processor/common.dao) · [离线对拍](DeepInfer/scripts/check_processor.py)

任意分辨率图像的尺寸规划、token 排布、缓存淘汰和延迟加载已接入道码。CPU 对拍覆盖 435 组几何输入，另核对极端宽高比、坏图重试、实际像素和整批图像的字节顺序。Pillow 执行解码和缩放，NumPy 与 Torch 处理数组和张量。未验证 GPU 归一化或视觉编码。[道码](DeepInfer/deepinfer/ve/processor/image_processor.dao) · [离线对拍](DeepInfer/scripts/check_image_processor.py)

V4.1 图像处理器的配置检查和组装已接入道码。模型加载和请求处理共用同一套设置。用本地生成的 PNG 核对图像占位符、已缓存的前缀和 CPU 打包的 RGB 字节。[道码](DeepInfer/deepinfer/hugging_face/processor.dao) · [离线对拍](DeepInfer/scripts/check_processor.py)

Hugging Face 分词器的选择和发布版词表检查已接入道码。用本地生成的 129,280 项词表从引擎构造函数加载，发布模式补齐 21 个占位符，原生模式保留词表和起始符设置。编码和解码仍由 Transformers 执行。[道码](DeepInfer/deepinfer/hugging_face/tokenizer.dao) · [离线对拍](DeepInfer/scripts/check_tokenizer.py)

结构化输出的掩码缓冲已接入道码。预填时每条请求占一行，解码时按每条请求的实际长度定位。CPU 对拍检查了草稿回退和同批请求的失败隔离。三条请求中第二条被拒时，两侧都返回 `[2, -1, 2]`，前后两条的掩码保持可用。锁页内存和 CUDA 事件用替身核对调用顺序。[道码](DeepInfer/deepinfer/structure_output/mask.dao) · [逐行对拍](DeepInfer/scripts/target_sampling_checks/mask.py)

结构化输出的语法编译入口已接入道码。道码按输入选择严格 JSON Schema、正则或 EBNF，处理缓存配置、异常和资源释放。xgrammar 负责实际编译。CPU 复测逐次读取缓存字节数，并让构建器重放前缀，检查匹配器能继续读到结束符。[道码](DeepInfer/deepinfer/structure_output/compiler.dao) · [编译与缓存对拍](DeepInfer/scripts/target_sampling_checks/compiler.py)

结构化输出构建器已接入道码。两个请求同时编译语法，第二条先完成时，调度器先接收第二条，第一条保留在待办队列。CPU 对拍从引擎提交请求，检查同步构建、异步交回、历史重放、失败状态和关停释放。线程池与语法编译继续使用 Python 和 xgrammar。[道码](DeepInfer/deepinfer/structure_output/so_matcher_builder.dao) · [并发与引擎对拍](DeepInfer/scripts/target_sampling_checks/builder.py)

结构化输出匹配器已接入道码。匹配正则 `ab` 时，先试走两个草稿 token，依次生成只允许 `a`、`b` 和结束符的三行掩码，再回退到试走前的状态。CPU 对拍沿原构建器和掩码缓冲区检查 25 个入口，语法编译和逐 token 语法判定继续使用 xgrammar。[道码](DeepInfer/deepinfer/structure_output/matcher.dao) · [调用方对拍](DeepInfer/scripts/check_matcher.py)

模型元数据管理已接入道码。给同样的层配置，主 KV 在 FP4 模式下每 16 个值共用一个缩放因子，滑窗 KV 仍为 32 个。构造器按原顺序校验压缩率、共享层和 Engram 配置，为预填、解码与重叠调度选择入口。CPU 对拍比较 9 个可调用入口、准备参数、异常和出错前已写入的字段。设备操作仍由原有后端执行。[道码](DeepInfer/deepinfer/model_executor/model_metadata_utils.dao) · [独立对拍](DeepInfer/scripts/check_model_metadata.py) · [V4 调用验证](DeepInfer/scripts/check_tensor_input_v4_callers.py)

提示词分段处理时，`ModelRunner.post_process` 通过原生绑定调用道码，逐行决定跳过、初始化、追加和返回历史。一个 7 个 token 的请求分两段预填，第一段返回空列表，第二段返回累计的 6 个对数概率。概率保存在请求的双精度向量中。[道码入口](DeepInfer/csrc/engine/process_output.dao) · [原生与调用方对拍](DeepInfer/scripts/check_process_output.py)

两轮重叠解码之间的请求匹配、输入准备和采样长度回写已接入道码。上一轮是请求 `[1,2]`，下一轮换成 `[2,3,1]` 并加一个填充位置，得到上一轮的行号 `[1,-1,0,-1]`。沿着真实 Worker 连跑三轮，只改请求 1 的一个 token，另两条请求的下一轮输入保持原值。原生接口继续提供张量和块表，CPU 对拍覆盖了请求换序、Engram 窗口和上一轮草稿的读取。[道码实现](DeepInfer/csrc/engine/zos.dao) · [原生对拍](DeepInfer/scripts/check_zos.py) · [三轮解码调用](DeepInfer/scripts/check_zos_callers.py)

采样之后的请求输出整理已接入道码。CPU 对拍沿原生绑定核对草稿 token 截断、目标 token 补发、对数概率、逐请求结束状态和输出槽复用。Python 端继续使用原来的结果指针访问、克隆和释放接口。[道码实现](DeepInfer/csrc/engine/outputs.dao) · [原生与调用链对拍](DeepInfer/scripts/check_request_outputs.py)

预填和解码共用的基础输入准备已接入道码。CPU 对拍沿原生入口核对实际 token、绝对位置、上下文长度、有效掩码、Engram 历史窗口和 KV 块表，并检查复用张量的地址和逐行写入。[道码](DeepInfer/csrc/engine/input_metadata/prepare_tensor_input_base.dao) · [原生与调用链试卷](DeepInfer/scripts/check_tensor_input_base.py)

V4 预填和解码的输入元数据已接入道码，包括压缩位置、滑窗缓存、分页、上下文并行和 YoCo 截断。原生入口可复用调用方的张量。CPU 试卷从两种入口核对整份元数据，再从 ModelRunner 跑到实际消费者。[道码](DeepInfer/csrc/engine/input_metadata/prepare_tensor_input_v4.dao) · [原生与调用链试卷](DeepInfer/scripts/check_tensor_input_v4.py)

采样准备的两个原生入口已接到道码。预填选哪一行、何时抑制 EOS、推测解码去哪个槽读草稿，以及哪些请求需要结构化输出掩码，都由香炉计算。CPU 对拍中只把第一个请求的草稿读槽从 2 改为 1，两请求各自接受的草稿数从 `[2,0]` 变为 `[0,0]`，最终 token 从 `[7,8]` 变为 `[5,8]`。张量分配和设备复制继续走原生接口。[道码选行](DeepInfer/csrc/engine/prepare_sample.dao) · [原生对拍](DeepInfer/scripts/check_prepare_sample.py) · [实际采样调用](DeepInfer/scripts/check_prepare_sample_callers.py)

主模型工作量估算器 `FlopsEstimator` 的逐层系数、滑窗、压缩键计数和 YOCO 截断公式由道码直接计算。C++ 从原模型元数据取值，向香炉传整数，并把两项计数交回采样准备入口。同一个四行预填样例，关闭截断时注意力和总 FLOPs 分别是 192、356，启用 compact 后是 72、164。这里统计的是模型运算量。[道码公式](DeepInfer/csrc/engine/flops_estimator.dao) · [原生接口对拍](DeepInfer/scripts/check_flops_estimator.py) · [采样准备调用](DeepInfer/scripts/check_flops_callers.py)

解码耗时曲线的缓存已从原 `ModelRunner.profile_decode_perf` 接入道码。两个 Gloo 进程在缓存首次缺失时都参加计时，只有 rank 0 将曲线写盘。再次调用时，两个进程从缓存取得同一条曲线，均跳过图重放和计时归约。最新文件损坏时，两个进程都收到上一份有效曲线。这里用的是受控耗时。[缓存对拍](DeepInfer/scripts/check_decode_perf_cache.py) · [双进程调用对拍](DeepInfer/scripts/check_decode_perf_callers.py)

模型输出缓冲的切片和原地写入已进入道码。用 CPU 张量执行原图运行器的捕获与输出交回逻辑，可以同时核对有效行、填充行和共享存储。图和流在试卷中由受控对象提供。[模型输出对拍](DeepInfer/scripts/check_model_output.py)

模型配置加载已从原 `ModelConfig` 构造和恢复入口接入道码。样例里 18 个运行时 token 压缩后有 9 个 KV 位置，每块容纳 4 个位置，可用 3 块。配置请求 3 块能加载，改成 4 块就得到原版的容量错误。恢复对象时会重读同一份 `config.json`，改动词表大小后，恢复对象和先前已构造的对象分别读到 47 和 32。[配置加载对拍](DeepInfer/scripts/check_model_config_loader.py)

Hugging Face 配置解析器把同一份 `config.json` 转成注意力、DFlash、Engram、视觉和共享缓存配置。四个主层加一个草稿层时，只在 `kv_source_layer_ids` 中增添第 2 层，重新加载后，五层的 KV 来源从 `[0,0,0,0,4]` 变成 `[0,0,2,2,4]`。试卷从配置文件一直核到实际的跨层拓扑对象。[配置解析道码](DeepInfer/deepinfer/hugging_face/config.dao) · [封存版与移植版对拍](DeepInfer/scripts/check_hf_config.py)

注意力配置表里夹着模型输出头。元数据和 YOCO 现在通过道码逐层取配置，跳过输出头并保留各业务层的原对象。试卷改动一个消费层的稀疏索引和滑窗设置，密集注意力压缩率从 `[1]` 变成 `[1, 2]`，YOCO 随之启用隐藏状态共享。单独换掉输出头时，两项观察都保持原值。[运行时层号对拍](DeepInfer/scripts/check_layer_utils.py)

采样链接入请求参数、目标与草稿协调器、采样辅助函数。8,193 行提示词分两批计算，三个请求分别得到 8,192 行、`None` 和 1 行。两请求推测解码时，只改第二轮的一个黄金 token，该轮输出由 `[6,2]` 变为 `[11,2]`，草稿回写会继续影响下一轮。[采样调用方与复跑方法](DeepInfer/doc/target-sampling-dao.md)

例如，六层模型中，前四层共用第 0 层的主 KV 缓存，索引 K 缓存分成两组。经缓存管理器写入 CPU 张量后，原版和道码版的主 KV 都读回 `[10,10,10,10,14,15]`，索引 K 都读回 `[20,20,22,22,24,25]`。这个案例已在 macOS arm64 和 Ubuntu x86-64 的源码树及搬移后的 wheel 中复核。GPU/NPU 专用内核、真机多卡时序和整机吞吐仍待对应硬件验证。[跨层共享实现](DeepInfer/deepinfer/model_executor/models/v4_modules/cross_layer.dao) · [Ubuntu 回归记录](https://github.com/rjialondon/DeepInfer-Dao/actions/runs/47183577323)

## 在 CPU 上复跑跨层共享

准备 Git 和 Python 3.12 或 3.14，按运行指南下载对应平台的香炉、核对 SHA-256，再把 `DEEPINFER_DAO_FURNACE` 设为香炉可执行文件的绝对路径。下面这组配置测试只用 Python 标准库和香炉，无需模型权重。从包含基线提交的 Git 工作副本根目录执行。[香炉下载、校验与环境设置](DeepInfer/doc/scheduler-dao.md#get-the-runtime)

```sh
check_dir=$(mktemp -d)
git archive e52cbdd:DeepInfer \
  deepinfer/attrdict.py \
  deepinfer/model_executor/models/v4_modules/cross_layer.py | tar -x -C "$check_dir"

python3 -I -B DeepInfer/scripts/check_cross_layer.py --lattice \
  --project DeepInfer --original "$check_dir" --report "$check_dir/result.json"
printf 'Report: %s/result.json\n' "$check_dir"
```

测试穷举三个主层、一个草稿层的 64 种共享分界。预期报告中 `verification_ok` 为 `true`，`accepted` 为 16，`rejected` 为 48，且 `source_digest` 与 `dao_digest` 相同。[复跑脚本](DeepInfer/scripts/check_cross_layer.py)

## 许可证

DeepInfer 主代码和本仓的道码移植沿用 Apache License 2.0。随源码收录的第三方组件遵循各自目录或文件中的许可和署名。道观发布的香炉成品适用单独的使用条款。个人学习、研究和复跑可按发行说明使用，商用或再分发须按说明取得许可。[项目许可证](LICENSE) · [第三方组件](DeepInfer/vendor) · [香炉发行说明](https://github.com/rjialondon/WangTian/blob/d32a4dda431b01bc276ca2d2416ef39b2ca838d2/香炉成品/说明.md)
