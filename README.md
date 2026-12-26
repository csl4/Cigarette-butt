# 烟头智能检测系统

**YOLO26n 目标检测 · Flask JSON API · Gradio WebUI**  
公共场所违规吸烟与火灾隐患巡查的烟头识别子项目：上传一张现场图片，自动定位烟头、统计数量、输出置信度与结构化 JSON，并给出红/绿预警。

![WebUI 首页](docs/images/webui_home.png)

---

## 一、项目成果速览

| 维度 | 结果 |
|---|---|
| 数据标注 | 原始数据集自带 COCO 标注，转为 YOLO：`train` 2000 张 / 2000 框、`val` 200 张 / 200 框、`real_test` 10 张无标注；单类别 `cig_butt`（烟头）。另接入 3 个公开真实数据集（TACO、Kaggle eyadamin、Kaggle lorinc，dHash 去重后 2632 张）用于微调，原始数据未改动 |
| 模型 | **YOLO26n**，复用 `E:\582104430\计算机视觉\04-代码\02_目标检测\04_yolo26-master` 原代码与 `yolo26n.pt` 预训练权重；原始 512×512 训练 35 轮得到基线 → 外部真实数据 640 微调 18 轮（v1）→ 异色烟头温和增强 12 轮 + **权重融合**（75% v1 + 25% 温和增强），兼顾异色烟头与真实街景 |
| 验证集指标（原始 val 200 张，当前部署权重） | Precision **99.41%** · Recall **100.00%** · mAP@50 **99.93%** · mAP@75 **99.93%** · mAP@50-95 **90.68%**（v1 为 99.34% / 100.00% / 99.99% / 99.99% / 92.54%，基线为 99.89% / 100.00% / 100.00% / 100.00% / 94.14%） |
| 异色烟头指标（强色偏 val_color 200 张，当前部署权重 vs v1） | @512：mAP@50 **0.8097 → 0.9268**、mAP@50-95 **0.6166 → 0.7311**、Recall **0.7486 → 0.8800**；@640：mAP@50 **0.8479 → 0.9475**、mAP@50-95 **0.6260 → 0.7355** |
| 外部真实数据指标（当前部署权重 / v1 / 基线，@640） | 外部 val 460 张：mAP@50 **0.7457** / 0.7508 / 0.3242、mAP@50-95 **0.4807** / 0.4839 / 0.1907；外部 test 194 张：mAP@50 **0.7009** / 0.7043 / 0.3047、mAP@50-95 **0.4520** / 0.4597 / 0.1645（融合后相对 v1 基本持平） |
| 模型权重 | `models/best.pt`（5.23 MB，当前部署 = 75% v1 + 25% 温和异色增强的融合权重，α=0.25）；存档：`models/best_v1.pt`（异色增强前的部署权重）、`models/best_finetune_aug_mild.pt`、`models/best_baseline.pt`；实验：`models/best_real_color.pt`（真实异色难例增量微调，未部署） |
| 真实场景测试 | `real_test` 10 张中 10 张检出烟头：当前部署权重 @512 共 **33 个**、@640 共 **37 个**（v1 为 34 / 36，基线 28 个），无标注仅定性 |
| 摄像头实时监控 | 两条路线：①「我的摄像头」——**每台电脑 / 手机用各自的摄像头**（浏览器 `getUserMedia` 采集 → 同机 API 逐帧检测 → 连续多帧报警并上报服务器抓拍与通知）；②服务端视频源——本机摄像头 / RTSP / 本地视频；推理尺寸 `imgsz` 可选（默认 640）；本地视频按原帧率节流回放；连续 3 帧报警 + 冷却去抖抓拍；MJPEG 实时流；演示视频 `assets/camera_demo.mp4`（6 场景 960×540@12fps 推近） |
| 报警通知（邮件/短信） | 报警后自动推送：邮件走 SMTP（HTML 正文 + 抓拍附件）、短信支持阿里云 / Twilio / 通用 Webhook（可接任意网关/企业微信/钉钉）；异步队列不阻塞监控；通知冷却、最少检出数可配；WebUI 面板展示渠道状态并可一键发测试通知；`dry_run` 演练模式写预览文件 |
| Flask JSON API | 默认监听 `0.0.0.0:5000`（本机 `http://127.0.0.1:5000`，局域网 `http://<本机IP>:5000`）：健康检查、模型信息、multipart / base64 / 批量检测、带框图片 Base64 与落盘 URL、摄像头接口、通知状态与测试接口 |
| Gradio WebUI | 默认监听 `0.0.0.0:7860`（本机 `http://127.0.0.1:7860`，局域网 `http://<本机IP>:7860`）：单图检测、批量检测（画廊 + 汇总表 + JSON 报告下载）、摄像头监控（含通知面板）、模型指标与 API 文档 |
| 自动化测试 | Flask `test_client` 11 个接口用例 + 摄像头 9 个用例 + 报警通知 14 个用例 + 浏览器端摄像头（`/api/camera/client-alarm` 与面板标记）9 个用例（共 43 个）全部通过；Playwright + Edge 无头浏览器验证 WebUI 单图、批量、模型页、摄像头页（含通知面板与测试通知）、「我的摄像头」面板（虚拟摄像头采集 → 检出 → 报警上报 → 停止）均可用 |

> 想直观看到每个模型的差异与选型依据，见 **6.7 节「全部模型差异总览」**（含演化谱系图、全模型横向指标表、融合比例扫描表）；详细业务流程、每个代码文件的职责与调用关系见 **[`docs/业务流程与代码说明.md`](docs/业务流程与代码说明.md)**（阶段 14 有完整选型依据与评估口径）。

---

## 二、界面预览

| 单图检测（真实样例，检出 2 个烟头） | 模型指标与训练可视化 |
|---|---|
| ![单图检测](docs/images/webui_single.png) | ![模型与 API](docs/images/webui_model.png) |

---

## 三、项目结构

```text
烟头智能检测系统/
├── app.py                         # 统一启动器：all / api / webui 三种模式
├── config.py                      # 路径、阈值、端口等全局配置
├── detector.py                    # 推理核心：加载、推理、结构化、画框、base64
├── camera.py                      # 摄像头/RTSP/视频流实时检测：取帧、报警抓拍、MJPEG
├── notify.py                      # 报警通知：SMTP 邮件 / 阿里云短信 / Twilio / Webhook，异步队列 + 节流 + 记录
├── notify_config.example.json     # 报警通知配置模板（复制为 notify_config.json 后填写）
├── notify_config.json             # 报警通知实际配置（默认渠道关闭，按需填写后重启生效）
├── api.py                         # Flask JSON API（含摄像头与通知接口，Waitress 托管）
├── webui.py                       # Gradio 6 WebUI（单图/批量/摄像头监控/模型与 API）
├── prepare_dataset.py             # COCO → YOLO 转换、统计、标注检查图
├── train.py                       # YOLO26 训练入口（复用原仓库代码）
├── evaluate.py                    # 验证集评估、指标落盘、复制曲线图
├── predict_demo.py                # real_test 定性推理、总览图与 JSON
├── prepare_finetune_data.py       # 外部真实数据集清洗：dHash 同源去重、COCO/多边形→AABB、大图切块，生成 dataset_external/
├── finetune.py                    # 在 models/best.pt 上做外部数据微调，导出 models/best_v1.pt
├── evaluate_finetune.py           # 微调前后对比评估（原始 val@512/640 + 外部 val/test），写 models/finetune_eval.json
├── prepare_aug_dataset.py         # 异色烟头离线颜色/画质增强（--mild 温和配方、--include-external 混入外部真实数据）
├── evaluate_aug.py                # 增强权重 vs 部署权重并排评估（原始/异色/外部 val/test/real_test）
├── select_aug_weight.py           # 温和增强逐轮权重联合挑选（外部真实 val + 原始 val + 温和异色 val）
├── make_weight_soup.py            # v1 与温和增强权重线性插值融合（model soup）并搜最佳比例
├── make_demo_video.py             # 用 real_test 真实照片生成平滑推近的摄像头演示视频
├── make_cert.py                   # 生成局域网 HTTPS 临时证书（certs/fullchain.crt + server.key + rootCA.crt）
├── requirements.txt
├── dataset/                       # 转换后的数据（264MB 左右）
│   ├── cig_butt.yaml
│   ├── statistics.json
│   ├── images/{train,val,test}    # 2000 / 200 / 10
│   └── labels/{train,val}         # YOLO 标签 2000 / 200
├── dataset_external/              # 外部真实数据（382MB，仅微调用，不影响原始 val）
│   ├── external.yaml / SOURCES.md / manifest.csv / summary.json
│   └── images|labels/{train,val,test}   # 1978 / 460 / 194（TACO、Kaggle eyadamin、Kaggle lorinc）
├── dataset_aug_mild/              # 温和异色增强配置（aug_mild.yaml / val_color_mild.yaml / train_aug_mild.txt）
├── models/
│   ├── best.pt                    # 最终部署权重（= 75% v1 + 25% 温和异色增强融合权重）
│   ├── best_v1.pt                 # 异色增强前的部署权重（外部真实数据微调版，存档可回退）
│   ├── best_finetune_aug_mild.pt  # 12 轮温和异色增强最佳权重
│   ├── best_baseline.pt           # 原始训练基线权重（存档）
│   ├── soups/                     # 其余融合比例候选 a0.15/a0.2/a0.3/a0.5/a0.75（a0.25 即当前 best.pt）
│   ├── finetune_eval.json         # v1 微调前后对比指标
│   ├── aug_eval.json / aug_eval_mild.json / soup_a025_eval.json   # 异色增强与融合评估指标
│   └── model_info.json            # 当前部署权重的验证指标 + 训练配置快照
├── runs/
│   ├── train/cig_butt_yolo26n/    # results.csv、args.yaml、曲线、权重
│   ├── finetune/cig_butt_yolo26n_ft/     # v1 外部真实数据微调产物
│   ├── finetune/cig_butt_yolo26n_ft_aug/ # 50 轮强异色增强实验产物
│   ├── finetune/cig_butt_yolo26n_ft_aug_mild/ # 12 轮温和异色增强产物
│   └── val/cig_butt_yolo26n/      # PR/F1/混淆矩阵/验证预测批次图
├── assets/samples/                # WebUI 示例图（6 张别名 + 原始 10 张）
├── assets/camera_demo.mp4         # 无摄像头时「载入演示视频」的一键演示视频（6 场景 960x540@12fps）
├── certs/                         # 本地 HTTPS 临时证书（make_cert.py 生成，已在 .gitignore）
├── docs/
│   ├── 业务流程与代码说明.md
│   ├── images/                    # 标注样例、训练曲线、PR、混淆矩阵、真实场景预测、UI 截图
│   └── predictions/               # real_test 逐张带框结果
├── outputs/                       # 运行输出：带框图、批量报告、real_test JSON、camera_events/ 报警抓拍与 events.jsonl、notifications/ 通知记录与演练预览
├── tests/
│   ├── test_api.py                # 11 个 Flask 接口自动化用例
│   ├── test_camera.py             # 9 个摄像头模块与接口用例（视频源仿真 + 报警通知钩子）
│   ├── test_notify.py             # 14 个报警通知用例（邮件/短信发送、节流、演练、通知接口）
│   ├── test_client_camera.py      # 9 个浏览器端摄像头用例（client-alarm 记录/冷却/校验、面板标记）
│   ├── webui_smoke.py             # Playwright WebUI 冒烟测试（单图/批量/模型页）
│   ├── webui_camera_smoke.py      # 摄像头监控 Tab 浏览器冒烟测试
│   └── webui_client_camera_smoke.py # 「我的摄像头」面板浏览器冒烟（虚拟摄像头播放烟头样例）
└── README.md
```

---

## 四、快速开始

### 4.1 环境

已验证环境（本机）：

- Windows + NVIDIA GeForce RTX 4060 Laptop GPU（8GB）
- Python 3.11.18：`C:\Users\58210\miniconda3\envs\pythonproject\python.exe`
- PyTorch 2.14.1+cu126、ultralytics 8.4.238（训练复用原仓库）/ 8.4.253（部署）
- Flask 3.1.3、Flask-Cors 5.0.6、Gradio 6.34.0、Waitress 3.0.2、Pillow 13.0.0、pandas 3.1.0

在新环境中安装依赖：

```bash
pip install -r requirements.txt
```

### 4.2 一键启动（推荐）

在项目目录执行：

```bash
python app.py
```

启动后默认监听 `0.0.0.0`，本机与同一局域网的其他电脑 / 手机都可以直接访问（启动日志会打印自动探测到的本机局域网地址）：

- Gradio WebUI：本机 <http://127.0.0.1:7860>，局域网 `http://<本机IP>:7860`（例如 `http://192.168.15.140:7860`）
- Flask JSON API：本机 <http://127.0.0.1:5000>，局域网 `http://<本机IP>:5000`，健康检查 `/health`
- **HTTPS**：`certs/` 下存在证书时上述地址自动变为 `https://`（用于局域网网页调用摄像头，见 4.2.2）

首次启动若弹出 Windows 防火墙提示，勾选“专用网络”并点“允许访问”即可。

只想启动其中一个：

```bash
python app.py --mode api       # 仅 Flask API（5000）
python app.py --mode webui     # 仅 Gradio WebUI（7860）
python app.py --mode all --no-browser --api-port 5001 --webui-port 7861
```

#### 4.2.1 局域网访问（手机 / 其他电脑）

`python app.py` 默认就监听 `0.0.0.0:5000` 与 `0.0.0.0:7860`，**不需要任何额外脚本或参数**：

1. 在项目目录执行 `python app.py` 启动。
2. 启动日志会打印自动探测到的本机局域网地址，例如 `http://192.168.15.140:7860`，同 Wi‑Fi / 同路由器的其他电脑或手机用浏览器直接打开即可；WebUI 的 API 接口说明页和摄像头“流畅实时流”地址也会自动显示成局域网 IP（如 `http://192.168.15.140:5000/...`）。
3. **防火墙**：Windows 首次弹出“Windows Defender 防火墙已阻止此应用的部分功能”时，勾选“专用网络”并点“允许访问”。若已点过取消或没有弹窗，以管理员身份打开 CMD 执行一次即可（之后不再需要任何脚本）：
   ```
   netsh advfirewall firewall add rule name="CigaretteButt 5000/7860 - LAN" dir=in action=allow protocol=TCP localport=5000,7860 remoteip=localsubnet profile=any enable=yes
   ```

只允许本机访问（回到旧行为）：`python app.py --api-host 127.0.0.1 --webui-host 127.0.0.1`，或设置环境变量 `API_HOST=127.0.0.1`、`WEBUI_HOST=127.0.0.1`。

注意：5000 对局域网开放后，同网段设备可调用 `/api/camera/*`、`/api/notify/test` 等接口（测试通知会真实发邮件 / 短信），建议只在可信的局域网内使用。

#### 4.2.2 HTTPS 临时证书（局域网网页调用摄像头）

浏览器只允许 `localhost` 或 HTTPS 页面调用摄像头（`getUserMedia`）；其他电脑 / 手机用 `http://<本机IP>:7860` 打开时「我的摄像头」会被浏览器拦截。项目内置自签证书脚本：

```bash
python make_cert.py      # 生成 certs/：含 192.168.15.140、当前局域网 IP、127.0.0.1、localhost 的证书（有效期 365 天）
python app.py            # 检测到 certs/fullchain.crt + certs/server.key 后自动改用 HTTPS
```

- 访问地址变为 `https://<本机IP>:7860` 与 `https://<本机IP>:5000`；首次打开浏览器会提示「您的连接不是私密连接」，点「高级 → 继续前往」即可（WebUI 与 API 端口各需确认一次）。
- 想彻底消除警告：双击 `certs/rootCA.crt` 安装到「受信任的根证书颁发机构」（本地计算机），重启浏览器。
- 证书有效期 365 天，IP 变化后重新执行 `python make_cert.py` 重签；临时关闭 HTTPS：`set APP_HTTPS=0 && python app.py` 或删除 `certs/`；证书目录已在 `.gitignore`，不会入库。

### 4.3 从零复现

```bash
# 1) COCO 标注 -> YOLO 格式，生成 yaml / 统计 / 标注检查图
python prepare_dataset.py --fresh

# 2) 训练 YOLO26n（RTX 4060 约 20 分钟，自动早停；最佳权重复制到 models/best.pt）
python train.py --epochs 35 --batch 8 --workers 2 --patience 12 --name cig_butt_yolo26n

# 如中途异常退出，可从 runs/train/cig_butt_yolo26n/weights/last.pt 续训
python train.py --resume --name cig_butt_yolo26n

# 3) 验证集评估，生成 models/model_info.json 与 docs/images 下的曲线图
python evaluate.py

# 4) real_test 定性测试，生成总览图与 outputs/real_test_results.json
python predict_demo.py

# 5) 接口自动化测试（11 个用例）
python -m unittest tests.test_api -v

# 6) 摄像头模块与接口自动化测试（9 个用例，用合成视频仿真视频源）
python -m unittest tests.test_camera -v

# 6.1) 报警通知（邮件/短信）自动化测试（14 个用例，不依赖真实账号）
python -m unittest tests.test_notify -v
# 配置报警通知：编辑 notify_config.json（或参考 notify_config.example.json），改完重启服务

# 7) 可选：外部真实数据微调（需先下载公开数据集，见 6.4 节）
python prepare_finetune_data.py          # dHash 去重 + 转 YOLO，生成 dataset_external/ 与 dataset/finetune.yaml
python finetune.py --epochs 18 --batch 8 --imgsz 640 --workers 0   # 从基线 best.pt 微调，产出 models/best_v1.pt
python evaluate_finetune.py              # 原始 val 与外部 val/test 对比评估，写 models/finetune_eval.json

# 启用 v1 微调权重（异色增强前的部署版本）：备份基线 -> 覆盖 best.pt -> 刷新 model_info 与图表
copy models\best.pt models\best_baseline.pt
copy models\best_v1.pt models\best.pt
python evaluate.py --weights models/best.pt --name cig_butt_yolo26n_ft --train-dir runs/finetune/cig_butt_yolo26n_ft --workers 0
python predict_demo.py

# 7.1) 可选：异色烟头温和增强微调 + 权重融合（本项目当前部署权重来源，见 6.6 节）
python prepare_aug_dataset.py --mild --include-external --out dataset_aug_mild
python finetune.py --data dataset_aug_mild/aug_mild.yaml --weights models/best.pt --name cig_butt_yolo26n_ft_aug_mild --epochs 12 --imgsz 640 --batch 8 --workers 0 --lr0 0.0006 --close-mosaic 3 --degrees 12 --translate 0.1 --scale 0.5 --shear 2 --perspective 0.0003 --flipud 0.05 --mosaic 0.8 --mixup 0.05 --erasing 0.2 --hsv-h 0.01 --hsv-s 0.5 --hsv-v 0.35 --save-period 2 --export models/best_finetune_aug_mild.pt
python select_aug_weight.py --extra models/best_finetune_aug_mild.pt
python make_weight_soup.py --alphas 0.15,0.2,0.25,0.3,0.5,0.75
python evaluate_aug.py --weights models/best.pt --color-yaml dataset_aug/val_color.yaml --color-name color_val --out models/soup_a025_eval.json
# 当前 best.pt 已是融合权重，只需刷新 model_info 与图表
python evaluate.py --weights models/best.pt --imgsz 512 --name cig_butt_yolo26n_soup_a025 --train-dir runs/finetune/cig_butt_yolo26n_ft_aug_mild --workers 0

# 8) 可选：重制摄像头演示视频
python make_demo_video.py                # 由 real_test 真实照片生成 960x540@12fps 推近视频 assets/camera_demo.mp4
```

### 4.4 摄像头实时监控快速体验

**路线 A：多台电脑 / 手机各用「自己的摄像头」（我的摄像头）**

服务器只跑模型，每台设备用访问者本机的摄像头：浏览器打开 `https://<服务器地址>:7860`（先按 4.2.2 生成证书；未启用 HTTPS 时用 `http://` 并参考下面的兜底方案）→「摄像头监控」Tab 顶部「我的摄像头」→ 点「开启我的摄像头」→ 浏览器请求摄像头权限，前端每约 200ms 截一帧 `POST` 到同机 API `/api/detect` → 回传带框画面、当前检出数、置信度与连续检出帧；连续 `连续报警帧数`（默认 3 帧）检出即页面报警，并把带框抓拍 `POST /api/camera/client-alarm` 到服务器：保存到 `outputs/camera_events/`、写入事件表与抓拍画廊、按 `cooldown` 去抖后推送邮件 / 短信通知。每台设备互不影响（服务端按客户端 IP 各自冷却）。

- 浏览器只允许 **`localhost` 或 HTTPS** 页面直接开摄像头。**推荐启用 HTTPS**：项目目录执行 `python make_cert.py` 生成含本机 IP 的临时证书，再 `python app.py`，用 `https://<本机IP>:7860` 访问（首次点「高级 → 继续前往」，详见 4.2.2）。若仍用 `http://<本机IP>:7860`：在**那台设备**的 Chrome 地址栏打开 `chrome://flags/#unsafely-treat-insecure-origin-as-secure`（Edge 为 `edge://flags/`），把页面地址填入并选 Enabled 后重启浏览器；手机等不便改设置的设备可直接用「手机拍照检测」（调用系统相机拍照，同样走检测 + 报警上报）。
- 面板可调：置信度 conf、推理尺寸 imgsz（512/640/800）、连续报警帧数、报警冷却（秒）、检测间隔（毫秒）。

**路线 B：服务端接视频源（本机摄像头 / RTSP / 本地视频）**

**WebUI（推荐）**：启动服务 → 浏览器打开 `http://127.0.0.1:7860` → 切到「摄像头监控」Tab：

1. 视频源填 **`0`**（本机默认摄像头），或填 RTSP 地址如 `rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101`，或填本地视频路径；推理尺寸 `imgsz` 默认 640（可选 512/640/800，小目标建议 640 以上）；
2. 没有可用摄像头时，点击「载入演示视频」会自动填入内置的 `assets/camera_demo.mp4`（6 个真实场景 × 2.2 秒、960×540@12fps、带缓慢推近的循环演示视频）；
3. 点击「开始监控」：右侧实时画面叠加检测框与底部 `LIVE / ALARM` 状态条；本地视频按自身帧率（12fps）节流回放，连续 `alarm_frames` 帧（默认 3）检出烟头触发红色报警卡，并按 `cooldown`（默认 10 秒）自动保存抓拍图到 `outputs/camera_events/`、写入 `events.jsonl` 与事件表；
4. 点击「停止监控」释放摄像头。

**命令行**（独立运行，带 OpenCV 预览窗口；按 `q` 退出）：

```bash
# 本机摄像头 0（预览窗口）
python camera.py --source 0

# RTSP 网络摄像头（无窗口后台运行，按 Ctrl+C 退出）
python camera.py --source "rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101" --no-window

# 本地视频循环演示 10 秒（无窗口）
python camera.py --source assets/camera_demo.mp4 --no-window --duration 10
```

**更流畅的实时画面**：启动 `all` 或 `api` 模式后，浏览器直接打开 **`http://127.0.0.1:5000/api/camera/stream`** 即可看到 15fps 的 MJPEG 实时带框画面（`<img src>` 可直接嵌入第三方页面）。

---

## 五、数据标注与转换

### 5.1 数据集情况

| 子集 | 图片数 | 标注框数 | 标注文件 | 说明 |
|---|---:|---:|---|---|
| train | 2000 | 2000 | `train/coco_annotations.json` | 每图恰好 1 个烟头；全部 512×512 |
| val | 200 | 200 | `val/coco_annotations.json` | 每图恰好 1 个烟头；全部 512×512 |
| real_test | 10 | — | 无 | 多目标/单目标混合的真实场景，仅作定性展示 |

- 类别：COCO `category_id=1 → cig_butt`，YOLO 下标 `0`；
- 框尺寸（像素）：宽中位数 65、最小 16、最大 209；高中位数 66、最小 16、最大 213；
- 原始标注为 COCO 格式（含 segmentation 与 bbox），本项目取 bbox 做目标检测；
- 转换后异常框 0 个，train/val 标签与图片一一对应。

![标注样例：COCO 真值框转换后的检查图](docs/images/annotation_examples.jpg)

### 5.2 COCO → YOLO 公式

COCO `bbox=[x, y, w, h]`（左上角 + 宽高，像素）先裁剪到图像范围，再转成归一化中心点格式：

```text
cx = (x + w / 2) / W
cy = (y + h / 2) / H
nw = w / W
nh = h / H
label 行 = "0 cx cy nw nh"
```

坐标保留 6 位小数，全部由 `prepare_dataset.py` 自动完成，并写出 `dataset/statistics.json` 与 `dataset/cig_butt.yaml`。

### 5.3 如需继续标注

原始标注已经齐全，本项目没有重新手工标框。若后续要补充现场数据（密集烟头、遮挡、夜间、误检负样本），可使用课程提供的：

```text
E:\582104430\计算机视觉\04-代码\02_目标检测\02_Demo-X-AnyLabeling\X-AnyLabeling-CPU.exe
```

在 X-AnyLabeling 中新建 `cig_butt` 类别，导出 COCO 或 YOLO 格式后并入 `dataset`，再执行 `train.py` 与 `evaluate.py`。标注规范见 `docs/业务流程与代码说明.md` 阶段 1。

---

## 六、模型训练与评估

### 6.1 为什么选 YOLO26n

- 任务要求“YOLO 系列模型（自选）”，原代码目录同时有 YOLOv5 与 YOLO26；YOLO26 为更新的端到端检测器（默认无需 NMS 后处理），部署链路短；
- `n` 版本最轻量，权重 25MB，适合 8GB 显存的笔记本 GPU 和实时巡检；
- 数据只有单类别 2200 个框且背景多样，COCO 预训练的 YOLO26n 迁移效果已经足够好（见指标）；
- 训练直接复用原 `04_yolo26-master` 仓库源码（`sys.path` 注入），不是重新安装另一套训练框架。

### 6.2 训练配置

| 参数 | 值 |
|---|---|
| 基础权重 | 原仓库 `yolo26n.pt`（训练中途曾异常退出一次，从 `last.pt` 断点恢复并跑完 35 轮） |
| epochs / patience | 35 / 12（早停） |
| imgsz / batch / workers | 512 / 8 / 2 |
| optimizer / cos_lr | auto（最终解析为 AdamW）/ True |
| close_mosaic | 10 |
| seed / deterministic / AMP | 42 / True / True |

完整参数见 `runs/train/cig_butt_yolo26n/args.yaml`。

### 6.3 基线模型验证集结果（原始训练，存档对比用）

评估时间：2026-12-24 20:35:20；评估脚本：`evaluate.py`；权重存档：`models/best_baseline.pt`；图表备份：`docs/images/baseline/`。

| Precision | Recall | mAP@50 | mAP@75 | mAP@50-95 | 单图推理均值（val） |
|---:|---:|---:|---:|---:|---:|
| 99.89% | 100.00% | 100.00% | 100.00% | 94.14% | 4.57 ms |

| 训练曲线 | PR 曲线 |
|---|---|
| ![results](docs/images/baseline/results.png) | ![PR](docs/images/baseline/BoxPR_curve.png) |

| 混淆矩阵 | 真实场景定性预测（基线，real_test，28 个） |
|---|---|
| ![confusion matrix](docs/images/baseline/confusion_matrix.png) | ![real_test predictions baseline](docs/images/baseline/real_test_predictions.jpg) |

**结果解读与局限**（基线模型）：

- 验证集 200 张全部为单烟头、背景与训练同分布，mAP@50 达到 100.00%，说明对“单目标、清晰可见”的烟头定位与分类都可靠；
- mAP@50-95 为 94.14%，主要受小目标框（最小 16 像素）边界回归精度影响；
- `real_test` 为无标注的定性测试，包含多烟头、成堆烟头和杂乱背景：基线 10 张中 10 张检出、共 28 个（**不能据此计算 mAP**）；目视复核可见，`0004` 图中约有 8 个烟头、基线在 conf=0.25 下仅检出 5 个，`0009` 的角落烟头堆也有漏检——密集/遮挡小目标是主要短板，这正是 6.4 节微调的动机；
- 模型只识别“烟头”这一物体，不做吸烟行为识别，也不适用于夜间/强逆光等极端成像（训练数据未覆盖）。

### 6.4 外部真实数据微调（泛化到真实街景）

**为什么做**：原始训练集是 512×512 单烟头课程图，模型在原始 val 上已接近满分，但面对真实街景（多烟头、密集堆放、草地/沥青小目标、低对比度）时召回不足——`real_test` 0004/0009 与演示视频都暴露了这一点。仅调阈值治标不治本，因此在原权重上补充**真实公开数据**做微调。

**数据来源（全部为网络公开的真实照片，无任何生成/合成图像）**

| 来源 | 下载地址 | 许可 | 原样情况 | 采用方式 |
|---|---|---|---|---|
| TACO（Trash Annotations in Context） | `https://github.com/pedropro/TACO`（`data/annotations.json` + `img.tacodataset.org` 原图） | TACO 开放数据（学术引用 Proença & Simões, 2020；逐图许可见 `manifest.csv`） | COCO 标注，`Cigarette` 类 227 张图 / 663 个框，多为大分辨率、多目标 | COCO bbox → YOLO，原图长边 >1280 压缩，全部进 train |
| Kaggle `eyadamin1233/cigarettes-butts-yolov8-dataset` | `https://www.kaggle.com/datasets/eyadamin1233/cigarettes-butts-yolov8-dataset` | CC BY 4.0（Roboflow `cigarettesbutts-calculator` 项目导出） | YOLO 框与分割多边形混用（5 列），640×640，部分含增强 | 多边形转外接矩形（AABB）；按原划分 train 1440 / val 346 / test 80 进外部集 |
| Kaggle `lorinc/butt-field-2026-10-01` | `https://www.kaggle.com/datasets/lorinc/butt-field-2026-10-01` | CC BY 4.0（街头手机实拍、手工标注） | 4000×1800 大图，标注 `butt / maybe / rejected_proposals`，官方按时间分组 split | 切 3×2 / 2×3 小块（短边方向切 2、长边切 3）；`butt` 框裁剪到块内且面积/边足够才保留；`maybe/rejected` 仅作难负例保留所在块，其余纯背景块训练时丢弃（750→311）；val/test 保留全部 |

> **同源重复数据甄别**：Kaggle `yunkaggler/cigarette-butts` 与 GitHub `KabirAhmad4/CigWasteNet` 经 64 位 dHash 比对与课程原始数据 **100% 同源**（同一批 2000+200 张图），属于重复数据，**已弃用删除，不参与训练**。

**去重与防泄漏**（`prepare_finetune_data.py`）

- 64 位 dHash（8×8 灰度差值哈希）；外部图片与原始 `dataset/images/train` + `val` 全部比对，汉明距离 **≤6 视为重复剔除**（实际剔除 2 张），避免外部数据混入/泄露原始验证分布；
- 外部三源之间 dHash **≤4 只保留先处理的一份**（剔除 299 张）；
- 原始 `dataset/` 及原始 train/val/test 划分**未做任何改动**。

**入库结果**（`dataset_external/summary.json`）

| 子集 | 图片数 | 框数 | 来源构成（图片数） | 用途 |
|---|---:|---:|---|---|
| train | 1978 | 2936 | TACO 227 / eyadamin 1440 / lorinc 311 | 与原始 train 合并微调 |
| val | 460 | 546 | eyadamin 346 / lorinc 114 | 外部验证（不参与训练，含原始 TACO 无 val） |
| test | 194 | 111 | eyadamin 80 / lorinc 114 | 外部测试（仅评估） |

**微调配置**（`finetune.py`，完整参数见 `runs/finetune/cig_butt_yolo26n_ft/args.yaml`）

| 参数 | 值 | 说明 |
|---|---|---|
| 起点权重 | `models/best.pt` | 在原模型上继续训练，不从头开始 |
| 训练集 | `dataset/finetune.yaml` → `dataset/finetune_train.txt` | 原始 train 2000 + 外部 train 1978 = 3978 张 / 4936 框（原 2000 + 外部 2936） |
| 验证集 | 原始 val 200 张 | 保持与基线同一验证口径，便于对比“是否遗忘原始分布” |
| epochs / patience | 18 / 6 | 上限 18 轮，6 轮无提升早停 |
| imgsz / batch / workers | 640 / 8 / 0 | 640 对小目标明显更稳；`workers=0` 规避 15.5GB 内存 + 页面文件紧张时 DataLoader 子进程被杀 |
| optimizer / lr0 / lrf / cos_lr | AdamW / 0.001 / 0.01 / True | 约为原训练 0.002 的一半，小学习率微调防灾难性遗忘；warmup 1 轮 |
| close_mosaic / seed / AMP | 5 / 42 / True | 最后 5 轮关闭 Mosaic；其余同原训练 |

**微调前后对比**（`evaluate_finetune.py`，同一 `model.val()` 口径，完整数值见 `models/finetune_eval.json`）

| 评估集合 | 模型 | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---:|---:|---:|---:|
| 原始 val 200 张 @512 | 基线 `best_baseline.pt` | 0.9989 | 1.0000 | 1.0000 | 0.9414 |
| 原始 val 200 张 @512 | 微调 `best_v1.pt` | 0.9934 | 1.0000 | 0.9999 | 0.9254 |
| 原始 val 200 张 @640 | 基线 | 0.9994 | 1.0000 | 1.0000 | 0.9391 |
| 原始 val 200 张 @640 | 微调 | 0.9992 | 0.9950 | 0.9999 | 0.9295 |
| 外部 val 460 张 @640 | 基线 | 0.6235 | 0.3370 | **0.3242** | **0.1907** |
| 外部 val 460 张 @640 | 微调 | **0.7952** | **0.6538** | **0.7508** | **0.4839** |
| 外部 test 194 张 @640 | 基线 | 0.6476 | 0.3153 | **0.3047** | **0.1645** |
| 外部 test 194 张 @640 | 微调 | **0.7860** | **0.6306** | **0.7043** | **0.4597** |
| ├ eyadamin val 346 张 | 基线 → 微调 | 0.6488 → 0.7897 | 0.3406 → 0.6475 | 0.3266 → 0.7504 | 0.1961 → 0.4764 |
| ├ lorinc val 114 张 | 基线 → 微调 | 0.4023 → 0.8401 | 0.3415 → 0.7073 | 0.2580 → 0.7898 | 0.1169 → 0.5887 |
| ├ eyadamin test 80 张 | 基线 → 微调 | 0.5765 → 0.8148 | 0.3614 → 0.6747 | 0.3336 → 0.7860 | 0.1782 → 0.4975 |
| └ lorinc test 114 张 | 基线 → 微调 | 0.5490 → 0.8028 | 0.3571 → 0.5819 | 0.2757 → 0.6422 | 0.1576 → 0.4495 |

**结论**：

- 外部真实场景上提升显著：外部 val mAP@50 **0.324 → 0.751（+42.7 个点）**、mAP@50-95 **0.191 → 0.484**、召回 **0.337 → 0.654**；外部 test mAP@50 **0.305 → 0.704**、召回 **0.315 → 0.631**；两种来源（Roboflow 小图 / lorinc 街头大图切块）均大幅提升，没有只对单一来源过拟合；
- 原始 val 上几乎无损：mAP@50 1.0000 → 0.9999、Recall 1.0000 → 0.9950，mAP@50-95 94.14% → 92.54%（@512），属于用 1–2 个点的同分布精度换取真实场景 40+ 个点的泛化提升，符合预期；
- 定性：`real_test` 10 张检出数 28 → **34 个**（0004：5→7、0006：5→7、0009：5→8），密集堆叠场景的漏检明显减少（新总览图见 `docs/images/real_test_predictions.jpg`）。

### 6.5 v1 外部真实数据微调权重（当前部署权重的 75% 来源）验证结果

评估命令：`python evaluate.py --weights models/best.pt --name cig_butt_yolo26n_ft --train-dir runs/finetune/cig_butt_yolo26n_ft --workers 0`；存档权重：`models/best_v1.pt`。

| Precision | Recall | mAP@50 | mAP@75 | mAP@50-95 | 单图推理均值（val@512） |
|---:|---:|---:|---:|---:|---:|
| 99.34% | 100.00% | 99.99% | 99.99% | 92.54% | 4.06 ms |

### 6.6 异色烟头数据增强微调与权重融合（当前部署权重）

**为什么做**：现场烟头颜色差异大（受潮发黑、染色、滤嘴与纸身异色、灯光偏色），v1 对颜色与常规香烟差异较大的烟头召回偏低。针对这一痛点做了两轮数据增强实验：

1. **强增强 50 轮**（`prepare_aug_dataset.py` 默认配方：全局色相 ±0.2、饱和 0.35~1.9、框内强改色 ±45~150°、锐化/模糊/灰度/反相/噪声/JPEG；训练叠加在线 HSV `h0.03/s0.8/v0.5`、`degrees 20`、`mosaic 1.0`、`mixup 0.2`）：异色验证集 `val_color@512` mAP50-95 **0.6166 → 0.9008**，但外部真实 val@640 **0.4839 → 0.2222**、test@640 **0.4597 → 0.2228**，严重损害真实场景泛化，**弃用**（权重 `models/best_finetune_aug_raw.pt` 仅留实验）。
2. **温和增强 12 轮**（`prepare_aug_dataset.py --mild --include-external`：离线色相 ±0.06、饱和 0.78~1.32、框内改色 ±22~65° 概率 45%，去掉灰度/反相；训练集 = 原始 2000 + 温和增强 2000 + 外部真实 1978 = 5978 张；在线 HSV 降至 `h0.01/s0.5/v0.35`，lr0=0.0006，每 2 轮存权重，用 `select_aug_weight.py` 按「0.5×外部真实 val + 0.25×原始 val + 0.25×温和异色 val」联合挑选）：异色提升明显但外部 val 仍降约 0.05 点。
3. **权重融合（model soup）**：用 `make_weight_soup.py` 在 v1（`best_v1.pt`）与温和增强权重间线性插值，搜索比例 α∈{0.15, 0.2, 0.25, 0.3, 0.5, 0.75}。**α=0.25（75% v1 + 25% 温和增强）** 兼顾异色与真实场景，设为当前部署权重 `models/best.pt`。

`evaluate_aug.py` 完整并排结果（完整数值见 `models/soup_a025_eval.json` / `models/aug_eval_mild.json` / `models/aug_eval.json`）：

| 评估集合 | v1 `best_v1.pt` | 纯温和增强 | 当前融合 `best.pt` |
|---|---:|---:|---:|
| 强异色 val_color @512（mAP50 / mAP50-95） | 0.8097 / 0.6166 | 0.9804 / 0.7878 | **0.9268 / 0.7311** |
| 强异色 val_color @640（mAP50 / mAP50-95） | 0.8479 / 0.6260 | 0.9849 / 0.7937 | **0.9475 / 0.7355** |
| 温和异色 val_color_mild @512（mAP50-95） | 0.7303 | 0.7853 | **0.7788** |
| 原始 val @512（mAP50 / mAP50-95） | 0.9999 / 0.9254 | 0.9986 / 0.8341 | 0.9993 / 0.9068 |
| 原始 val @640（mAP50 / mAP50-95） | 0.9999 / 0.9295 | 0.9989 / 0.8428 | 0.9999 / 0.9086 |
| 外部真实 val @640（mAP50 / mAP50-95） | 0.7508 / 0.4839 | 0.7298 / 0.4343 | 0.7457 / 0.4807 |
| 外部真实 test @640（mAP50 / mAP50-95） | 0.7043 / 0.4597 | 0.7151 / 0.4099 | 0.7009 / 0.4520 |
| `real_test` 10 张检出（@512 / @640） | 34 / 36 | 27 / 32 | **33 / 37** |

**当前部署权重验证**（`python evaluate.py --weights models/best.pt --imgsz 512 --name cig_butt_yolo26n_soup_a025 --train-dir runs/finetune/cig_butt_yolo26n_ft_aug_mild --workers 0`，`models/model_info.json` 供 `/api/model` 与 WebUI 读取）：

| Precision | Recall | mAP@50 | mAP@75 | mAP@50-95 | 单图推理均值（val@512） |
|---:|---:|---:|---:|---:|---:|
| 99.41% | 100.00% | 99.93% | 99.93% | 90.68% | 4.59 ms |

| PR 曲线（原始 val） | 混淆矩阵（原始 val） |
|---|---|
| ![PR](docs/images/BoxPR_curve.png) | ![confusion matrix](docs/images/confusion_matrix.png) |

- 结论：异色烟头 mAP50 提升约 **+0.12**、mAP50-95 提升约 **+0.11**，召回由 0.749 升至 0.880；原始 val mAP50 与外部真实 val/test 相对 v1 基本持平，达到增强异色鲁棒性且不牺牲真实场景泛化的目标；
- 回退：`copy models\best_v1.pt models\best.pt` 回到异色增强前的 v1，`copy models\best_baseline.pt models\best.pt` 回到最初基线；切换后重启服务生效（`detector.py` 启动时按 `models/best.pt` 加载），并按对应命令重跑 `evaluate.py` 刷新 `models/model_info.json`。

### 6.7 全部模型差异总览（一眼看懂各版本）

所有模型均为 **YOLO26n 单类 `cig_butt`**（2.55M 参数，约 5.2 MB），网络结构完全一致、可直接互换；差异只在训练数据与增强配方。以下统一使用 **mAP@50-95** 横向比较，评估集合固定为：原始 val 200 张、强异色 `val_color` 200 张（确定性色相 + 框内改色）、温和异色 `val_color_mild` 200 张、外部真实 val 460 张 / test 194 张（TACO + Kaggle）、`real_test` 10 张真实街景图（无标注，仅统计 conf=0.25 检出框数）。

**① 模型演化谱系**（箭头标注训练起点与配方）

```mermaid
flowchart LR
    P["yolo26n.pt<br/>官方预训练"] --> B["best_baseline.pt<br/>原始 2000 张 · 35 轮 @512"]
    B --> V1["best_v1.pt<br/>+ 外部真实 1978 张 · 18 轮 @640"]
    B --> V2["best_finetune_v2.pt<br/>+ 外部真实 1978 张 · 40 轮逐轮联合挑选"]
    V1 --> AUG["best_finetune_aug_raw.pt<br/>+ 强颜色增强 50 轮 · 弃用"]
    V1 --> MILD["best_finetune_aug_mild.pt<br/>+ 温和增强 12 轮 · 5978 张"]
    V1 --> DEP["best.pt<br/>0.75×v1 + 0.25×温和增强 · 当前部署"]
    MILD --> DEP
```

**② 七个主要模型横向对比**（数值为 mAP@50-95；`—` 表示当时未在该集合上评估）

| 模型文件 | 训练配方 | 原始 val@512 | 强异色 val_color@512 | 外部真 val@640 | 外部 test@640 | real_test 检出@512 | 定位与结论 |
|---|---|---:|---:|---:|---:|---:|---|
| `best_baseline.pt` | 原始 2000 · 35 轮 | **0.9414** | — | 0.1907 | 0.1645 | 28 | 同分布最高，真实街景差；仅存档 |
| `best_v1.pt` | 基线 + 外部 1978 · 18 轮 | 0.9254 | 0.6166 | 0.4839 | 0.4597 | 34 | 真实泛化跃升（val mAP50 0.324→0.751），异色召回偏低 |
| `best_finetune_v2.pt` | 基线 + 外部 1978 · 40 轮联合挑选 | 0.8797 | — | **0.4956** | **0.4734** | — | 外部真实最高，但原始掉 4.6 点，未部署 |
| `best_finetune_aug_raw.pt` | v1 + 强增强 50 轮 | 0.8793 | **0.9008** | 0.2222 | 0.2228 | 26 | 异色近乎满分但真实泛化崩塌，**弃用** |
| `best_finetune_aug_mild.pt` | v1 + 温和增强 12 轮（5978 张） | 0.8341 | 0.7878 | 0.4343 | 0.4099 | 27 | 异色↑ 外部↓，仅作融合原料 |
| **`best.pt`（当前部署）** | **0.75×v1 + 0.25×温和增强** | 0.9068 | 0.7311 | 0.4807 | 0.4520 | **33** | ✅ 异色大幅提升、外部几乎无损 |
| `best_real_color.pt` | 当前 best.pt + 真实异色/漏检难例 556 张×3 · 8 轮 | 0.8344 | **0.7885** | 0.4589 | 0.4129 | 20 | 真实强异色桶召回 0.535→0.618，但原始与 real_test 掉得多，**未部署** |

**③ 当前部署相对 v1 的变化量（`best.pt` − `best_v1.pt`）**

| 维度 | v1 | 当前部署 | 变化 |
|---|---:|---:|---:|
| 强异色 val_color@512 mAP@50 | 0.8097 | **0.9268** | **+0.1171** |
| 强异色 val_color@512 mAP@50-95 | 0.6166 | **0.7311** | **+0.1145** |
| 强异色 val_color@512 Recall | 0.7486 | **0.8800** | **+0.1314**（少漏 13% 异色烟头） |
| 温和异色 val_color_mild@512 mAP@50-95 | 0.7303 | 0.7788 | +0.0485 |
| 原始 val@512 mAP@50 / mAP@50-95 | 0.9999 / 0.9254 | 0.9993 / 0.9068 | −0.0006 / −0.0186 |
| 外部真实 val / test @640 mAP@50-95 | 0.4839 / 0.4597 | 0.4807 / 0.4520 | −0.0032 / −0.0077（基本持平） |
| `real_test` 检出 @512 / @640 | 34 / 36 | 33 / 37 | 持平（10 张全部检出） |

**④ 融合比例 α 扫描**（`out = (1−α)·v1 + α·best_finetune_aug_mild.pt`；联合分 = `0.5×外部 val@640 + 0.25×原始@512 + 0.25×温和异色@512`）

| α | 原始 val@512 | 温和异色@512 | 强异色@512 | 外部 val@640 | 外部 test@640 | real_test 检出@512 | 联合分 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00（= v1） | **0.9254** | 0.7303 | 0.6166 | **0.4839** | **0.4597** | 34 | 0.6559 |
| 0.15 | 0.9171 | 0.7682 | 0.6841 | 0.4832 | 0.4581 | 33 | **0.6629** |
| 0.20 | 0.9107 | 0.7731 | 0.7125 | 0.4827 | 0.4507 | 33 | 0.6623 |
| **0.25（采用）** | 0.9068 | 0.7788 | 0.7311 | 0.4807 | 0.4520 | 33 | 0.6617 |
| 0.30 | 0.9042 | 0.7797 | 0.7402 | 0.4786 | 0.4486 | 33 | 0.6603 |
| 0.50 | 0.8693 | 0.7858 | 0.7771 | 0.4677 | 0.4371 | 31 | 0.6476 |
| 0.75 | 0.8471 | 0.7811 | 0.7808 | 0.4523 | 0.4223 | 30 | 0.6332 |
| 1.00（= 纯温和） | 0.8341 | 0.7853 | 0.7878 | 0.4343 | 0.4099 | 27 | 0.6220 |

> **为什么选 α=0.25 而不是联合分略高的 0.15**：α=0.15→0.25 联合分仅差 0.0012，外部 val 只降 0.0025、原始只降 0.0103，但强异色 mAP@50-95 从 0.6841 提到 **0.7311（+0.047）**；继续增大 α（≥0.5）则在异色收益趋于饱和的同时明显损害原始与外部真实场景。完整数值见 `models/soup_eval.json`、`models/soup_eval_fine.json`、`models/soup_a025_eval.json`。

**⑤ 真实异色难例增量微调（未部署，`best_real_color.pt`）**

- **诊断**：按标注框中心 70% 区域的异色像素占比 `odd_ratio`（S≥70 且 H 不在橙棕黄区间）把外部真实数据 2281 个标注框分桶，测当前 `best.pt` 的召回（IoU0.5 / conf0.25）：`<0.05` 常规色 3244 框 → **0.664**；`0.15~0.30` 179 框 → **0.469**；`≥0.30` 170 框 → **0.535**。真实偏色烟头比常规色低 13~19 个百分点。脚本：`select_real_color_samples.py`、`diagnose_real_color.py`、`compare_real_buckets.py`。
- **数据**：只从外部 **train** 中筛出偏色 148 张 + 漏检 461 张 = **556 张真实难例**（外部 val/test 保持干净用于评测），3 倍过采样后混入原 5978 张 = **7646 张**（`prepare_real_color_finetune.py` → `dataset_real_color/ft.yaml`）。
- **训练**：从 `best.pt` 起步，8 轮、imgsz 640、lr0 0.0003、save_period 2、close_mosaic 2（`runs/finetune/cig_butt_yolo26n_ft_realcolor/`），产出 `models/best_real_color.pt`；联合挑选结果 `models/real_color_epoch_scores.json`，完整评估 `models/real_color_eval.json`。

| 指标 | `best.pt` | `best_real_color.pt` | 变化 |
|---|---:|---:|---:|
| 真实数据强异色桶（odd≥0.30）召回 | 0.5353 | **0.6176** | **+0.0823** |
| 真实数据中异色桶（0.15~0.30）召回 | 0.4693 | 0.4581 | −0.0112 |
| 真实数据常规桶（<0.05）召回 | 0.6640 | 0.6658 | +0.0018 |
| 强异色 val_color@512 mAP50 / mAP50-95 / Recall | 0.9268 / 0.7311 / 0.880 | **0.9774 / 0.7885 / 0.950** | +0.0506 / **+0.0574** / +0.070 |
| 原始 val@512 mAP50-95 | 0.9068 | 0.8344 | **−0.0724** |
| 外部真实 val@640 mAP50 / mAP50-95 | 0.7457 / 0.4807 | 0.7819 / 0.4589 | +0.0362 / −0.0218 |
| 外部真实 test@640 mAP50 / mAP50-95 | 0.7009 / 0.4520 | 0.7026 / 0.4129 | +0.0017 / −0.0391 |
| `real_test` 检出 @512 / @640 | 33 / 37 | 20 / 29 | −13 / −8 |
| 联合分（0.5×外部val + 0.25×原始 + 0.25×强异色） | **0.6514** | 0.6436 | −0.0078 → **不替换** |

- **融合尝试**（`best.pt` × `best_real_color.pt`，α=0.2/0.35/0.5/0.65，`models/soup_rc_eval.json`）：α=0.2 时强异色@512 提到 0.7576（+0.027）、外部 val 0.4796 基本持平，但原始 val 降到 0.8818（−0.025）、real_test 检出 31、联合分 0.6544 仍低于当前 0.6618，故未采用。
- **结论**：真实异色样本方向有效（真实强异色桶召回 +8.2 点），但 556 张难例中含烟雾/背景大框等噪声且过采样 3 倍，拖低了原始精度与整体置信度。下一步如继续，应精选高质量难例（剔除烟雾/大框）、把过采样降为 1~2 倍，或补真实异色现场照片。

---

## 七、Flask JSON API

启动：`python app.py --mode api` 或随 `all` 模式一起启动，地址 `http://127.0.0.1:5000`。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 接口索引与快速示例 |
| GET | `/health` | 健康检查；模型未就绪返回 503 |
| GET | `/api/model` | 模型信息与验证指标 |
| GET | `/api/example` | 当前地址下的 curl / Python 调用示例 |
| POST | `/api/detect` | multipart 上传字段 `image` 或 `file`，可带 `conf`、`iou`、`imgsz`、`save`、`return_image` |
| POST | `/api/detect/base64` | JSON 传入 `image`（纯 base64 或 data URL） |
| POST | `/api/detect/batch` | 多图批量，字段 `images`（≤20 张）；单张失败不影响其他图片 |
| POST | `/api/camera/start` | 启动摄像头/视频流实时监控（JSON：`source`、`conf`、`iou`、`imgsz`、`alarm_frames`、`cooldown`、`loop`） |
| POST | `/api/camera/stop` | 停止监控并释放摄像头/视频源 |
| GET | `/api/camera/status` | 监控状态：state、running、connected、fps、已处理帧、累计检出、报警次数、最近事件 |
| GET | `/api/camera/stream` | MJPEG 实时流（`multipart/x-mixed-replace`，带检测框与 `LIVE/ALARM` 状态条） |
| GET | `/api/camera/frame` | 最新一帧带框 JPEG（未出帧时返回占位图；未启动返回 409） |
| GET | `/api/camera/events` | 最近报警事件列表（`limit` 默认 20，含抓拍图 `snapshot_url`；含服务端监控报警与浏览器端上报的 `client_browser` 报警） |
| POST | `/api/camera/client-alarm` | 浏览器端（各设备自己的摄像头）报警上报：JSON `image`（带框抓拍 data URL/base64）、`count`、`max_confidence`、`alarm_frames`、`cooldown`、`conf`、`imgsz`、`infer_ms`、`client`；保存抓拍、写事件并触发通知，同一来源冷却期内返回 `skipped=true` |
| GET | `/api/notify/status` | 报警通知渠道是否就绪、冷却参数、统计与最近发送记录（不含任何密码/密钥） |
| POST | `/api/notify/test` | 发送测试通知验证渠道；可传 `{"channels": ["email"]}` 或 `["sms"]`，不传则测所有就绪渠道 |
| GET | `/outputs/<filename>` | 访问 `save=1` 时保存的带框图片，以及 `camera_events/` 报警抓拍 |

### 7.1 curl 调用

```bash
curl -X POST "http://127.0.0.1:5000/api/detect" \
  -F "image=@assets/samples/sample_01_lawn.jpg" \
  -F "conf=0.25" \
  -F "return_image=1" \
  -F "save=0"
```

### 7.2 返回 JSON 示例（字段已按真实响应整理，数值仅作示意）

```json
{
  "success": true,
  "filename": "sample_01_lawn.jpg",
  "image_size": { "width": 512, "height": 512 },
  "model": { "name": "YOLO26n", "weights": "best.pt", "device": "cuda:0", "imgsz": 512 },
  "thresholds": { "conf": 0.25, "iou": 0.45 },
  "detected": true,
  "alert": "发现烟头，请及时清理并核查吸烟行为",
  "count": 2,
  "class_counts": { "cig_butt": 2 },
  "max_confidence": 0.87,
  "inference_ms": 15.8,
  "speed_ms": { "preprocess": 2.1, "inference": 12.5, "postprocess": 0.4 },
  "detections": [
    {
      "id": 1,
      "class_id": 0,
      "class_name": "cig_butt",
      "class_name_cn": "烟头",
      "confidence": 0.87,
      "bbox_xyxy": [171.1, 409.4, 225.2, 453.4],
      "bbox_xywh_norm": [0.387027, 0.842587, 0.105585, 0.085916],
      "bbox_wh_px": [54.1, 44.0],
      "area_ratio": 0.009071
    }
  ],
  "annotated_url": null,
  "annotated_image": "data:image/jpeg;base64,/9j/4AAQ...",
  "request_id": "8f2c1a7b9d10",
  "timestamp": "2026-12-24T20:30:00+08:00",
  "total_ms": 35.2
}
```

### 7.3 错误响应

```json
{
  "success": false,
  "error": { "code": "INVALID_PARAMETER", "message": "conf 与 iou 必须满足 0 < 值 <= 1" },
  "request_id": "…",
  "timestamp": "…"
}
```

常见错误码：`MISSING_FILE`、`INVALID_PARAMETER`、`INVALID_IMAGE`、`MODEL_NOT_READY`、`CAMERA_INVALID_SOURCE`、`CAMERA_NOT_RUNNING`、`NOT_FOUND`、`METHOD_NOT_ALLOWED`、`PAYLOAD_TOO_LARGE`、`INTERNAL_ERROR`。

### 7.4 摄像头实时监控 API

```bash
# 启动：source 支持 0/1（本机摄像头）、rtsp://...、或本地视频路径；imgsz 可选 320~1280（默认 640）
curl -X POST "http://127.0.0.1:5000/api/camera/start" \
  -H "Content-Type: application/json" \
  -d '{"source": "0", "conf": 0.25, "imgsz": 640, "alarm_frames": 3, "cooldown": 10}'

# 查看状态（帧率、已处理帧、累计检出烟头、报警次数）
curl "http://127.0.0.1:5000/api/camera/status"

# 实时画面：浏览器打开即可看到 MJPEG 流，也可在网页里 <img src="http://127.0.0.1:5000/api/camera/stream">
curl "http://127.0.0.1:5000/api/camera/stream" -o live.mjpeg

# 最近报警事件（含抓拍图链接）
curl "http://127.0.0.1:5000/api/camera/events?limit=5"

# 停止监控
curl -X POST "http://127.0.0.1:5000/api/camera/stop"
```

**浏览器端摄像头报警上报（`/api/camera/client-alarm`）**：WebUI「我的摄像头」面板在浏览器端连续多帧检出烟头后，把带框抓拍图 POST 到该接口，服务端按客户端 IP 归属来源（`source = 浏览器摄像头 · <IP>`，`source_type = client_browser`），保存到 `outputs/camera_events/`、写入 `events.jsonl` 并进入事件队列（WebUI 事件表与 `/api/camera/events` 可见），随后按 `cooldown` 去抖推送邮件 / 短信。`client_alarm_count` 在 `/api/camera/status` 与 `/api/camera/events` 中单独计数，与视频源报警 `alarm_count` 互不混淆。

```bash
# 模拟浏览器端上报一次报警（image 可为纯 base64 或 data:image/jpeg;base64,...）
curl -X POST "http://127.0.0.1:5000/api/camera/client-alarm" \
  -H "Content-Type: application/json" \
  -d '{"image":"data:image/jpeg;base64,...","count":2,"max_confidence":0.87,"alarm_frames":3,"cooldown":30,"conf":0.25,"imgsz":640,"client":"Windows · Edge"}'
```

参数校验：`count` 0–1000、`alarm_frames` 1–60、`max_confidence` 0–1（>0）、`cooldown` 0–3600 秒、`conf` 0–1、`imgsz` 320–1280、`infer_ms` 0–60000；缺 `image` 返回 `MISSING_IMAGE`，非有效图片返回 `INVALID_IMAGE`（且不占用冷却名额），其余越界返回 `INVALID_PARAMETER`。

报警规则：连续 `alarm_frames` 帧（默认 3，范围 1–60）检出烟头即触发报警；同一轮报警受 `cooldown` 秒（默认 10）去抖，避免刷屏。每次报警保存 `outputs/camera_events/alarm_YYYYMMDD_HHMMSS_mmm.jpg` 并追加一行 `events.jsonl`。RTSP 密码在状态与事件中自动脱敏为 `***`；网络流断线后每 2 秒自动重连，本机摄像头默认使用 DirectShow。

**推理尺寸与回放节流**：

- `imgsz`（默认 640，可选 `320/416/512/640/800/960/1280`；不在列表内返回 400 `INVALID_PARAMETER`）——640 相比 512 对草地/沥青/砖地等小目标明显更稳，单帧推理约 20–40 ms，仍能满足实时；对远处极小的烟头可再调到 800。状态接口 `GET /api/camera/status` 会回显当前 `imgsz`。
- 本地视频源按文件自身帧率回放（`CAP_PROP_FPS`，上限 120），用 `next_tick += 1/fps` 精确节流，避免一次性把视频抽干导致“十几帧瞬间跑完、报警判定失真”；实时摄像头/RTSP 不节流，来一帧处理一帧。
- 相关参数也可通过环境变量设置：`CAMERA_SOURCE`、`CAMERA_CONF`、`CAMERA_IMGSZ`、`CAMERA_ALARM_FRAMES`、`CAMERA_ALARM_COOLDOWN`、`CAMERA_RECONNECT_DELAY`、`CAMERA_JPEG_QUALITY`。

更多调用方式（base64、批量、Python requests）见 WebUI 的“模型与 API”页和 `GET /api/example`。

### 7.5 报警通知配置（邮件 / 短信）

摄像头触发报警后（沿用 `alarm_frames` + `cooldown` 判定），`camera.py` 会调用 `notify.notify_alarm(event)` **异步**推送通知，不阻塞取帧和检测：

- **邮件**：标准 SMTP（SSL / STARTTLS / 明文），HTML 正文 + 报警抓拍图作为附件；
- **短信**：三种服务商可选：`aliyun`（阿里云短信 `SendSms`，HMAC-SHA1 RPC 签名）、`twilio`（Messages API）、`webhook`（通用 HTTP POST：`{"text": "...", "to": [...], "event": {...}}`，可接任意短信网关 / 企业微信 / 钉钉 / 自建服务）。

配置文件：项目根目录 `notify_config.json`（已放好带说明的默认模板，直接改即可；`notify_config.example.json` 为同内容备份模板）。修改后**重启服务**生效；也可用环境变量覆盖：

| 配置项（JSON） | 环境变量 | 说明 |
|---|---|---|
| `enabled` | `NOTIFY_ENABLED` | 通知总开关，默认 `true`（渠道未启用时不会发送） |
| `dry_run` | `NOTIFY_DRY_RUN` | 演练模式：不发真实请求，只写预览文件到 `outputs/notifications/preview/` |
| `cooldown` | `NOTIFY_COOLDOWN` | 两条通知最短间隔（秒），默认 60，避免短信/邮件轰炸 |
| `min_count` | `NOTIFY_MIN_COUNT` | 画面检出烟头数 ≥ 该值才通知，默认 1 |
| `email.enabled` | `NOTIFY_EMAIL_ENABLED` | 是否启用邮件 |
| `email.smtp_host` / `smtp_port` / `security` | `SMTP_HOST` / `SMTP_PORT` / `SMTP_SECURITY` | 如 `smtp.qq.com:465 + ssl`、`smtp.163.com:465 + ssl`、`smtp.gmail.com:587 + starttls` |
| `email.username` / `password` | `SMTP_USER` / `SMTP_PASSWORD` | 邮箱账号与 **SMTP 授权码**（不是登录密码） |
| `email.from` / `to` | `SMTP_FROM` / `MAIL_TO` | 发件人、收件人列表（`MAIL_TO` 逗号分隔） |
| `sms.enabled` / `provider` / `to` | `NOTIFY_SMS_ENABLED` / `SMS_PROVIDER` / `SMS_TO` | 短信开关、服务商 `aliyun` / `twilio` / `webhook`、接收手机号列表 |
| `sms.aliyun.*` | `SMS_ACCESS_KEY_ID` / `SMS_ACCESS_KEY_SECRET` / `SMS_SIGN_NAME` / `SMS_TEMPLATE_CODE` / `SMS_TEMPLATE_PARAM` | 阿里云 AccessKey、已审核签名与模板；模板变量默认 `{"count": "{count}"}`，可用 `{count}` `{source}` `{confidence}` `{time}` `{frames}` `{event_id}` |
| `sms.twilio.*` | `TWILIO_ACCOUNT_SID` / `TWILIO_AUTH_TOKEN` / `TWILIO_FROM` | Twilio 账号与发送号码 |
| `sms.webhook.*` | `SMS_WEBHOOK_URL` / `SMS_WEBHOOK_TOKEN` | 通用网关 URL 与可选 Bearer Token |

示例：QQ 邮箱发邮件，短信先关着（只需要哪个开哪个）：

```json
{
  "enabled": true, "dry_run": false, "cooldown": 60, "min_count": 1,
  "email": {
    "enabled": true, "smtp_host": "smtp.qq.com", "smtp_port": 465, "security": "ssl",
    "username": "123456@qq.com", "password": "你的SMTP授权码",
    "from": "123456@qq.com", "to": ["receiver@example.com"], "subject_prefix": "[烟头检测报警]"
  },
  "sms": { "enabled": false, "provider": "aliyun", "to": [], "aliyun": {}, "twilio": {}, "webhook": {} }
}
```

**验证渠道是否可用**（三种方式等价）：

1. WebUI「摄像头监控」Tab 下方的「报警通知」面板：显示两个渠道状态（已就绪 / 配置不完整缺什么 / 未配置 / 演练模式），点「发送测试通知」立即发一条并显示结果；
2. `curl -X POST http://127.0.0.1:5000/api/notify/test`（可传 `{"channels": ["email"]}` 只测邮件）；
3. `curl http://127.0.0.1:5000/api/notify/status` 查看渠道状态、冷却参数、最近发送记录与统计。

**演练模式**：把 `"dry_run": true`（或 `NOTIFY_DRY_RUN=1`）后无需真实账号即可走完整链路：邮件生成 `.eml` 预览、短信/Webhook 生成 `.json` 预览，保存在 `outputs/notifications/preview/`，`/api/notify/status` 与 WebUI 面板记录为“演练预览”。

**留痕与排错**：每次发送/失败都追加到 `outputs/notifications/history.jsonl`（渠道、目标、状态、错误详情、事件编号），接口 `recent` 返回最近 10 条；邮件授权码错误、阿里云模板未审核、Twilio 未实名等都会记下 `failed` 原因，不影响摄像头继续运行和抓拍。

**注意**：

- 通知发送在独立后台线程执行（默认超时 10 秒），SMTP 或短信接口慢/失败都不会卡住实时画面；
- 每条通知只发给「已启用且配置完整」的渠道，未配置的渠道自动跳过并在面板提示；
- 通知冷却 `cooldown` 与摄像头报警冷却 `CAMERA_ALARM_COOLDOWN` 是两套独立节流：前者决定“多久发一次通知”，后者决定“多久抓拍一次报警”。

---

## 八、Gradio WebUI

| 页面 | 功能 |
|---|---|
| 单图检测 | 上传/拖拽/粘贴图片；调整 conf（0.05–0.95）与 iou；6 张 real_test 真实样例一键加载；输出红/绿预警卡、5 项元信息、带框结果图、检测明细表、完整 JSON；图片加载、滑杆松手、按钮点击自动触发检测 |
| 批量检测 | 多选图片（界面最多 24 张）；输出汇总卡片、4 列带框预览画廊、逐图汇总表、可下载的 `batch_report_*.json` |
| 摄像头监控 | 顶部「我的摄像头」面板：**每台电脑 / 手机用访问者自己的摄像头**（浏览器 `getUserMedia` 采集，逐帧送 `/api/detect`，连续多帧报警并上报 `/api/camera/client-alarm`；可调 conf / imgsz / 连续帧数 / 冷却 / 间隔；另有「手机拍照检测」兜底）；下方「服务端视频源监控」接入本机摄像头（0、1…）、RTSP/HTTP 网络流或本地视频；「载入演示视频」一键填入 `assets/camera_demo.mp4`；可调置信度阈值与推理尺寸 `imgsz`（512/640/800，默认 640）；实时画面叠加检测框和 FPS/LIVE/ALARM 状态条；连续多帧检出触发红色报警卡并自动抓拍；右侧显示报警事件表（含浏览器端上报事件）与最近抓拍画廊；左侧「报警通知」面板显示邮件/短信渠道状态与最近发送结果，可点「发送测试通知」验证渠道；0.25 秒轮询仅在画面/状态/通知变化时推送更新 |
| 模型与 API | 指标卡（mAP@50、mAP@50-95、Precision、Recall、mAP@75、单图推理）、分类别指标、训练配置、训练曲线、PR 曲线、混淆矩阵、real_test 总览、Flask 接口文档与调用示例（含摄像头接口） |

WebUI 截图与真实场景预测图见 `docs/images/`（摄像头页见 `docs/images/webui_camera.png`）。界面采用本地字体与内联 CSS，不依赖外网资源。

---

## 九、测试与验证记录

### 9.1 接口自动化测试

```text
python -m unittest tests.test_api -v
Ran 11 tests in ...s
OK
```

覆盖：接口索引、健康检查、模型信息、multipart 检测（字段/坐标范围/耗时/Base64 图）、保存并访问带框图、base64 检测、批量检测、全黑图零目标、非法 conf/iou、坏文件/缺文件、404/405。

### 9.2 端到端验证

- `GET /health` 返回 200，`device=cuda:0`，`weights_exists=true`；
- `/api/detect` 对真实样例返回 200，字段齐全、`annotated_image` 为合法 JPEG data URL；
- `save=1` 时 `annotated_url` 可直接下载；
- 批量 3 张样例返回每张数量与总数；
- 6 类异常请求均返回对应 4xx JSON；
- Playwright + Edge 无头浏览器：点击样例后页面显示红色告警卡与结果图；批量上传 3 张后出现汇总卡片、画廊与下载按钮；模型页所有图表正常加载。测试脚本：`tests/webui_smoke.py`，截图：`docs/images/webui_home.png`、`webui_single.png`、`webui_batch.png`、`webui_model.png`。

### 9.3 摄像头实时监控验证

- **自动化测试**：`python -m unittest tests.test_camera -v` → **9 个用例全部通过**：视频源解析（0/webcam/RTSP/本地视频/非法输入）、占位图生成、非法参数拒绝（含 `imgsz=999` 返回 400）、本地视频源实时检测与连续帧报警（含冷却去抖与抓拍落盘）、报警事件触发通知钩子 `notify.notify_alarm`、摄像头 API 路由（启动/状态/最新帧/事件/抓拍下载/停止/未启动返回 409）。
- **真实本机摄像头**：`source=0` 在 Windows DirectShow 下成功打开并持续取帧（640×480，带框 JPEG 正常生成，MJPEG 流正常输出），但测试机当前画面平均亮度仅 15/16（接近纯黑，疑似镜头遮挡/隐私滑块关闭），因此未检出烟头；这属于硬件画面问题，管线本身正常。
- **演示视频联调（重制后）**：`assets/camera_demo.mp4`（960×540@12fps、156 帧、6 场景推近）在 `imgsz=640`、`conf=0.25` 下实测：按源帧率节流后帧率 **11.3–12.1 FPS**（与视频 12fps 吻合），每次演示帧均检出烟头，单帧推理 27–54 ms，连续 3 帧命中触发报警，`alarm_active=true`，报警抓拍自动落盘 `outputs/camera_events/alarm_*.jpg` 并出现在 WebUI 事件表与画廊；`/api/camera/stream` 输出合法 `multipart/x-mixed-replace` 帧（JPEG SOI 校验通过），`/api/camera/status` 回显 `imgsz=640`。
- **浏览器冒烟**：`python tests/webui_camera_smoke.py`（Playwright + Edge 无头）→ 载入演示视频 → 开始监控 → 红色报警卡“检测到烟头 · 正在报警”（画面 2 个烟头，连续 8 帧命中/阈值 3 帧）、实时带框画面、报警事件表与抓拍画廊全部出现 → 停止监控恢复“监控已停止”，控制台无 error。截图：`docs/images/webui_camera.png`。
- **「我的摄像头」面板（每台设备各自用自己摄像头）**：`python -m unittest tests.test_client_camera -v` → **9 个用例全部通过**（client-alarm 正常记录并保存抓拍/触发通知、同来源冷却 `skipped=true`、不同 IP 互不阻塞、参数与图片校验、无效图片不占冷却、面板 HTML/JS 标记与接口地址）；`python tests/webui_client_camera_smoke.py`（Edge 虚拟摄像头播放样例图合成 Y4M）→ 点「开启我的摄像头」后徽标“运行中 · 1280×720”，11 帧 / 4.8 FPS 时检出 2 个、置信度 87.6%、连续帧报警 1 次，服务端 `/api/camera/events` 收到 `source_type=client_browser`、`source=浏览器摄像头 · 127.0.0.1`、抓拍 JPEG 可访问、`client_alarm_count=1`；点「停止」恢复“已停止”，控制台无 error。截图：`docs/images/webui_client_camera.png`。

### 9.4 外部数据微调验证记录

- **数据构建**：`python prepare_finetune_data.py` → TACO 227 / eyadamin 1440 / lorinc 311（train 共 1978 图 2936 框）、val 460 图 546 框、test 194 图 111 框；dHash 剔除与原始数据重复 2 张、外部互重 299 张；原始 `dataset/` 未改动；
- **训练**：`python finetune.py --epochs 18 --batch 8 --imgsz 640 --workers 0`（`workers=0` 规避本机内存紧张时 DataLoader 子进程被杀）→ 18 轮完成，最佳第 18 轮（原始 val mAP@50 0.9999 / mAP@50-95 0.9302），权重 `models/best_v1.pt`；
- **对比评估**：`python evaluate_finetune.py` → 见 6.4 表格（外部 val mAP@50 0.3242 → 0.7508，外部 test 0.3047 → 0.7043，原始 val 94.14% → 92.54%）；结果写入 `models/finetune_eval.json`；
- **部署切换**：`models/best.pt` 已替换为微调权重（基线备份 `models/best_baseline.pt`），`evaluate.py` 按微调训练目录重跑（原始 val@512：P 99.34% / R 100% / mAP@50 99.99% / mAP@50-95 92.54%）刷新 `models/model_info.json` 与 `docs/images/`；`predict_demo.py` real_test 检出 28 → **34 个**（基线总览存档 `docs/images/baseline/`）；
- **回归**：`python -m unittest tests.test_api tests.test_camera` → **19 个用例全部通过**；`python tests/webui_smoke.py`、`python tests/webui_camera_smoke.py` 通过并更新截图；`/api/model` 返回 P 0.9934 / R 1.0 / mAP@50 0.9999 / mAP@50-95 0.9254、`weights_file=best.pt`、`train_config.epochs=18`、`dataset.train_images=3978`。

### 9.5 报警通知（邮件/短信）验证记录

- **自动化测试**：`python -m unittest tests.test_notify -v` → **14 个用例全部通过**：配置加载与环境变量覆盖、默认渠道关闭不外发、短信/邮件文案、邮件 HTML + 抓拍附件构造、SMTP SSL/STARTTLS 发送与失败留痕（伪 SMTP 客户端）、阿里云短信 RPC 签名与请求参数及业务错误、Twilio 逐号码发送、Webhook 本地 HTTP 接收校验（Bearer Token + JSON 体）、演练模式预览文件、异步队列/冷却节流/最小检出数/总开关、`/api/notify/status` 与 `/api/notify/test` 正常与错误分支。
- **全量回归**：`python -m unittest tests.test_notify tests.test_api tests.test_camera` → **34 个用例全部通过**。
- **浏览器演练实测**（备用端口 7861/5001，`NOTIFY_DRY_RUN=1` + 邮件/Webhook 演练渠道）：切到「摄像头监控」→ 通知面板显示「已启用 · 演练模式」及两个渠道状态 → 点「发送测试通知」提示“演练模式：已生成预览文件（邮件 演练预览 / 短信 演练预览）”（提示保留 10 秒不被轮询覆盖）→ 载入演示视频开始监控 → 报警触发后 `outputs/notifications/preview/` 生成 `.eml` 与 `.json` 预览、`history.jsonl` 记录 `simulated`、面板“最近通知”实时刷新为“短信 演练预览 …” → 停止监控正常，浏览器控制台无 error。
- **说明**：真实 SMTP 授权码、阿里云签名/模板与 Twilio 账号需在 `notify_config.json` 中填写后重启服务，再用 WebUI「发送测试通知」或 `POST /api/notify/test` 实测；未填写的渠道保持关闭，不会影响报警抓拍与监控。

---

## 十、业务流程与各代码作用（摘要）

完整版见 **[`docs/业务流程与代码说明.md`](docs/业务流程与代码说明.md)**。

### 10.1 业务主流程

```text
现场拍照/监控抽帧
   ↓
prepare_dataset.py：COCO 标注检查 → YOLO 标签 → 训练/验证/测试划分
   ↓
train.py：YOLO26n 迁移学习 → best.pt（早停、余弦学习率、AMP）
   ↓
prepare_finetune_data.py：外部公开真实数据 dHash 去重 → dataset_external/
finetune.py：在 best.pt 上微调 → best_v1.pt → 对比评估 → 切换部署
   ↓
evaluate.py / predict_demo.py：验证集指标 + real_test 定性总览
   ↓
detector.py：图片校验 → YOLO26 推理 → 结构化 JSON → 画红框
   ↓
api.py（给系统调用）        webui.py（给巡查人员看）        camera.py（接摄像头/RTSP/视频）
   ↓                            ↓                              ↓
count>0 红色预警 / count=0 绿色放行 → 工单处置 / 归档 → 误检漏检补标回流
```

摄像头实时链路：`camera.py` 后台线程取帧 → `detector.detect()` → 画框 → 最新 JPEG（WebUI 轮询 / `/api/camera/stream` MJPEG）→ 连续 N 帧命中触发报警 → 抓拍与 `events.jsonl` 落盘 → `notify.py` 异步推送邮件/短信（SMTP / 阿里云 / Twilio / Webhook，冷却 + 记录）→ `api.py` / `webui.py` 展示与对外接口。

### 10.2 每个代码文件做什么

| 文件 | 作用（一句话） | 关键点 |
|---|---|---|
| `config.py` | 全局配置中心 | 路径、默认阈值、端口、颜色，可用环境变量覆盖 |
| `prepare_dataset.py` | 数据格式转换与体检 | COCO bbox → YOLO 归一化中心框，生成 yaml/统计/检查图/样例 |
| `train.py` | 训练入口 | 注入原 YOLO26 仓库路径，加载 `yolo26n.pt`，训练并导出 `models/best.pt`，支持断点续训 |
| `evaluate.py` | 验证与指标生成 | `model.val()` 输出 P/R/mAP，写 `model_info.json`，复制曲线/混淆矩阵；支持 `--weights/--name/--train-dir/--imgsz/--workers` 评估微调权重 |
| `predict_demo.py` | 真实场景定性推理 | 用部署引擎跑 `real_test`，生成 5×2 总览图和结果 JSON |
| `prepare_finetune_data.py` | 外部真实数据清洗与入库 | TACO / Kaggle eyadamin / Kaggle lorinc 三源解析；dHash 汉明距离去重防泄漏；COCO bbox、多边形→AABB、大图 3×2 切块与难负例；产出 `dataset_external/`、`dataset/finetune.yaml` |
| `finetune.py` | 外部数据微调入口 | 以 `models/best.pt` 为起点，原始 train + 外部 train 联合训练、原始 val 验证，余弦学习率、小学习率微调，导出 `models/best_v1.pt` |
| `evaluate_finetune.py` | 微调对比评估 | 同一套 `model.val()` 口径对比基线与微调权重：原始 val@512/640、外部 val@640、外部 test@640 及分来源子集，写 `models/finetune_eval.json` |
| `make_demo_video.py` | 重制摄像头演示视频 | 取 `real_test` 6 张真实照片，模糊背景 + 居中清晰方图 + 1.0→1.08 推近，12fps 合成 13 秒 960×540 循环视频 |
| `detector.py` | 推理核心（两端共用） | 单例加载、线程锁串行推理、EXIF/RGB 处理、统一输出结构、中文标签画框、base64 |
| `camera.py` | 摄像头/视频流实时监控 | 三类视频源解析与打开（本机/RTSP/视频文件）、后台取帧线程、报警判定与冷却去抖、抓拍与 JSONL 日志、报警后调用 `notify.notify_alarm()`、MJPEG 生成、断线重连、CLI 预览 |
| `notify.py` | 报警通知（邮件/短信） | 读取 `notify_config.json` + 环境变量；SMTP 邮件（HTML 正文 + 抓拍附件）、阿里云/Twilio/Webhook 短信、演练模式预览、异步队列与节流、发送历史、`get_notifier()/notify_alarm()/send_test_notification()` |
| `api.py` | Flask JSON 服务 | 检测/批量/base64/健康检查/模型信息路由，摄像头启动/停止/状态/流/帧/事件路由，通知状态与测试路由，统一错误结构，Waitress 托管 |
| `webui.py` | Gradio WebUI | 四个标签页、事件绑定、结果 HTML 卡片、摄像头轮询与报警展示、通知渠道面板与测试通知按钮、指标渲染、自定义 CSS |
| `app.py` | 启动器 | all/api/webui 模式、端口检查、后台线程启动 Flask、异常退出清理 |
| `start_*.bat` | Windows 启动脚本 | 定位项目 Python 环境并启动对应模式 |
| `tests/test_api.py` | 接口单测 | 11 个用例覆盖正常与异常分支 |
| `tests/test_camera.py` | 摄像头模块单测 | 9 个用例：视频源解析、占位图、非法参数、视频源检测/报警/去抖、报警通知钩子、摄像头 API 路由与 409 |
| `tests/test_notify.py` | 报警通知单测 | 14 个用例：配置与环境变量、邮件/短信发送与失败、阿里云签名、Webhook/Twilio、演练模式、队列节流、通知接口 |
| `tests/webui_smoke.py` | 浏览器冒烟测试 | Playwright + Edge 验证单图、批量、模型页并截图 |
| `tests/webui_camera_smoke.py` | 摄像头页浏览器测试 | 载入演示视频 → 开始监控 → 报警卡/画面/事件/抓拍 → 停止监控，生成 `webui_camera.png` |

### 10.3 一次 WebUI 单图检测发生了什么

1. 上传/点样例 → Gradio 触发 `webui.py: run_single()`；
2. `run_single()` 调用 `detector.py: get_detector().detect_and_annotate()`；
3. `detector.py` 读图、校验阈值、加锁调用 YOLO26、按置信度排序生成 `detections[]`、`annotate_image()` 画红框和“烟头 0.97”标签；
4. 结果返回 `webui.py`：`result_summary()` 生成预警卡 HTML，`_single_df()` 生成明细表，`_public_result()` 去掉大字段后给 JSON 面板；
5. Gradio 更新右侧结果图、预警卡、表格与 JSON；点击“开始检测”与 Flask `/api/detect` 走的是同一个检测函数。

### 10.4 摄像头监控一次报警发生了什么

1. 在「摄像头监控」Tab 填视频源（`0` = 本机摄像头、`rtsp://…` 或本地视频路径）、置信度阈值与推理尺寸 `imgsz` 并点击「开始监控」→ `camera.py: start_camera()` 校验视频源与参数（非法直接返回错误卡），重置统计并启动 `camera-monitor` 后台线程；
2. 线程循环 `cv2.VideoCapture.read()` 取帧：本机摄像头优先 DirectShow 并设 `buffersize=1`；网络流设置打开/读取超时 5 秒；视频文件可循环回放，并按文件 `CAP_PROP_FPS` 用 `next_tick += 1/fps` 精确节流，使演示/录像按原速回放；
3. 每帧把 BGR 转 PIL 调用 `detector.detect(..., imgsz=640)`（统一复用 `detector.py` 的阈值校验、模型推理与结果结构），`annotate_image()` 画框，再加底部 `CAM 0 / LIVE 或 ALARM / FPS` 状态条并编码 JPEG 保存为最新画面；
4. 报警判定：连续 `alarm_frames` 帧 `count > 0` 且距上次报警 ≥ `cooldown` 秒时触发；把当前带框画面写入 `outputs/camera_events/alarm_*.jpg`，追加 `events.jsonl` 与内存事件队列（最多 50 条）；
5. 报警通知：事件落盘后调用 `notify.notify_alarm(event)`，先做节流判断（总开关、`min_count`、通知 `cooldown`、渠道是否就绪），满足则把事件放入后台队列，由 `notify-worker` 线程发送邮件（SMTP + 抓拍附件）和/或短信（阿里云 / Twilio / Webhook），结果写入 `outputs/notifications/history.jsonl` 与内存最近 50 条；该步骤完全异步，发送失败不影响报警与抓拍；
6. 对外输出两路：Flask `GET /api/camera/stream` 生成 MJPEG 流（约 15fps，浏览器可直接打开），WebUI 通过 `gr.Timer(0.25)` 调用 `camera_poll_ui()` 拉取最新帧与通知面板（仅在帧序号/状态/事件/通知变化时更新组件）；
7. 断流或网络异常：摄像头进入 `reconnecting`，每 2 秒重连一次；停止监控或退出程序时释放 `VideoCapture`；RTSP 密码在状态和事件日志中脱敏为 `***`。

---

## 十一、常见问题

**Q1：为什么训练用 E 盘的 YOLO26 代码，部署却不需要？**  
训练要求在原代码基础上完成，`train.py` 通过 `sys.path.insert(0, YOLO26_REPO)` 直接使用 `04_yolo26-master`；部署时 pip 安装的 `ultralytics>=8.4.200` 原生支持 YOLO26 且权重格式兼容，项目可脱离 E 盘运行。

**Q2：`real_test` 为什么不给 mAP？**  
该子集没有标注文件。只有图片时只能人工看带框结果，定量指标全部来自有标注的 val 200 张。

**Q3：低配电脑能跑吗？**  
推理可以在 CPU 上跑（`detector.py` 自动回退 `cpu`），只是速度变慢；训练建议 6GB 以上显存 GPU，内存紧张时把 `--workers` 设为 0 或 1、`--batch` 设为 4。

**Q4：如何调阈值？**  
WebUI 滑块或 API 的 `conf`/`iou`；默认 0.25/0.45。追求少误报调高 conf（如 0.4），怀疑漏检调低（如 0.1）复检。YOLO26 端到端输出默认不走 NMS，`iou` 主要用于兼容对照。

**Q5：想用 YOLOv5 对照怎么办？**  
原 `03_yolov5-master` 代码保持未改动；本项目选择 YOLO26 并在其基础上实现训练与部署。若要对照，可按同样数据 yaml 在 v5 目录训练后替换 `models/best.pt`，但需同步调整 `detector.py` 的推理兼容性。

**Q6：摄像头怎么接？本机摄像头打开但画面是黑的怎么办？**  
每台电脑 / 手机想用**自己的摄像头**：WebUI「摄像头监控」Tab 顶部「我的摄像头」→「开启我的摄像头」即可（浏览器采集，服务器只做检测，见 4.4 路线 A）。若要让**服务器**去接摄像头：下方「服务端视频源监控」视频源填 `0`（或 `1`、`2`…）即可用本机摄像头；网络摄像头填厂商 RTSP 地址（海康常见 `rtsp://用户名:密码@IP:554/Streaming/Channels/101`，大华 `rtsp://用户名:密码@IP:554/cam/realmonitor?channel=1&subtype=0`），视频文件直接填路径；无摄像头时点「载入演示视频」使用 `assets/camera_demo.mp4`。若本机摄像头能打开但帧全黑（亮度均值接近 15/16），通常是镜头被物理遮挡、笔记本隐私滑块关闭或 Windows 相机隐私权限未允许桌面应用访问，打开遮挡/权限后重试即可，也可用 RTSP 或视频文件验证检测与报警链路。

**Q7：实时画面在 WebUI 里只有约 4fps，正常吗？**  
正常。WebUI 为兼容 `webui` 单独启动模式，采用 0.25 秒轮询预览；后台处理速度取决于视频源：本机摄像头/RTSP 来一帧处理一帧（`imgsz=640` 时每帧约 20–40 ms + 画框编码，约 15–20 FPS），本地视频文件则按自身帧率回放（演示视频 12fps 即约 12 FPS），报警判定和抓拍不受影响。需要 15fps 流畅画面或对接第三方大屏时，使用 `all`/`api` 模式并访问 `http://127.0.0.1:5000/api/camera/stream`（MJPEG 流），可直接放进 `<img>` 或 VLC/浏览器。

**Q8：几套模型权重怎么切换？现在用的是哪个？**  
当前 `models/best.pt` 是 **v1 + 温和异色增强的融合权重**；各存档权重结构一致、单类别 `cig_butt`，可直接互换并重启服务生效（`detector.py` 启动时按 `models/best.pt` 加载）：
- 回到 v1（异色增强前）：`copy models\best_v1.pt models\best.pt`，重跑 `python evaluate.py --weights models/best.pt --name cig_butt_yolo26n_ft --train-dir runs/finetune/cig_butt_yolo26n_ft --workers 0`；
- 回到最初基线：`copy models\best_baseline.pt models\best.pt`，重跑 `python evaluate.py`（默认 `--name cig_butt_yolo26n --train-dir runs/train/cig_butt_yolo26n`）；
- 当前部署的融合权重即 `models/best.pt`（75% v1 + 25% 温和增强），无需切换；刷新指标命令为 `python evaluate.py --weights models/best.pt --imgsz 512 --name cig_butt_yolo26n_soup_a025 --train-dir runs/finetune/cig_butt_yolo26n_ft_aug_mild --workers 0`。

**Q9：外部数据微调为什么原始验证集指标会略降？**  
外部数据（真实街景、密集烟头、大图切块）分布与课程原始数据差异很大，微调是在“原始数据近乎满分”与“真实复杂场景泛化”之间做权衡。评估时同时看原始 val 与外部 val/test 两组指标：原始 val 轻微波动（仍在 0.99+ / 0.88+ 量级）换取外部场景 mAP50 大幅提升，属于预期行为；是否切换权重以两组指标的综合权衡为准。

**Q10：报警后怎么发邮件/短信？没收到怎么排查？**  
编辑项目根目录 `notify_config.json`：邮件填 `email.smtp_host/username/password（SMTP 授权码）/from/to` 并把 `email.enabled` 设为 `true`；短信填 `sms.provider`（`aliyun` / `twilio` / `webhook`）对应参数与 `sms.to`，把 `sms.enabled` 设为 `true`，改完**重启服务**。排查顺序：① WebUI「摄像头监控」页的「报警通知」面板看渠道状态是否显示“配置不完整：缺少 …”，点「发送测试通知」看具体报错（同 `POST /api/notify/test`）；② 看 `outputs/notifications/history.jsonl` 或 `GET /api/notify/status` 的 `last/recent` 里的失败原因（常见：QQ 邮箱没开 SMTP 或用了登录密码而非授权码、阿里云短信模板/签名未审核、`cooldown` 还没过）；③ 还没有真实账号时先把 `dry_run` 设为 `true`，看 `outputs/notifications/preview/` 是否生成 `.eml`/`.json`；④ 确认报警本身已触发（状态卡显示“检测到烟头”、`alarm_count > 0`），且 `notify_config.json` 的 `enabled` 为 `true`、`count >= min_count`。

**Q11：其他电脑 / 手机打开 WebUI 后，点「开启我的摄像头」提示无法调用摄像头或权限被拒？**  
浏览器规定只有 `localhost` 或 HTTPS 页面才能直接用 `getUserMedia` 开摄像头，通过 `http://<本机IP>:7860` 打开会被浏览器禁止：
1. **推荐用 HTTPS**：项目目录执行 `python make_cert.py` 生成自签临时证书（默认包含 `192.168.15.140`、当前局域网 IP、`127.0.0.1`、`localhost`），再 `python app.py`（检测到 `certs/` 下证书自动启用 HTTPS），用 `https://<本机IP>:7860` 访问；首次打开点「高级 → 继续前往」，WebUI 与 API 两个端口各确认一次。想彻底去掉警告：把 `certs/rootCA.crt` 安装到「受信任的根证书颁发机构」。IP 变化后重新执行 `python make_cert.py` 即可。
2. 电脑端不想装证书（Chrome）：在**那台电脑**地址栏打开 `chrome://flags/#unsafely-treat-insecure-origin-as-secure`，把 WebUI 面板底部显示的当前页面地址（如 `http://192.168.15.140:7860`）填入并选 Enabled，重启浏览器后再点「开启我的摄像头」；Edge 用 `edge://flags/` 做同样设置。
3. 手机端不想改设置：点「手机拍照检测」，调用系统相机拍一张后自动上传检测，检出同样会报警并上报服务器（保存抓拍 + 邮件 / 短信通知）。
4. 浏览器弹出摄像头权限提示时点「允许」；若之前点过拒绝，在地址栏左侧站点设置里把摄像头重新改为允许。
5. 不要用 `file://` 打开页面，也不要通过未放行的端口访问；确保该设备能访问 `https://<本机IP>:7860` 且同机 `5000` API 正常（面板的检测请求发往同主机的 5000 端口，启动方式 `python app.py`）。

---

## 十二、交付物清单

- 可运行项目：`烟头智能检测系统/`（含转换后数据集、模型、训练/评估产物、API、WebUI、摄像头监控、测试）
- 部署权重与指标：`models/best.pt`（= 75% v1 + 25% 温和异色增强融合权重）、`models/model_info.json`；权重存档：`models/best_v1.pt`、`models/best_finetune_aug_mild.pt`、`models/best_baseline.pt`、`models/soups/` 其余比例候选；对比指标：`models/finetune_eval.json`、`models/aug_eval.json`、`models/aug_eval_mild.json`、`models/soup_a025_eval.json`
- 外部真实数据（微调用）：`dataset_external/`（含 `SOURCES.md` 来源与许可、`manifest.csv` 逐图来源、可删不影响原始流程）
- 摄像头演示视频：`assets/camera_demo.mp4`（`make_demo_video.py` 可重制）；实时监控代码 `camera.py`；报警抓拍与事件示例 `outputs/camera_events/`
- 报警通知：`notify.py`、`notify_config.json`、`notify_config.example.json`、`tests/test_notify.py`；通知记录与演练预览运行后生成 `outputs/notifications/`（`history.jsonl`、`preview/`）
- 训练/验证证据：`runs/train/cig_butt_yolo26n/`、`runs/finetune/cig_butt_yolo26n_ft/`、`runs/finetune/cig_butt_yolo26n_ft_aug/`、`runs/finetune/cig_butt_yolo26n_ft_aug_mild/`、`runs/val/cig_butt_yolo26n/`、`runs/val/cig_butt_yolo26n_ft/`、`runs/val/cig_butt_yolo26n_soup_a025/`
- 可视化与截图：`docs/images/`（当前部署权重曲线与 UI 截图）、`docs/images/baseline/`（基线曲线与 real_test 总览）、`docs/predictions/`
- 文档：`README.md`、`docs/业务流程与代码说明.md`
- 自动化测试：`tests/test_api.py`、`tests/test_camera.py`、`tests/test_notify.py`、`tests/test_client_camera.py`（共 43 个用例）；浏览器冒烟 `tests/webui_smoke.py`、`tests/webui_camera_smoke.py`、`tests/webui_client_camera_smoke.py`
- 启动：`python app.py`（Flask 5000 + Gradio 7860，无需 bat 脚本）
- 局域网访问：默认监听 `0.0.0.0`（直接 `python app.py`，启动日志打印自动探测的局域网地址；WebUI/API 页面地址自动显示局域网 IP）；仅本机访问加 `--api-host 127.0.0.1 --webui-host 127.0.0.1`
- 轻量代码包：`dist/烟头智能检测系统_code.zip`（代码 + 权重 + 文档，不含重复的 264MB 图片副本，可用 `prepare_dataset.py --fresh` 重建数据）
