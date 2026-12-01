# 📂 我的 GitHub 项目分类导航

> 这里是我的 GitHub 项目分类导航。既包含独立仓库，也包含部分仓库内的独立子项目；这些分类仅用于导航，不会改变原仓库结构或同步上游。

**当前账号有 18 个仓库。本页分类展示其中 15 个独立仓库，以及 Android 与多智能体的仓库内独立子项目（共 7 个分类）。**

🔒 表示私有仓库，只有获得授权的 GitHub 用户才能查看。点击下方的分类即可展开或折叠。


## Terra AI API

Terra 面向想把大模型接入现有工具、脚本和内部应用的开发者。通过统一的 API 地址接入，在站内管理 API Key 并查看用量。

- **官网** [访问 Terra](https://api.suppyjoy.top/home)
- **API Base URL** `https://api.suppyjoy.top/v1`
- **快速接入** 在 Terra 后台创建自己的 API Key，再将 Base URL 和 Key 填入支持自定义 OpenAI 兼容 API 的客户端。可先调用 `GET /v1/models`，确认当前 Key 可用的模型。

```bash
curl https://api.suppyjoy.top/v1/models \
  -H "Authorization: Bearer $TERRA_API_KEY"
```

`TERRA_API_KEY` 是你本地保存的环境变量。可用模型和计费以 Terra 控制台为准。

<details open>
<summary><b>📁 AI模型（10 个）</b></summary>

| 项目（中文分类） | 用途说明 |
|---|---|
| [DeepSeek-R1（推理大模型）](https://github.com/mkusidodohsvebdks888/DeepSeek-R1) | 已归档 DeepSeek-R1-Distill-Qwen-1.5B 权重；非 671B 完整版 |
| [DeepSeek-V3（通用大模型）](https://github.com/mkusidodohsvebdks888/DeepSeek-V3) | DeepSeek V3 开源项目 |
| [DeepSeek-V3.2-Exp（实验大模型）](https://github.com/mkusidodohsvebdks888/DeepSeek-V3.2-Exp) | DeepSeek V3.2 实验项目 |
| [DeepSeek-V2（通用大模型）](https://github.com/mkusidodohsvebdks888/DeepSeek-V2) | DeepSeek V2 项目 |
| [DeepSeek-LLM（通用大模型）](https://github.com/mkusidodohsvebdks888/DeepSeek-LLM) | 早期语言模型项目 |
| [DeepSeek-Coder（编程大模型）](https://github.com/mkusidodohsvebdks888/DeepSeek-Coder) | 代码生成与理解 |
| [DeepSeek-Coder-V2（编程大模型）](https://github.com/mkusidodohsvebdks888/DeepSeek-Coder-V2) | 第二代编程模型项目 |
| [DeepSeek-VL（多模态大模型）](https://github.com/mkusidodohsvebdks888/DeepSeek-VL) | 视觉语言项目 |
| [Qwen3（通用大模型）](https://github.com/mkusidodohsvebdks888/Qwen3) | Qwen 开源模型项目 |
| [gpt-oss（开放权重大模型）](https://github.com/mkusidodohsvebdks888/gpt-oss) | OpenAI 开放权重模型项目；不是 GPT-4o |

</details>

<details>
<summary><b>📁 AI执行器（2 个）</b></summary>

| 项目（中文分类） | 用途说明 |
|---|---|
| [Strip-Bot（桌面AI执行器）](https://github.com/mkusidodohsvebdks888/Strip-Bot) 🔒 | 自主开发的桌面 AI 聊天与编程工具（私有仓库） |
| [DeepSeek Harness（智能体执行器）](https://github.com/mkusidodohsvebdks888/deepseek-harness) | 已 Fork 到本人账号的 DeepSeek Agent 执行框架（MIT 许可）；[官方来源](https://github.com/deepseek-ai/deepseek-harness) |

</details>

<details>
<summary><b>📁 执行器技术研究（1 个）</b></summary>

| 项目（中文分类） | 用途说明 |
|---|---|
| [ClaudeCode-Source-Analysis（执行器架构研究）](https://github.com/mkusidodohsvebdks888/ClaudeCode-Source-Analysis) | Claude Code 架构分析与相关重实现研究；不是 Claude 模型权重 |

</details>

<details>
<summary><b>📁 自研模型项目（2 个）</b></summary>

| 项目（中文分类） | 用途说明 |
|---|---|
| [x（SRT-M15 自研模型）](https://github.com/mkusidodohsvebdks888/x) | 自研 Transformer 训练与 API 项目 |
| [Xiaoyi（移动端模型实验）](https://github.com/mkusidodohsvebdks888/Xiaoyi) 🔒 | 手机端 Colab 实验文件（私有仓库） |

</details>

<details open>
<summary><b>🤖 多智能体 / AI 团队（1 个源码子项目）</b></summary>

| 项目（中文分类） | 用途说明 |
|---|---|
| [OpenGrokBot（多智能体·独立电脑）](https://github.com/mkusidodohsvebdks888/Experiments/tree/main/MultiAgent/OpenGrokBot) 🔒 | MIT 开源多智能体平台，支持 Docker 隔离电脑、团队聊天室、任务交接与审批。完整源码（154 个上游文件）已独立复制到私有 Experiments 仓库，不是子模块；上游：[wolfqing/OpenGrokBot](https://github.com/wolfqing/OpenGrokBot)，固定提交 e26183cf；未部署。 |
| [多智能体分类导航](https://github.com/mkusidodohsvebdks888/Experiments/tree/main/MultiAgent) 🔒 | 多个 AI Bot 独立项目的统一入口，可继续扩充。 |

</details>

<details open>
<summary><b>📱 手机端安卓 APP（4 个独立子项目）</b></summary>

| 项目（中文分类） | 用途说明 |
|---|---|
| [Xianyu-Automation（闲鱼只读识别·安卓 APP）](https://github.com/mkusidodohsvebdks888/x/tree/main/AndroidApps/Xianyu-Automation) | Android 原生 Kotlin 项目，规划只读 AccessibilityService，读取用户当前打开的闲鱼聊天和商品卡片，识别买家、会话、商品和消息意图。当前仅提交规划文档，尚无 Gradle 工程、APK 或真机验收。 |
| [AI-Video（AI生成视频·安卓APP）](https://github.com/mkusidodohsvebdks888/Experiments/tree/main/AndroidApps/AI-Video) 🔒 | Android 原生 Kotlin + Compose 客户端，包含提示词提交、生成任务状态、视频结果打开；真实视频生成需另接后端服务。代码独立存放于 Experiments 仓库的 AndroidApps/AI-Video/。 |
| [StripBot（安卓 AI 助手）](https://github.com/mkusidodohsvebdks888/Experiments/tree/main/AndroidApps/StripBot) 🔒 | 独立 Android Studio/Gradle 客户端，与 Windows 桌面版本分离；移动端 API 适配层待开发。 |
| [SRT-OS（AI 原生系统执行器·独立项目）](https://github.com/mkusidodohsvebdks888/Experiments/tree/main/AndroidApps/SRT-OS) 🔒 | 完全独立于 StripBot 与 AI-Video 的 Kotlin 安卓源码原型，先研究闲鱼通知事件；尚未编译或实机验证，不是可刷机 ROM。 |

</details>

<details open>
<summary><b>📚 资源（1 个资料目录）</b></summary>

| 分类入口 | 资料内容 |
|---|---|
| [资源](资源/) | 统一的资源导航入口 |
| [资料](资源/资料/) | 软件、平台与基础设施资料索引 |
| [服务器（免费资源）](资源/资料/服务器/) | 免费云主机、Web/API 托管、GPU 试用、学生算力与限制说明（附官方链接） |

</details>

## 📦 已保存的模型权重

- [DeepSeek-R1 的 Releases（实际权重归档）](https://github.com/mkusidodohsvebdks888/DeepSeek-R1/releases)：包含 DeepSeek-R1-Distill-Qwen-1.5B 的分片、配置文件和 SHA256 校验文件。

## 说明

- 目录中的括号中文是导航显示名，并非实际 GitHub 仓库重命名；原有仓库名称和 URL 不变。
- 安卓 APP 与多智能体源码均以仓库内独立子项目管理，不增加 GitHub 独立仓库数量。手机端 APP 目前分布在本人主开发仓库 x 和私有 Experiments 仓库中。
- Xianyu-Automation 是 x 仓库中的独立子项目目录，不是新建的 GitHub 独立仓库。
- GitHub 个人仓库列表不会自动显示这里的分组。要在仓库仪表板内直接按组筛选，还可以进一步设置 Topics 和 Saved Views。
- 本导航是普通 Markdown 文件，可直接在 GitHub 浏览器打开，无需下载源码。
