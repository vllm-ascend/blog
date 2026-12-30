# 复核依据

## 日期和地址

- 区分文件名日期、可选 YAML date（含时区）、材料快照、PR 开启、实际推送、计划发布和正式上线时间。不要把审核当天或 merge 时间推断为计划日。若未定，只说明当前读者会看到的日期及是否需要临发布复核。历史文章修订保持已公开 URL，确需迁移先核实外链和跳转。
- 对照 `_posts/YYYY-MM-DD-slug.md`、实际预览页的可见日期、time、article:published_time 和 JSON-LD datePublished。冲突时保留原值，查站点实际处理和维护者要求，必要时查 UTC 与目标时区跨日。官网路由含日期。检查置顶、同日排序、首页、RSS 与预先分享的 URL。不要假设旧路径自动跳转。
- 日期有调整授权后再改。检查显式 date、permalink、相对时间、标签、站内引用、封面和图中日期、PR 正文与外发链接。路径按真实引用修改，勿强制资源目录同名。推送后重新解析预览路径，核实新地址与旧地址结果。未来日期、Draft PR 与其他站的 draft 字段均不能保证定时发布或保密。
- 复核快照中 README 对未来稿件的提示与 [Jekyll 配置](https://github.com/vllm-project/vllm-project.github.io/blob/7105f7e5f0f4e631eae50d761cfddd11956bb18f/_config.yml#L15) 存在差异。以 vllm.ai 的实际渲染为准。每次以现行目标分支为准。

## 技术证据

- 每条关键结论留“原句和位置 → 适用版本与硬件 → 固定源码、已合入 PR、文档或原数据 → 结论与限制”。区分实现、调用、默认启用、测试覆盖和线上效果。入口和调用方双向追踪，查可选分支、回退、平台补丁和退场条件。区分注册候选与最终选择、V1 引擎与 Runner 版本、不同 CI 触发条件及选测模式。
- 命令逐个核对镜像、模型、参数、依赖和适配版本。区分代码节选与可运行示例。未经授权不启动服务或占设备。归因到具体事件需对应 PR 或运行记录。贡献者、维护者人数和协作归属须有可公开的时间点与来源。
- 数字注明来源、分子分母、硬件和卡数、模型和精度、并行策略、输入输出、并发、版本、日期、统计口径。用同条件原数复算，标明仿真、估算与实测，区分文件数和经过验证的模型数。检查图轴、表格、标题、结论、单位和注解相互一致。技术旧称、代际修饰、相对年份及最新版本在发布前再核。
- 核心链接既检查可达性又检查内容支撑。清点正文、源文件、图片、终端截图、日志、SVG/HTML、第三方加载、授权、商标、公开范围、占位符和隐藏内容。不要把非公开素材或运行配置带入投稿。

## 提交和上线

1. 查 [README](https://github.com/vllm-project/vllm-project.github.io/blob/main/README.md)、[元数据检查](https://github.com/vllm-project/vllm-project.github.io/blob/main/scripts/check-blog-summaries.rb) 和 [CI](https://github.com/vllm-project/vllm-project.github.io/blob/main/.github/workflows/jekyll.yml)。按目标版本核对 YAML、layout、标题、作者、标签、摘要与 hero。当前 CI 检查摘要非空且不超过 240 字符、image 在 /assets/ 下且格式和文件有效。不能把示例字段都称为 CI 强制项。在审过的可信环境从仓库根显式传文章路径给 `ruby scripts/check-blog-summaries.rb "_posts/$POST"`，避免干净工作树零篇跳过。完整构建按目标工作流或同 SHA 远端结果。
2. 对交互图检查 HTML 自包含程度、外部依赖、标题与替代说明、缩放、选中状态、点击与键盘、自动播放和减弱动态偏好、iframe 自适应高度。桌面与窄屏核对主题、图例、表格滚动、代码和目录跳转。素材变更应找到受影响文章。分享预览若引用正式域名，记录预览资源和正式资源各自的可达性。
3. 准备提交时按实际身份配置与覆盖核对 author、committer、sign-off 和公开邮箱，使用 git commit -s 并读回。复核整份投稿各提交的归属，保留其他贡献者。DCO 通过不能证明身份符合个人约定。已有签署问题不自动重写历史。推送后查目标分支和提交、冲突、未解决讨论、要求的 review、CI 运行对应的版本及实际结论。等待批准、跳过、失败、过期与成功分别记。
4. 从实际 [Vercel 工作流](https://github.com/vllm-project/vllm-project.github.io/blob/main/.github/workflows/vercel-preview.yml) 和 deployment 取 URL。只有一篇未删除稿时通常直达文章，多篇或仅资源变更需另找各篇。比较同域 /blog-preview.txt 与 PR head 全 SHA，再校对可见标题、日期、正文、图及分享元数据。父站可能注入主题脚本，查具体差异。旧部署、预览域名可达、构建绿灯或机器人留言都不足以确认新版。
5. 合入后分别检查 [父站更新](https://github.com/vllm-project/vllm-project.github.io/blob/main/.github/workflows/update-parent.yml)、实际正式地址、索引、RSS 和卡片。Pages 与 vllm.ai 的部署分开。不可见的父仓构建记录保持未知，不承诺上线时刻。

## 来源与边界

本方法及配套的[写作风格](writing-guide.md)、[稿型骨架](post-types.md)、[图表规范](figure-guide.md)均为独立编写与归纳。参考[本站审稿入口](../../blog-submission-review/SKILL.md)和[审核规则清单](../../blog-submission-review/REVIEW_RULES.md)的意图、跨载体一致性与发布效果核查；本站的 Astro 字段、构建和审稿包只用于本站。参考 [中文技术写作](https://github.com/shen-shanshan/vllm-dev-skills/blob/110ef2198b87d130a20fd02ae6ac10d1a1896ca1/skills/vllm-technical-blog-writer/SKILL.md) 和[同仓英文投稿方法](https://github.com/shen-shanshan/vllm-dev-skills/blob/110ef2198b87d130a20fd02ae6ac10d1a1896ca1/skills/vllm-official-blog-writer/SKILL.md) 的源码追踪、行文结构、稿型分类和图表组织原则。后两者是第三方方法，原仓 Apache-2.0；未引入其脚本、模板、示例、自动写出行为或个人与特定厂商固定文案。
