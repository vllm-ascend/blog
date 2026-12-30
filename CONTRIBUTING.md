# 向 vLLM Ascend Blog 投稿

**写稿 → 预览与审核 → 提 PR → 确认发布状态 → 合入后验收**

- **语言范围**：本博客目前仅接收**中文原创稿件**或**中文技术译稿**；英文文章请优先投稿至 [vLLM 官方博客](https://github.com/vllm-project/vllm-project.github.io)。
- **第一次试用**可以直接用下面的示例，无需新建 PR。
- **作者**从[文章模板](templates/post-template.md)起稿，提交前对照[本地检查](#3-本地预览与生产构建校验)。
- **审稿人**在 PR 中打开[在线预览](#在线预览)，需要检查完整排版时再[下载审稿包](#下载审稿包)，无需安装 Node.js。

> **只想预览时，保留 `draft: true`。** 省略该字段等同于 `false`。GitHub 的 Draft PR 和未来日期都不能替代这个字段。公开仓库中的草稿源码和审稿包可被他人读取，`public/` 下的文件会随站点发布。上传前先脱敏。

## 第一次试用

准备 Node.js 24.13.0 至 24.x 和 npm。在仓库根目录运行以下命令，预览已有的示例稿。

```bash
npm ci
npm run review -- first-token
```

用浏览器打开 `dist-review/index.html`。点击顶部「审稿预览」中的首 token 延迟文章，确认显示「草稿，合入后不发布」。`npm run dev` 只展示正式稿。

### 请 Agent 审核

在能读取仓库文件的 Agent 中粘贴下面这段话。审核自己的稿件时，换成实际路径并说明发布意图。

> 请先读仓库根目录的 AGENTS.md，按 blog-submission-review 技能只读审核 `src/content/posts/first-token.md`。我只想预览。请先告诉我合入后是否会上线，再列出有证据的问题、位置和最小修改建议，注明哪些没有验证。请勿改文件、提交或发评论。

如果 Agent 没找到入口，可直接让它读取 [AGENTS.md](AGENTS.md)、[审核技能](.agents/skills/blog-submission-review/SKILL.md) 和[审核规则清单](.agents/skills/blog-submission-review/REVIEW_RULES.md)。GitHub Actions 自动检查构建和链接，Agent 审核在你的工作区进行，并在每次审稿末尾按需提出可复用的新规则建议。技术结论、署名和公开范围由作者与审稿人确认。

## 1. 从模板创建稿件

从最新的 `vllm-ascend/blog:main` 新建分支。外部投稿请先 fork。在 [src/content/posts/](src/content/posts/) 下创建 Markdown 文件。文件名去掉 `.md` 后称为 `slug`，使用小写字母、数字和短横线。

```bash
# Linux / macOS
cp templates/post-template.md src/content/posts/prefill-latency.md
```

```powershell
# Windows
Copy-Item templates/post-template.md src/content/posts/prefill-latency.md
```

例如 `prefill-latency.md` 对应 `posts/prefill-latency/`。发布后请保留文件名，方便读者继续访问旧链接。图文排版可参考[社区资料指南源稿](src/content/posts/vllm-ascend-community-resources.md)。

### Frontmatter 字段说明

在文件顶部的两个 `---` 之间填写以下字段。具体规则见[字段定义](src/content.config.ts)。

| 字段 | 要求 |
| --- | --- |
| `title`、`summary` | 必填。标题和列表摘要，摘要最多 240 个字符 |
| `date`、`author` | 必填。日期格式为 `YYYY-MM-DD`，首页按日期倒序排列。发布前确认正式署名并替换占位文字 |
| `tags` | 必填。至少一个标签，例如 `["性能分析", "模型部署"]` |
| `draft` | 模板为 `true`，正式构建跳过该稿。准备发布时改为 `false` |
| `cover`、`coverAlt` | 可选。填写封面相对路径和图片说明 |
| `featured` | 可选，默认 `false`。最新推荐稿占首页头图位，侧栏最多展示五篇推荐稿 |

## 2. 正文排版、图片与技术口径规范

- 用 `##` 和 `###` 生成文章目录。正文图片与稿件一起提交，文件名大小写保持一致。
- 写明模型、权重格式、硬件和 vLLM、vLLM-Ascend 版本。示例数字注明假设，公开评测链接到原始出处。实测给出卡数、并行配置、输入输出长度、并发度、单位和统计口径。
- 检查命令、配置、日志和截图。移除密钥，内部地址和本地路径用 `<PROXY_IP>`、`<LOCAL_MODEL_PATH>` 等占位符替换，说明如何填写。

| 资源 | 文件位置 | 稿件中的写法 |
| --- | --- | --- |
| 正文图 | `src/content/posts/images/prefill-latency/diagram.png` | `![示意图](./images/prefill-latency/diagram.png)` |
| 封面 | `public/images/prefill-latency.png` | `cover: "images/prefill-latency.png"` |
| 站内文章 | 同级文章的固定地址 | `[社区资料指南](../vllm-ascend-community-resources/)` |

站内文章链接保留相对路径，避免写死 `/posts/` 或 `/blog/posts/` 前缀。

## 3. 本地预览与生产构建校验

首次运行或依赖变更后执行 `npm ci`。用自己的 `slug` 替换示例名，多篇稿件用空格分隔。

```bash
npm run review -- prefill-latency
```

浏览器打开 `dist-review/index.html` 检查排版。改稿后重跑命令。提交前按正式站的 `/blog` 路径校验，再请 [Agent 审核](#请-agent-审核)实际变更。

```bash
# Linux / macOS
npm test
BASE_PATH=/blog SITE_URL=https://vllm-ascend.github.io npm run build
BASE_PATH=/blog SITE_URL=https://vllm-ascend.github.io npm run verify
```

```powershell
# Windows
$env:BASE_PATH = "/blog"
$env:SITE_URL = "https://vllm-ascend.github.io"
npm test
npm run build
npm run verify
```

`verify` 检查正式产物 `dist/` 的站内链接、图片和锚点。外部资料请逐一打开核对。要在本地查看正式站效果，沿用相同的环境变量运行 `npm run preview`。

## 4. 发起 PR、审稿预览与上线核验

将稿件与配图提交到自己的分支并推送，向 `vllm-ascend/blog:main` 发起 PR。按 [PR 模板](.github/pull_request_template.md)写明目标读者、改动和发布意图。不要提交 `dist/` 或 `dist-review/`。

### 在线预览

1. 在 PR 的 **Checks** 查看构建进度。外部 Fork 首次投稿的 PR 默认会因 GitHub 安全策略暂停在等待审批（`action_required`），此时预览评论工作流不会自动触发；需维护者在 PR 页面点击 **Approve and run** 批准构建，构建完成后机器人才会自动回复在线预览链接。
2. 构建成功或失败后，在 **Conversation** 找到机器人评论。点「在线预览」读稿，点「查看检查结果」排查构建问题。只有涉及稿件的 PR 才会收到预览链接，每篇稿件一个链接。
3. 作者推送修改后，重新打开同一链接即可读取最新稿件。请将页首版本号与 PR 最新提交核对，再确认署名、图片和发布意图。机器人会在新构建结束后更新原评论。PR 关闭后预览结束。

在线预览显示 Markdown 和仓库内图片，原始 HTML 会显示为文本。页面加载失败时，可点评论里的「GitHub 原稿」。核对代码高亮、完整排版和站点改动时，请使用构建通过后生成的审稿包。审稿包基于 PR 与目标分支的合并结果。

### 下载审稿包

1. 登录 GitHub，在 PR 的 **Checks** 中找到最新提交对应的 **Build and publish the blog**。打开这次运行的 **Summary**，在 **Artifacts** 下下载 `blog-preview`（保留 7 天）。也可以从[工作流列表](https://github.com/vllm-ascend/blog/actions/workflows/pages.yml)按 PR 和提交查找。
2. **完整解压**后用浏览器打开根目录的 `index.html`。比对顶部版本号与 PR 最新提交，完整版本号在 `blog-preview.txt`。有更新就重新下载。
3. 从顶部审稿栏进入稿件，在桌面和窄屏查看标题、署名、插图、表格、代码块和目录跳转。把问题反馈到对应段落或图片。

**找不到包？** 先看最新提交的 `build` 是否成功。过期后可按第 3 节在本地预览。

**找不到草稿？** 审稿包包含全部正式稿，以及本次 PR 改到的草稿。只改图片时，按 `src/content/posts/images/<slug>/` 或 `public/images/<slug>.*` 匹配稿件。只改指南或模板时，包里只有正式稿。

### 确认合入后的结果

| 作者意图 | 文章字段 | 合入并部署成功后 |
| --- | --- | --- |
| 暂存草稿 | `draft: true` | 首页、搜索和标签页不收录，也没有文章详情页 |
| 正式发布 | `draft: false` 或省略 | 正式站收录，文章地址可访问 |

发布前在同一 PR 确认署名、日期和 `draft`，重新检查最新审稿包。把 PR 从 Draft 改为 Ready 只改变 PR 的评审和合入状态。

合入后，维护者核对 [main 的发布记录](https://github.com/vllm-ascend/blog/actions/workflows/pages.yml?query=branch%3Amain) 中 `build` 与 `deploy` 均已通过，再到[博客首页](https://vllm-ascend.github.io/blog/)核对列表、文章链接和标签。正式站只部署 `dist/`。

勘误或撤稿请从最新 `main` 另提 PR。删除已发布稿件或将其改为草稿后，原地址会返回 404。请先与维护者确认旧链接跳转或下线说明。部署与维护细节见 [README](README.md)。

## 同时向 vLLM 官网投稿

同一主题也准备投 [vLLM 官网博客](https://github.com/vllm-project/vllm-project.github.io) 时，可以请 Agent 使用 [vllm-blog-submission](.agents/skills/vllm-blog-submission/SKILL.md)（内置[写作风格](.agents/skills/vllm-blog-submission/references/writing-guide.md)、[三类稿型骨架](.agents/skills/vllm-blog-submission/references/post-types.md)、[图表与封面规范](.agents/skills/vllm-blog-submission/references/figure-guide.md)及[复核依据](.agents/skills/vllm-blog-submission/references/review.md)）。只投本站仍按[原审核流程](#请-agent-审核)操作。两个技能都可直接读取，无需全局安装。

**协作写稿**时，提供中文稿、已有英文稿或提纲，以及可公开的来源和测试条件。

> 请读 AGENTS.md，用 vllm-blog-submission 协助准备官网英文稿。以我提供的中文稿为依据，保留版本限制、署名和贡献归属。先给英文提纲、需要补证据的结论和需要重做的图，不改文件、不提交。

**只读审核**时，给出两份文件或 PR 链接。若只有一份，先审核已有内容。

> 请用 blog-submission-review 审核本站稿，用 vllm-blog-submission 审核官网稿。对照两份稿件的数字、版本、命令、封面和图注。分别列出计划发布日期、页面显示日期、最新预览和待确认事项。不要改稿、推送或代发评论。

官网稿放在官网仓库的 `_posts/`。文件名中的日期会影响文章地址，改名前请检查既有外链。两站分开确认发布安排，本站的 `draft` 仅控制本站构建。技能不会自动创建第二个 PR，也不会替作者发布。
