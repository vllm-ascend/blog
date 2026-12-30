# vLLM Ascend Blog

本仓库维护 vLLM Ascend 博客的文章内容、静态资源与 Astro 站点模板。主分支 `main` 的更新由 GitHub Actions 自动构建、校验并发布至 GitHub Pages。

> **语言说明**：本站目前仅接收**中文原创稿件**或**中文技术译稿**；英文文章请优先投稿至 [vLLM 官方博客](https://github.com/vllm-project/vllm-project.github.io)。

- [博客首页](https://vllm-ascend.github.io/blog/) · [首篇文章《vLLM Ascend 社区资料：从入门到生产，这份指南请收好》](https://vllm-ascend.github.io/blog/posts/vllm-ascend-community-resources/)
- [投稿指南](CONTRIBUTING.md) · [文章模板](templates/post-template.md) · [构建和发布记录](https://github.com/vllm-ascend/blog/actions/workflows/pages.yml)

## 投稿和审稿

1. **作者**按模板写稿，保留 `draft: true`。[本地预览](CONTRIBUTING.md#第一次试用)后，可请 [Agent 只读审核](CONTRIBUTING.md#请-agent-审核)，然后向 `main` 提 PR。
2. **审稿人**在 PR 构建结束后，从 **Conversation** 的机器人评论打开[在线预览](CONTRIBUTING.md#在线预览)。外部 Fork 首次投稿需先由维护者在 Checks 中点击 **Approve and run** 批准构建，构建完成后才会自动回复预览链接。核对完整排版时[下载审稿包](CONTRIBUTING.md#下载审稿包)。
3. **作者和维护者**确认署名、日期和公开范围。要上线时在同一 PR 把 `draft` 改为 `false`，复核新版后合入。保留 `true` 的稿件不会出现在正式站。

只试用预览和审核时无需提交 PR。公开仓库中的草稿和图片也须先脱敏。

**同一主题也想投 [vLLM 官网博客](https://github.com/vllm-project/vllm-project.github.io)？** 可用 [vllm-blog-submission](.agents/skills/vllm-blog-submission/SKILL.md) 协作准备或审核英文稿，和本站稿件交叉核对。见[双站投稿示例](CONTRIBUTING.md#同时向-vllm-官网投稿)。

---

## 目录结构

```text
├── AGENTS.md                     # Agent 审稿和提交前检查入口
├── .agents/skills/blog-submission-review/  # 只读审核步骤（SKILL.md）与人类可读规则清单（REVIEW_RULES.md）
├── .agents/skills/vllm-blog-submission/    # vLLM 官网写作风格、稿型图表指南与双站协作复核
├── .github/
│   ├── pull_request_template.md   # 投稿 PR 自检清单
│   ├── workflows/pages.yml        # PR 构建校验与 main 自动部署
│   └── workflows/post-preview.yml # 更新 PR 中的稿件预览链接
├── .readthedocs.yaml              # Read the Docs 构建配置（支持挂载至 docs.vllm.ai 子项目）
├── public/
│   ├── favicon.(svg|png|ico)      # 浏览器标签页图标（放入后由 Shell.astro 自动识别挂载）
│   └── images/                    # 导航栏明暗 Logo 与文章封面图
├── scripts/
│   ├── review.mjs                 # 单独生成可解压后直接打开的审稿站点
│   ├── clean-generated-pages.mjs  # 构建前清理已下线/改草稿的历史静态页
│   ├── check-dist.mjs             # 产物级站内链接、图片资源与标题锚点校验器
│   └── rtd-build.mjs              # Read the Docs 构建入口（自动解析子项目路径并校验发布）
├── src/
│   ├── content.config.ts          # 文章 Frontmatter Schema 定义
│   ├── content/posts/             # 博客 Markdown 正文（正式构建跳过草稿）
│   ├── components/                # 搜索弹窗、文章卡片与图标组件
│   ├── layouts/                   # 全站外框（Shell.astro）与明暗主题样式
│   └── pages/                     # 首页、文章详情页与标签聚合页路由
└── templates/
    └── post-template.md           # 新文章起步模板（位于 posts/ 外，不会被误构建）
```

---

## 本地开发与校验

环境要求 **Node.js 24.13.0 至 24.x** 与 `npm`：

```bash
npm ci
npm test           # 检查稿件选择、离线链接和草稿隔离
npm run review -- first-token  # 以已有示例稿为例，打开 dist-review/index.html 查看
npm run dev        # 启动本地热更新预览
npm run build      # 生成静态产物至 dist/
npm run verify     # 校验 dist/ 内所有站内链接、资源文件与目录锚点
npm run preview    # 预览构建后的静态站点
```

若需在本地复现正式站点的 `/blog` 子路径行为，请在构建与预览时注入环境变量 `BASE_PATH=/blog` 与 `SITE_URL=https://vllm-ascend.github.io`（Bash 与 PowerShell 完整命令见 [CONTRIBUTING.md](CONTRIBUTING.md#3-本地预览与生产构建校验)）。

---

## 部署与运维说明

1. **自动构建与发布**：
   - PR 的 `build` 任务只有读取权限。它先测试并校验正式产物 `dist/`，再单独构建含本次修改草稿的 `dist-review/`，供审稿人下载。
   - 构建结束后，[评论工作流](.github/workflows/post-preview.yml) 只运行 `main` 上的脚本，按来源仓库、分支和提交匹配当前 PR，更新机器人自己的预览评论。它不执行 PR 代码，也不读取审稿包。需要补发时，在 **Actions → Link to the post preview → Run workflow** 选择 `main` 并填写 PR 编号。
   - 合入 `main` 或在 `main` 手动运行工作流时，校验成功后仅将 `dist/` 发布至 GitHub Pages。请核对 `deploy` 任务结果与[正式站](https://vllm-ascend.github.io/blog/)的文章地址。
   - `notify-readthedocs` 独立通知文档站重建。配置 `RTD_API_TOKEN` 后，工作流请求 `RTD_PROJECTS` 指定项目的 `latest` 构建（默认 `vllm-ascend vllm-ascend-cn`）。缺少令牌时摘要会显示已跳过。请求成功后，文档站的构建结果和导航仍需分别核对。
2. **路径、Read the Docs 子项目与自定义域名切换**：
   - **Read the Docs 子项目部署（`docs.vllm.ai`）**：仓库内置 `.readthedocs.yaml` 与 `scripts/rtd-build.mjs`，构建时自动从 `READTHEDOCS_CANONICAL_URL` 解析 `SITE_URL` 与 `BASE_PATH`（挂载前单版本预览与挂载后 `/projects/<alias>` 子路径均可自适应并通过 `verify` 校验）。在 Read the Docs 项目后台建议将 `Versioning → URL versioning scheme` 设为 `Single version without translations`，并在 `Addons` 中关闭 `Flyout menu`。
   - **GitHub Pages 部署**：当前默认按组织项目站路径发布（`SITE_URL=https://vllm-ascend.github.io`，`BASE_PATH=/blog`）。
   - 若后续切换至独立域名，可在仓库 `Settings → Secrets and variables → Actions → Variables` 中配置 `BLOG_SITE_URL=https://你的域名` 与 `BLOG_BASE_PATH=/`，并在 Pages 设置与 DNS 服务商处完成域名绑定及 HTTPS 强制跳转。
3. **浏览器标签页图标（Favicon）**：
   - [src/layouts/Shell.astro](src/layouts/Shell.astro) 在构建时按 `favicon.svg` → `favicon.png` → `favicon.ico` 的优先级自动检测 `public/` 目录；将透明底图标文件放入 `public/favicon.png`（或 `favicon.svg`）提交即可自动生效并通过资源校验。
4. **回退与撤稿**：
   - 需要回滚模板或撤回变更时，在 `main` 上 revert 对应提交即可触发重建发布。
   - 若文章链接已对外公开分享，修订时请保留原 Markdown 文件名以维持 URL 稳定。博客与 `vllm-project/vllm-ascend` 主文档独立部署。主文档的导航变更在其仓库单独提交。

---

## 发布与维护检查

发布文章或调整站点配置时，维护者可按变更范围核对以下项目。

- [ ] 核对本次发布的标题、作者署名和文章链接。示例稿和待发稿应保留 `draft: true`，首页、搜索和标签页应仅收录已发布的文章。
- [ ] **品牌与标签页图标**：确认透明底 `public/favicon.png`（或 `favicon.svg`）已放入仓库，页眉明暗 Logo、顶部 `Docs` / `GitHub` 外链及页脚版权信息符合社区规范。
- [ ] **分支保护规则**：在仓库 `Settings → Rules → Rulesets`（或 `Branches`）中保护 `main` 分支——禁止强推与删除、要求通过 PR 合入，并将 **`build`** 设为必过状态检查（Required status check）。
- [ ] **外部投稿策略**：在 `Settings → Actions → General` 中确认外部贡献者 Fork PR 工作流策略设为 *Require approval for first-time contributors*。
- [ ] **线上端到端验收**：用桌面端与移动端视口访问 `https://vllm-ascend.github.io/blog/`，依次检查首页筛选与搜索、文章深链接直接刷新、右侧目录跳转、标签页及明暗主题切换。
