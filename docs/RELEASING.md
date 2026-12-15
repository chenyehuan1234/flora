# Flora Windows 更新发布

信任仓库固定为 `chenyehuan1234/flora`，它不是签名密钥的托管位置。信任根是随安装器固定的 Ed25519 公钥。发布帐号若失陷，攻击者可以隐藏发布，但没有独立签名私钥不能让已有用户安装自制包。用户手动下载首发包时须信任来源，并对照独立渠道提供的 SHA-256。密钥失陷后请在独立安全渠道分发新可信引导包；不能用由已失陷密钥签发的包做信任轮换。

1. 审核代码、依赖和工作区兼容性，更新 `pyproject.toml` 和前端包版本号；保持严格的 `X.Y.Z` 稳定版本。此更新链只支持 `workspace_schema=1`。改变格式须另发有明确备份/迁移说明的新引导安装，不能假装沿用旧格式。
2. `cd frontend && npm ci && npm run check && npm run build`，确认源码小步提交、工作树干净。
3. `python tools/release.py /安全输出目录/Flora-dl-workstation-vX.Y.Z.zip`，验证冷解压。不要附课程历史、数据或用户工作区。
4. 用可信机器上不随仓库分发的 Ed25519 PEM，安装 cryptography 之后：
   ```bash
   python tools/sign_release.py sign Flora-dl-workstation-vX.Y.Z.zip Flora-update.json --key /安全位置/密钥.pem
   python tools/sign_release.py verify Flora-dl-workstation-vX.Y.Z.zip Flora-update.json
   ```
   `--key -` 可从受保护的 stdin 读 PEM；不要把私钥作为命令行参数内容、GitHub 文件或 CI 日志。公共仓库中只放签名文件和已签名 ZIP（可选 release-assets 暂存），不用发布密钥。
5. 从审核过的提交标 `vX.Y.Z`，创建正式 Release，把 **原名且未经重新压缩** 的 ZIP 和 `Flora-update.json` 作为两个 GitHub Assets 上传。使用 latest；不要将要推送给正常用户的版本标为 prerelease。仅有源码提交/源码自动压缩包不会触发更新。若存档错误，发布新的、更高版本；客户端下载不会接受低于或等于当前版本的包。
6. 可选 GitHub Actions：在独立 `release-assets` 分支下存 `releases/vX.Y.Z/Flora-dl-workstation-vX.Y.Z.zip.b64`（标准 Base64）和同目录 `Flora-update.json`。在稳定主分支的 Actions 选择 **Publish signed Flora release**，填版本和该暂存提交 SHA。工作流只验证签名、哈希、格式，再用运行令牌发布，不保存签名私钥。无权运行 Actions 时，按上一条手工上传两个资产即可。不要把暂存分支合并到主分支。

应用更新会核对 GitHub 稳定 Release 和准确 repo/asset 名字，只接受 GitHub 的发布资产下载域名、HTTPS、限定重定向。客户端对版本、签名、压缩大小、解压总量、路径、文件类型、SHA-256 逐项检查。安装可并行存放旧程序代码，不对用户资料编写迁移，也不自动执行依赖安装。正式试验应包含环回启动后在系统页手动检查、确认、重启和打开原实验。

只用 Git 内容工具的可选路径：先在 main 审核此工作流；以该 main 提交建立允许跑 Actions 的 `release-assets` 分支，写入与上文相同目录的两个已签名资产。随后**最后提交**该分支顶层的 `release-request.json`，内容例如 `{"version":"0.4.0","target":"已审核 main 提交的40位SHA"}`。仅这个文件变动触发发版，工作流从 main 检出验证器，确认目标确属 main，再以 GitHub 内置令牌创建 Release。若自动化被组织禁用，用手工上传；不要假装分支里的文本就是正式 Release。
