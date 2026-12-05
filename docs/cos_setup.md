# 腾讯云 COS 备份配置

共享服务器会定期清理空间，且已经发生过一次工作区被清空。本文档记录如何把模型、缓存、结果备份到自己的 COS 桶，并在需要时一条命令恢复。

## 1. 已有信息

| 项目 | 值 |
|---|---|
| 桶名 | `skillsight-1551317033` |
| 地域 | `ap-nanjing`（南京） |
| 权限 | 私有读写 |
| 外网 endpoint | `cos.ap-nanjing.myqcloud.com` |
| 内网 endpoint | `cos-internal.ap-nanjing.myqcloud.com` |
| 桶访问域名 | `https://skillsight-1551317033.cos.ap-nanjing.myqcloud.com` |

如果服务器本身在腾讯云同地域，用内网 endpoint，速度快且不计外网流量。学校机器用外网。

### endpoint 和桶访问域名不是一回事

这一点最容易配错。rclone 的 `endpoint` 只填**服务域名**，不要带桶名：

```text
正确   endpoint = cos.ap-nanjing.myqcloud.com
错误   endpoint = skillsight-1551317033.cos.ap-nanjing.myqcloud.com
错误   endpoint = https://skillsight-1551317033.cos.ap-nanjing.myqcloud.com
```

rclone 会自己在前面拼桶名，访问 `https://<bucket>.<endpoint>`。如果把完整域名填进去，实际请求会变成 `skillsight-...skillsight-...cos.ap-nanjing.myqcloud.com`，报 DNS 解析失败或签名错误。

`https://skillsight-1551317033.cos.ap-nanjing.myqcloud.com` 这个域名是给人看和给其他工具用的。浏览器直接打开会返回 403，因为桶是私有的，这属于正常响应，说明桶存在且没有公开读。

## 2. 密钥从哪来

腾讯云控制台 → 访问管理 CAM → API 密钥管理 → 新建密钥。

SecretKey 只在创建时显示一次，关掉页面就看不到了，丢了只能重新生成。

建议不要直接用主账号密钥。更稳的做法是建一个子用户，只授予这个桶的读写权限，密钥泄露的影响面小很多。只用自己一个人跑实验的话，主账号密钥也能接受，但不要提交到任何仓库。

## 3. rclone 配置

```bash
# 不需要 root 时，把二进制放到 ~/bin
curl https://rclone.org/install.sh | sudo bash
rclone version

rclone config
```

交互式回答：

```text
n) New remote
name>                    cos
Storage>                 s3
provider>                TencentCOS
env_auth>                false
access_key_id>           <SecretId>
secret_access_key>       <SecretKey>
region>                  ap-nanjing
endpoint>                cos.ap-nanjing.myqcloud.com
acl>                     private
edit advanced config>    n
remote config>           y
```

如果 `TencentCOS` 在列表里找不到，选 `Other`，其余字段一样。

也可以直接写配置文件，避免交互。路径 `~/.config/rclone/rclone.conf`：

```ini
[cos]
type = s3
provider = TencentCOS
env_auth = false
access_key_id = <SecretId>
secret_access_key = <SecretKey>
region = ap-nanjing
endpoint = cos.ap-nanjing.myqcloud.com
acl = private
```

写完执行 `chmod 600 ~/.config/rclone/rclone.conf`。

## 4. 验证

```bash
# 列出 remote 下的桶
rclone lsd cos:

# 列出桶内目录
rclone lsd cos:skillsight-1551317033

# 看容量
rclone size cos:skillsight-1551317033
```

能列出东西就说明密钥和 endpoint 都对。桶是新建的，前两条返回空是正常的。

## 5. 备份与恢复

```bash
cd /root/skillret/repo

# 备份（只增不删，安全）
./scripts/cos_sync.sh push

# 恢复
./scripts/cos_sync.sh pull

# 查看云端占用
./scripts/cos_sync.sh size
```

首次上传约 6 GB，取决于学校上行带宽，可能要 10–60 分钟。rclone 支持断点续传，中断后重跑会接着传。

## 6. 被清空后恢复

```bash
curl -fsSL https://raw.githubusercontent.com/QMJZR/SkillSightExperiment/main/scripts/cos_bootstrap.sh | bash
```

或者先 clone 再跑：

```bash
git clone git@github.com:QMJZR/SkillSightExperiment.git /root/skillret/repo
cd /root/skillret/repo
./scripts/cos_bootstrap.sh
```

脚本会依次做：clone/pull 代码、从 COS 拉模型和缓存、建 venv、装依赖、自检 torch。

## 7. 不要做的事

- 不要把 SecretId/SecretKey 写进仓库、脚本、notebook、截图。
- 不要把 rclone 配置提交到 Git。仓库 `.gitignore` 已排除 `rclone.conf`，但配置文件本来就在 `~/.config` 下，正常不会进仓库。
- 不要对云端目录用 `rclone sync` 的反向操作。`sync` 会删除目标端多余文件，方向写反会清掉备份。脚本默认用 `copy`，只增不删。
- 不要把 COS 桶设成公有读。实验数据和语料没有必要公开。

## 8. 成本

6 GB 存储，按标准存储约 0.1 元/GB/月，每月不到 1 元。主要成本是外网下行流量，恢复一次 6 GB 约几毛钱。备份只上行，上行不计流量费。
