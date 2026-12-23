# AssetStudio 授权说明 / AssetStudio Licence Terms

---

## 中文版

### 1. 你导出的作品

使用 AssetStudio 导出与交付的作品，**可以用于任何用途，包括商业用途**。免费版和商业授权没有区别，也不需要登录账号。

- **永久有效**：可以发行、销售、更新、移植和用于客户外包交付，之后不使用本软件也不受影响。
- **此前导出的作品同样适用**：旧文件里记录的 `non-commercial` 标记或到期日不再构成限制。
- **例外**：来自付费云端内容库的资产，以及包含或衍生自这些内容的导出成果，按第 3 条执行。
- **第三方权利**：你导入的素材、使用的模型服务和其他第三方内容，仍受各自条款约束。

### 2. 商业授权（按月 / 按年）

商业授权是一项订阅，用于使用付费云端内容。导出你自己的作品不需要它。

- **包含的权益**：按方案配置的每月点数额度、方案专属云端预设的使用权，以及点数价格折扣。
- **点数发放**：每月点数额度在付费周期内按月发放（付款时发首月，之后每满一个月发一次），未用完的点数不会过期。

### 3. 付费云端内容与点数（Credits）

- **付费云端内容仅限有效商业授权联网使用与导出**：所有付费档位（`plan`、`planFree`、`credits`）的云端预设与付费素材仅在商业授权有效期内、联网校验后方可在工坊内使用和导出，不支持离线使用或离线导出，也不在未持有有效商业授权时开放。
- **付费内容授权仅在订阅有效期内有效（永不永久）**：来自付费云端内容库的资产，以及**任何包含或衍生自付费云端内容的导出文件、场景包或引擎资源包**，其使用授权仅在商业授权订阅有效期内有效，第 1 条的永久使用权不适用于它们。导出文件的 `licenceUntil` 始终标注当前订阅到期日，而非 `perpetual`。
- **导出计量、云端记录与元数据标记**：包含付费云端内容的导出按商业授权方案的月度去重资产配额计量（同月重复导出同一资产版本不重复计数；超出月度配额后按方案定价消耗点数，并在导出前明示确认）。每次付费导出均由云端记录（账号、资产与版本、时间、导出目标、客户端版本），并在导出的 GLB 元数据与资源包清单中写入不可直接还原账号名的加密账号代码（`accountCode`）与订阅到期日。
- **点数不买断内容**：点数仅供有效商业授权订阅者按量解锁额外付费云端内容、支付超额导出或抵扣官方托管服务，**消耗点数不授予脱离订阅的永久使用权**。
- **解锁记录随账号保留**：用点数解锁过的付费云端内容会记录在你的账号下。商业授权到期或取消后，该内容暂停在工坊内使用；重新续订商业授权后自动恢复使用，**无需重复支付点数**。
- **已导出文件归用户所有**：你在有效商业授权期间已经导出到本机或游戏引擎中的成品文件脱离软件后续联网控制，但其法律上的使用期限仍受上述第 1 条（你的作品）与第 3 条（付费云端内容仅限订阅有效期内）约定约束。

### 4. 软件开源许可

AssetStudio 客户端软件按 Apache-2.0 开源；服务端与官方托管服务、云端内容及上述导出规则独立适用。

---

## English Version

### 1. What You Export

You may use what you export and deliver from AssetStudio **for any purpose, including commercial use**. This is the same on the Free plan and with a Commercial licence, and needs no account.

- **For good**: you may ship, sell, update, and port it, and deliver it to clients, whether or not you keep using AssetStudio.
- **Earlier exports are covered too**: a `non-commercial` mark or an end date recorded in older files no longer limits you.
- **Exception**: content from the paid cloud library, and any export containing or derived from it, follows Section 3.
- **Third-party rights**: assets you import, model services you use, and other third-party content remain subject to their own terms.

### 2. Commercial Licence (Monthly or Yearly)

The Commercial licence is a subscription for paid cloud content. You do not need it to export your own work.

- **Included**: the configured monthly credit allowance, access to plan-tier cloud presets, and a discount on credit prices.
- **Credits**: the allowance is granted monthly during the paid period (first on payment, then on each monthly anniversary) and unused credits do not expire.

### 3. Paid Cloud Content & Credits

- **Paid cloud content requires an active Commercial licence online**: all paid tiers (`plan`, `planFree`, and `credits`) of cloud presets and paid content are usable and exportable in AssetStudio only while your Commercial licence is active and the app can verify your entitlement online. They are never available offline or while unsubscribed.
- **Paid content is licensed only while subscribed (never perpetual)**: content from the paid cloud library, and **any exported file, scene bundle, or engine package containing or derived from it**, is licensed only while your Commercial subscription remains active. The permanent right in Section 1 does not apply to it. Exported paid files always record the subscription end date in `licenceUntil`, never `perpetual`.
- **Export metering, cloud logs, and metadata marks**: exports containing paid library content count against the plan's monthly quota of distinct paid assets (re-exporting the same asset version in the same month does not count again; exports beyond the quota cost credits at the plan's overage price with confirmation before export). Each paid export is recorded on the cloud (account, asset and version, time, target, and client version), and exported GLB metadata and bundle manifests carry an opaque keyed account code (`accountCode`) alongside the licence fields.
- **Credits do not buy content outright**: credits are an add-on for active Commercial subscribers to unlock credit-priced paid cloud content, pay overage export fees, or pay for hosted services. **Spending credits does not grant standalone access without an active Commercial licence.**
- **Unlocks stay on your account**: a credit unlock is remembered on your account. If your Commercial licence expires or is cancelled, the asset becomes unavailable in AssetStudio; when you renew, access resumes automatically **without paying credits a second time**.
- **Already-exported files stay on your machine**: finished files you already exported to disk or a game engine while subscribed are outside AssetStudio's technical reach, while your legal right to use them remains governed by Section 1 (your own work) and Section 3 (paid library content: while subscribed only).

### 4. Software Licence

The AssetStudio client is licensed under Apache-2.0. Hosted services, cloud content, and the export terms above are separate from the client software licence.
