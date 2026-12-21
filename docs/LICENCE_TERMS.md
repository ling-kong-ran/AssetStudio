# AssetStudio 授权说明（草案） / AssetStudio Licence Terms (Draft)

> **草案声明 / Draft Notice**
> 本文档为产品授权条款的**简明草案**，仅供项目负责人交由律师审阅与定稿，**不构成法律意见**。
> This document is a **plain-language draft** prepared for review by the owner's legal counsel. **It is not legal advice.**

---

## 中文版

### 1. 免费版（非商业使用）

使用免费版（无论是否登录账号）时，可以使用 AssetStudio 的全部本地功能与已开放的免费内容，但**所有导出与交付的资产仅限非商业使用**。

- **允许的非商业用途**：个人学习、练习、教学演示、个人非盈利项目、游戏比赛或未对外发售与变现的原型验证。
- **不允许的用途**：将免费版导出的资产直接或间接用于商业发行、付费销售、含内购/广告/赞助变现的游戏或应用、客户外包交付，或用于以盈利为目的的商业产品中。
- **导出标记**：免费版导出与交付的文件在元数据与清单中记录 `non-commercial` 标记；软件不阻断导出、不加水印、不降低导出质量。

### 2. 商业授权（按月 / 按年）

在商业授权有效期内，你获得将导出与交付的资产用于**商业项目**的权利：

- **允许的商业用途**：可用于公开发行、销售或通过任何方式变现的游戏、互动内容、影视项目及商业外包交付。
- **商业使用权随订阅存续**：商业使用权在商业授权有效期内有效。授权到期或退订后，除下一条针对用户原创作品的情形外，使用本软件导出的资产不得继续用于商业用途，包括已发布作品中的继续销售。
- **订满 12 个月后永久保留（仅限用户原创作品）**：累计付费满 12 个月（按年订阅在付款时即满足）后，授权有效期内导出的**用户原创作品**可永久用于商业用途，之后退订也不受影响；退订之后新导出的资产仍按免费版规则，仅限非商业使用。**此项永久保留规则仅适用于用户自己的原创作品，不适用于来自付费云端内容库的资产及包含该内容的导出成果。**
- **其他方案权益**：按方案配置包含每月点数额度、方案专属云端预设使用权，以及点数价格折扣。每月点数额度在付费周期内按月发放（付款时发首月，之后每满一个月发一次），未用完的点数不会过期。
- **重新导出**：此前使用免费版导出的作品，在开通商业授权后重新导出，导出文件将写入 `commercial` 商业授权标记。

### 3. 付费云端内容与点数（Credits）

- **付费云端内容仅限有效商业授权联网使用与导出**：所有付费档位（`plan`、`planFree`、`credits`）的云端预设与付费素材仅在商业授权有效期内、联网校验后方可在工坊内使用和导出，不支持离线使用或离线导出，也不在未持有有效商业授权时开放。
- **付费内容授权仅在订阅有效期内有效（永不永久）**：来自付费云端内容库的资产，以及**任何包含或衍生自付费云端内容的导出文件、场景包或引擎资源包**，其使用授权仅在商业授权订阅有效期内有效，不会因累计付费满 12 个月而转为永久授权。导出文件的 `licenceUntil` 始终标注当前订阅到期日，而非 `perpetual`。
- **导出计量、云端记录与元数据标记**：包含付费云端内容的导出按商业授权方案的月度去重资产配额计量（同月重复导出同一资产版本不重复计数；超出月度配额后按方案定价消耗点数，并在导出前明示确认）。每次付费导出均由云端记录（账号、资产与版本、时间、导出目标、客户端版本），并在导出的 GLB 元数据与资源包清单中写入不可直接还原账号名的加密账号代码（`accountCode`）与订阅到期日。
- **点数不买断内容，也不等于商业授权**：点数仅供有效商业授权订阅者按量解锁额外付费云端内容、支付超额导出或抵扣官方托管服务，**消耗点数不授予脱离订阅的永久使用权，也不授予商业使用许可**。
- **解锁记录随账号保留**：用点数解锁过的付费云端内容会记录在你的账号下。商业授权到期或取消后，该内容暂停在工坊内使用；重新续订商业授权后自动恢复使用，**无需重复支付点数**。
- **已导出文件归用户所有**：你在有效商业授权期间已经导出到本机或游戏引擎中的成品文件脱离软件后续联网控制，但其法律上的使用期限仍受上述第 2 条（原创作品）与第 3 条（付费云端内容仅限订阅有效期内）约定约束。

### 4. 软件开源许可

AssetStudio 客户端软件按 Apache-2.0 开源；服务端与官方托管服务、云端内容及上述资产授权规则独立适用。

---

## English Version

### 1. Free Plan (Non-Commercial Use Only)

With the Free plan (whether signed in or not), you may use every local feature of AssetStudio and available free presets, **strictly for non-commercial use**.

- **Permitted non-commercial uses**: personal learning, study, classroom demonstrations, personal hobby projects, game jams, and prototypes that are not sold or monetised.
- **Not permitted**: using Free-plan exports directly or indirectly in commercial releases, paid products, ad-supported / in-app-purchase / sponsored games or apps, paid client work, or any revenue-generating commercial project.
- **Export metadata**: exports and deliveries made without a Commercial licence record `non-commercial` in file metadata and package manifests. AssetStudio does not block exports, add watermarks, or degrade output quality.

### 2. Commercial Licence (Monthly or Yearly)

While your Commercial licence is active, you are licensed to use what you export and deliver from AssetStudio in **commercial projects**:

- **Permitted commercial uses**: shipping, selling, or monetising games, interactive applications, media projects, and client deliverables.
- **Commercial rights last while the licence is active**: when the Commercial licence expires or is cancelled, assets exported with AssetStudio may no longer be used commercially, including continued sale of a released title, except as set out in the next point for your own original creations.
- **Perpetual after 12 paid months (your own creations only)**: once you have paid for 12 months in total (a yearly subscription qualifies on payment), **your own original creations** exported while the licence was active stay licensed for commercial use permanently, even after you cancel. Assets exported after cancellation fall under the Free plan: non-commercial use only. **This 12-month permanence rule applies to your own creations only; it does not apply to content from the paid cloud library or anything containing it.**
- **Plan benefits**: includes the configured monthly credit allowance, access to plan-tier cloud presets, and a discount on credit prices. The credit allowance is granted monthly during the paid period (first on payment, then on each monthly anniversary) and unused credits do not expire.
- **Re-exporting**: projects created or exported under the Free plan can be re-exported after purchasing a Commercial licence to write the `commercial` mark.

### 3. Paid Cloud Content & Credits

- **Paid cloud content requires an active Commercial licence online**: all paid tiers (`plan`, `planFree`, and `credits`) of cloud presets and paid content are usable and exportable in AssetStudio only while your Commercial licence is active and the app can verify your entitlement online. They are never available offline or while unsubscribed.
- **Paid content is licensed only while subscribed (never perpetual)**: content from the paid cloud library, and **any exported file, scene bundle, or engine package containing or derived from it**, is licensed only while your Commercial subscription remains active. It never becomes perpetual, even after 12 paid months. Exported paid files always record the subscription end date in `licenceUntil`, never `perpetual`.
- **Export metering, cloud logs, and metadata marks**: exports containing paid library content count against the plan's monthly quota of distinct paid assets (re-exporting the same asset version in the same month does not count again; exports beyond the quota cost credits at the plan's overage price with confirmation before export). Each paid export is recorded on the cloud (account, asset and version, time, target, and client version), and exported GLB metadata and bundle manifests carry an opaque keyed account code (`accountCode`) alongside the licence fields.
- **Credits do not buy content outright and do not grant a Commercial licence**: credits are an add-on for active Commercial subscribers to unlock credit-priced paid cloud content, pay overage export fees, or pay for hosted services. **Spending credits does not grant standalone access without an active Commercial licence, and does not grant a commercial export licence.**
- **Unlocks stay on your account**: a credit unlock is remembered on your account. If your Commercial licence expires or is cancelled, the asset becomes unavailable in AssetStudio; when you renew, access resumes automatically **without paying credits a second time**.
- **Already-exported files stay on your machine**: finished files you already exported to disk or a game engine while subscribed are outside AssetStudio's technical reach, while your legal right to use them remains governed by Section 2 (your own creations) and Section 3 (paid library content: while subscribed only).

### 4. Software Licence

The AssetStudio client is licensed under Apache-2.0. Hosted services, cloud content, and the commercial export terms above are separate from the client software licence.
