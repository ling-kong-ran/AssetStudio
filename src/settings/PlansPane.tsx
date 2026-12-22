import { useState } from "react";
import { ExternalLink, RefreshCw } from "lucide-react";
import { apiJson, openExternalUrl, post } from "../coreApi";
import { formatDate, formatNumber, tc, useT } from "../i18n";
import {
  accountErrorText,
  creditPackTag,
  getWebsiteUrl,
  hostedPriceText,
  isCommercialStatus,
  openLicenceTerms,
  planPrice,
  planText,
  type CommercialStatus,
  type PlanEntry,
} from "./commercialTypes";
import {
  PaneHead,
  SettingsNotice,
  SettingsRow,
  SettingsSection,
  type NoticeTone,
} from "./shared";

interface PendingProduct {
  id: string;
  label: string;
  price: string;
}

interface CreatedOrder {
  orderNo: string;
  productName: string;
  amountUsd: number;
  channelName: string;
}

export default function PlansPane({
  status,
  onStatus,
  onRequireLogin,
}: {
  status: CommercialStatus | null;
  onStatus: (s: CommercialStatus) => void;
  onRequireLogin: (msg: string) => void;
}) {
  const t = useT();
  const [billingCycle, setBillingCycle] = useState<"monthly" | "yearly">("yearly");
  const [selected, setSelected] = useState<PendingProduct | null>(null);
  const [createdOrder, setCreatedOrder] = useState<CreatedOrder | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ tone: NoticeTone; text: string } | null>(null);

  if (!status) {
    return (
      <div className="sw-pane">
        <PaneHead title={t("方案与点数")} state={t("加载中…")} />
        <div className="sw-pane-body">
          <p className="sw-muted">{t("正在读取方案与点数…")}</p>
        </div>
      </div>
    );
  }

  const isCommercial = isCommercialStatus(status);
  const plans = (status.plans ?? []).filter((p) => p.enabled !== false);
  const hasYearly = plans.some((p) => Boolean(p.priceYearly || p.priceGlobalYearly || p.priceYearlyUsd));
  const hostedPrices = (status.hostedPrices ?? []).filter((h) => h.enabled !== false);
  const creditPacks = (status.creditPacks ?? []).filter((pk) => pk.enabled !== false);

  function pickProduct(prod: PendingProduct) {
    setNotice(null);
    setCreatedOrder(null);
    if (!status?.account.signedIn) {
      onRequireLogin(t("请先登录账号再购买"));
      return;
    }
    setSelected(prod);
  }

  async function submitOrder() {
    if (!selected) return;
    if (!status?.account.signedIn) {
      onRequireLogin(t("请先登录账号再购买"));
      return;
    }
    setBusy("order");
    setNotice(null);
    try {
      const res = await apiJson<{
        order: { orderNo: string; productName: string; amountUsd: number };
        channel: { id: string; name: string };
      }>("/production/commercial/account/orders", post({ product: selected.id }));
      setCreatedOrder({
        orderNo: res.order.orderNo,
        productName: tc(res.order.productName),
        amountUsd: res.order.amountUsd,
        channelName: res.channel.name,
      });
      setSelected(null);
      setNotice({
        tone: "success",
        text: t("已创建订单 {orderNo}（{product}，${amount}）。请通过「{channel}」付款，确认到账后点击「同步」。", {
          orderNo: res.order.orderNo,
          product: tc(res.order.productName),
          amount: String(res.order.amountUsd),
          channel: res.channel.name,
        }),
      });
    } catch (err) {
      setNotice({ tone: "error", text: accountErrorText(err) });
    } finally {
      setBusy(null);
    }
  }

  function openPage(open: () => Promise<void>) {
    open().catch((err) => setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) }));
  }

  async function syncAccount() {
    setBusy("sync");
    setNotice(null);
    try {
      const s = await apiJson<CommercialStatus>("/production/commercial/account/me");
      onStatus(s);
      setNotice({ tone: "success", text: t("已同步账号状态") });
    } catch (err) {
      setNotice({ tone: "error", text: accountErrorText(err) });
    } finally {
      setBusy(null);
    }
  }

  function isCurrentPlan(p: PlanEntry): boolean {
    if (p.id === "free") return !isCommercial;
    if (p.id === "commercial" || p.commercial) return isCommercial;
    return status?.plan === p.id;
  }

  function discountLabel(p: PlanEntry): string {
    const d = typeof p.creditDiscount === "number" ? p.creditDiscount : 1;
    if (d > 0 && d < 1) {
      return t("优惠 {pct}%", { pct: Math.round((1 - d) * 100) });
    }
    return t("原价");
  }

  function planOrderChoice(p: PlanEntry): PendingProduct {
    const useYearly = billingCycle === "yearly" && Boolean(p.priceYearly || p.priceGlobalYearly || p.priceYearlyUsd);
    const productId = p.id === "commercial" && useYearly ? "commercial_yearly" : p.id;
    const price = useYearly
      ? planPrice(p.priceYearly, p.priceGlobalYearly) ?? ""
      : planPrice(p.price, p.priceGlobal) ?? "";
    const cycleSuffix = useYearly ? t("年付") : t("月付");
    return {
      id: productId,
      label: `${planText(p, "name")} · ${cycleSuffix}`,
      price,
    };
  }

  const expiryText = status.planExpiresAt
    ? formatDate(status.planExpiresAt * 1000, { dateStyle: "medium" })
    : "";

  const commercialPlan = plans.find((p) => p.id === "commercial" || p.commercial);
  const nextAllowanceAmount = Number(
    status.nextAllowanceCredits ?? commercialPlan?.monthlyCredits ?? commercialPlan?.creditsGranted ?? 0,
  );
  const nextAllowanceText =
    isCommercial && status.nextAllowanceAt && nextAllowanceAmount > 0
      ? t("下次发放：{date} · {n} 点", {
          date: formatDate(status.nextAllowanceAt * 1000, { dateStyle: "medium" }),
          n: nextAllowanceAmount,
        })
      : null;
  const perpetualTarget = typeof commercialPlan?.perpetualAfterMonths === "number"
    ? commercialPlan.perpetualAfterMonths
    : 12;
  const paidMonths = Math.max(
    0,
    Number(status.commercialPaidMonths ?? status.cloud?.licence?.commercialPaidMonths ?? 0),
  );
  const isPerpetual = Boolean(
    status.commercialPerpetual ??
      status.cloud?.licence?.commercialPerpetual ??
      (perpetualTarget > 0 && paidMonths >= perpetualTarget),
  );

  const headLicenceSummary = isCommercial
    ? (expiryText ? t("商业授权 · 有效期至 {date}", { date: expiryText }) : t("商业授权"))
    : t("免费 · 仅限非商业");

  const licenceSummary = !isCommercial
    ? t("免费 · 仅限非商业")
    : isPerpetual
      ? (expiryText
        ? t("商业授权 · 有效期至 {date} · 期间导出的资产永久可商用", { date: expiryText })
        : t("商业授权 · 期间导出的资产永久可商用"))
      : perpetualTarget > 0
        ? (expiryText
          ? t("商业授权 · 有效期至 {date} · 已付费 {m} / {n} 个月", {
            date: expiryText,
            m: paidMonths,
            n: perpetualTarget,
          })
          : t("商业授权 · 已付费 {m} / {n} 个月", { m: paidMonths, n: perpetualTarget }))
        : headLicenceSummary;

  const stateLine = [
    headLicenceSummary,
    t("余额 {n} 点", { n: formatNumber(status.credits) }),
  ].join(" · ");

  return (
    <div className="sw-pane">
      <PaneHead
        title={t("方案与点数")}
        state={stateLine}
        actions={
          <button
            type="button"
            className="btn btn-quiet has-icon"
            onClick={() => openPage(() => openExternalUrl(getWebsiteUrl()))}
          >
            <ExternalLink className="i sm" />
            {t("访问官网")}
          </button>
        }
      />

      <div className="sw-pane-body">
        {notice && (
          <SettingsNotice
            tone={notice.tone}
            text={notice.text}
            action={
              createdOrder ? (
                <button
                  type="button"
                  className="btn btn-quiet has-icon act"
                  disabled={busy === "sync"}
                  onClick={() => void syncAccount()}
                >
                  <RefreshCw className="i sm" />
                  {t("同步")}
                </button>
              ) : undefined
            }
            onClose={() => setNotice(null)}
          />
        )}

        <SettingsSection title={t("当前状态")}>
          <SettingsRow label={t("授权状态")}>
            <div className="sw-inline-pair">
              <span className={isCommercial ? "tag ok sw-licence-tag" : "tag sw-licence-tag"}>{licenceSummary}</span>
              <span className="spacer" />
              <button
                type="button"
                className="btn btn-quiet has-icon"
                onClick={() => openPage(openLicenceTerms)}
              >
                <ExternalLink className="i sm" />
                {t("授权说明")}
              </button>
            </div>
          </SettingsRow>
          <SettingsRow
            label={t("可用点数")}
            help={
              <>
                {nextAllowanceText && <div className="sw-allowance-next">{nextAllowanceText}</div>}
                <div>{t("点数供商业授权订阅者解锁付费内容，不提供商业授权；使用自己的 API Key 不扣点数。")}</div>
              </>
            }
          >
            <span className="num">{formatNumber(status.credits)}</span>
          </SettingsRow>
          {isCommercial && status.paidExportQuota && status.paidExportQuota.limit > 0 && (
            <SettingsRow label={t("付费导出")}>
              <span className="num">
                {t("本月已导出 {used} / {limit} 个付费资产", {
                  used: status.paidExportQuota.used,
                  limit: status.paidExportQuota.limit,
                })}
              </span>
            </SettingsRow>
          )}
        </SettingsSection>

        {plans.length > 0 && (
          <SettingsSection
            title={t("方案对比")}
            actions={
              hasYearly ? (
                <div className="seg" role="tablist" aria-label={t("计费周期")}>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={billingCycle === "monthly"}
                    className={billingCycle === "monthly" ? "is-active" : undefined}
                    onClick={() => setBillingCycle("monthly")}
                  >
                    {t("按月")}
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={billingCycle === "yearly"}
                    className={billingCycle === "yearly" ? "is-active" : undefined}
                    onClick={() => setBillingCycle("yearly")}
                  >
                    {t("按年")}
                  </button>
                </div>
              ) : undefined
            }
          >
            <div className="sw-table-wrap">
              <table className="sw-table">
                <thead>
                  <tr>
                    <th scope="col">{t("项目", { _: "plans" })}</th>
                    {plans.map((p) => {
                      const current = isCurrentPlan(p);
                      return (
                        <th key={p.id} scope="col" className={current ? "is-current" : undefined}>
                          <div className="sw-plan-th">
                            <span>{planText(p, "name")}</span>
                            {current && <span className="tag ok">{t("当前")}</span>}
                          </div>
                        </th>
                      );
                    })}
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th scope="row">{t("商业使用")}</th>
                    {plans.map((p) => (
                      <td key={p.id} className={isCurrentPlan(p) ? "is-current" : undefined}>
                        {p.commercial ? t("允许商用") : t("仅限非商业")}
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <th scope="row">{t("退订之后")}</th>
                    {plans.map((p) => {
                      const perp = typeof p.perpetualAfterMonths === "number" ? p.perpetualAfterMonths : (p.commercial ? 12 : 0);
                      return (
                        <td key={p.id} className={isCurrentPlan(p) ? "is-current" : undefined}>
                          {!p.commercial ? (
                            <span className="dim">—</span>
                          ) : perp > 0 ? (
                            t("订满 {n} 个月后，已导出资产永久可商用", { n: perp })
                          ) : (
                            t("商业使用权随订阅结束")
                          )}
                        </td>
                      );
                    })}
                  </tr>
                  <tr>
                    <th scope="row">{t("每月点数")}</th>
                    {plans.map((p) => {
                      const mc = Number(p.monthlyCredits ?? p.creditsGranted ?? 0);
                      return (
                        <td key={p.id} className={isCurrentPlan(p) ? "is-current" : undefined}>
                          {mc > 0 ? <span className="num">{t("{n} 点 / 月", { n: formatNumber(mc) })}</span> : <span className="dim">—</span>}
                        </td>
                      );
                    })}
                  </tr>
                  <tr>
                    <th scope="row">{t("方案预设")}</th>
                    {plans.map((p) => (
                      <td key={p.id} className={isCurrentPlan(p) ? "is-current" : undefined}>
                        {p.planPresets ? t("含方案专属预设") : t("免费云端预设")}
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <th scope="row">{t("点数折扣")}</th>
                    {plans.map((p) => (
                      <td key={p.id} className={isCurrentPlan(p) ? "is-current" : undefined}>
                        {discountLabel(p)}
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <th scope="row">{t("价格")}</th>
                    {plans.map((p) => {
                      // Amounts come as numbers; the unit is this locale's, not the one typed into the plan data.
                      const usd = (n?: number | null) => (typeof n === "number" && n >= 0 ? `$${n}` : undefined);
                      const monthlyUsd = usd(p.priceUsd);
                      const yearlyUsd = p.priceYearlyUsd ? usd(p.priceYearlyUsd) : undefined;
                      const monthly = p.id === "free"
                        ? monthlyUsd ?? planPrice(p.price, p.priceGlobal) ?? "—"
                        : monthlyUsd ? t("{price} / 月", { price: monthlyUsd }) : planPrice(p.price, p.priceGlobal) ?? "—";
                      const yearly = yearlyUsd ? t("{price} / 年", { price: yearlyUsd }) : planPrice(p.priceYearly, p.priceGlobalYearly);
                      const showYearlyPrimary = billingCycle === "yearly" && Boolean(yearly);
                      return (
                        <td key={p.id} className={isCurrentPlan(p) ? "is-current" : undefined}>
                          <div className="sw-plan-price-cell">
                            <span className="num">{showYearlyPrimary ? yearly : monthly}</span>
                          </div>
                          {p.id === "free" ? (
                            <div className="sw-cell-sub">{t("全部本地功能")}</div>
                          ) : yearly ? (
                            <div className="sw-cell-sub">
                              {showYearlyPrimary
                                ? t("月付 {price}", { price: monthly })
                                : t("年付 {price}", { price: yearly })}
                            </div>
                          ) : null}
                        </td>
                      );
                    })}
                  </tr>
                  <tr className="sw-table-act-row">
                    <th scope="row" aria-label={t("操作")} />
                    {plans.map((p) => {
                      const current = isCurrentPlan(p);
                      const isFree = p.id === "free";
                      const choice = planOrderChoice(p);
                      const isPicked = selected?.id === choice.id;
                      // At most one primary button on the entire pane:
                      // when no order is pending, the single Commercial upgrade CTA is primary;
                      // once an order is selected, the footer "创建订单" button is the sole primary.
                      const btnClass = isPicked
                        ? "btn btn-secondary"
                        : !selected && !isCommercial && (p.featured || p.commercial)
                          ? "btn btn-primary"
                          : "btn btn-quiet";
                      return (
                        <td key={p.id} className={current ? "is-current" : undefined}>
                          {current ? (
                            <span className="dim">{t("当前方案")}</span>
                          ) : isFree ? (
                            <span className="dim">—</span>
                          ) : (
                            <button
                              type="button"
                              className={btnClass}
                              disabled={busy === "order"}
                              onClick={() => pickProduct(choice)}
                            >
                              {isPicked ? t("已选") : planText(p, "ctaLabel") || t("开通商业授权")}
                            </button>
                          )}
                        </td>
                      );
                    })}
                  </tr>
                </tbody>
              </table>
            </div>
          </SettingsSection>
        )}

        {creditPacks.length > 0 && (
          <SettingsSection
            title={t("点数包")}
            meta={t("点数供商业授权订阅者解锁付费内容")}
            actions={
              !isCommercial && commercialPlan ? (
                <button
                  type="button"
                  className="btn btn-quiet"
                  disabled={busy === "order"}
                  onClick={() => pickProduct(planOrderChoice(commercialPlan))}
                >
                  {planText(commercialPlan, "ctaLabel") || t("开通商业授权")}
                </button>
              ) : undefined
            }
          >
            <div className="sw-list">
              {creditPacks.map((pk) => {
                const price = planPrice(pk.price, pk.priceGlobal) ?? "";
                const isPicked = selected?.id === pk.id;
                return (
                  <div key={pk.id} className="sw-list-row">
                    <span className="sw-pack-pts num">{t("{n} 点", { n: formatNumber(pk.credits) })}</span>
                    <span className="sw-list-main">
                      <span className="sec">{creditPackTag(pk)}</span>
                    </span>
                    <span className="sw-list-trail">
                      <span className="num">{price}</span>
                      <button
                        type="button"
                        className={"btn " + (isPicked ? "btn-secondary" : "btn-quiet")}
                        disabled={busy === "order" || !isCommercial}
                        title={!isCommercial ? t("点数供商业授权订阅者解锁付费内容") : undefined}
                        onClick={() => {
                          if (!isCommercial) return;
                          pickProduct({
                            id: pk.id,
                            label: t("{n} 点", { n: formatNumber(pk.credits) }),
                            price,
                          });
                        }}
                      >
                        {isPicked ? t("已选") : t("购买")}
                      </button>
                    </span>
                  </div>
                );
              })}
            </div>
          </SettingsSection>
        )}

        {hostedPrices.length > 0 && (
          <SettingsSection
            title={t("云端托管服务价格")}
            meta={t("按次扣减点数；商业授权享点数折扣")}
          >
            <div className="sw-table-wrap">
              <table className="sw-table sw-table-compact">
                <thead>
                  <tr>
                    <th scope="col">{t("服务能力")}</th>
                    <th scope="col">{t("标准计费")}</th>
                  </tr>
                </thead>
                <tbody>
                  {hostedPrices.map((hp) => (
                    <tr key={hp.capability}>
                      <th scope="row">{hostedPriceText(hp, "name")}</th>
                      <td>
                        <span className="num">
                          {t("{n} 点 / {unit}", {
                            n: formatNumber(hp.credits),
                            unit: hostedPriceText(hp, "unit"),
                          })}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </SettingsSection>
        )}

        {(selected || createdOrder) && (
          <SettingsSection title={t("购买")}>
            {selected && (
              <SettingsRow
                label={t("已选项目")}
                help={t("提交后将生成订单号和付款渠道，付款完成后点击「同步」刷新权益。")}
              >
                <div className="sw-inline-pair">
                  <span>{selected.label}</span>
                  <span className="num dim">{selected.price}</span>
                  <span className="spacer" />
                  <button
                    type="button"
                    className="btn btn-quiet"
                    disabled={busy === "order"}
                    onClick={() => setSelected(null)}
                  >
                    {t("取消")}
                  </button>
                </div>
              </SettingsRow>
            )}
            {createdOrder && (
              <>
                <SettingsRow label={t("订单号")}>
                  <span className="mono">{createdOrder.orderNo}</span>
                </SettingsRow>
                <SettingsRow label={t("项目与金额")}>
                  <span className="sw-inline-pair">
                    <span>{createdOrder.productName}</span>
                    <span className="num">${createdOrder.amountUsd}</span>
                  </span>
                </SettingsRow>
                <SettingsRow label={t("付款渠道")}>
                  <div className="sw-inline-pair">
                    <span>{createdOrder.channelName}</span>
                    <span className="spacer" />
                    <button
                      type="button"
                      className="btn btn-quiet has-icon"
                      disabled={busy === "sync"}
                      onClick={() => void syncAccount()}
                    >
                      <RefreshCw className="i sm" />
                      {t("同步")}
                    </button>
                  </div>
                </SettingsRow>
              </>
            )}
          </SettingsSection>
        )}
      </div>

      {selected && (
        <div className="sw-pane-foot">
          <button
            type="button"
            className="btn btn-quiet"
            disabled={busy === "order"}
            onClick={() => setSelected(null)}
          >
            {t("取消")}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={busy === "order"}
            onClick={() => void submitOrder()}
          >
            {busy === "order" && <span className="spinner sm is-spinning" aria-hidden="true" />}
            {t("创建订单")}
          </button>
        </div>
      )}
    </div>
  );
}
