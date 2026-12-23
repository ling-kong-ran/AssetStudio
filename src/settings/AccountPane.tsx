import { useEffect, useState } from "react";
import { LogOut, Monitor, RefreshCw, ShieldCheck, WifiOff } from "lucide-react";
import { apiJson, errorCode, post } from "../coreApi";
import { formatDate, useT } from "../i18n";
import {
  accountErrorText,
  type AccountDevice,
  type CommercialStatus,
} from "./commercialTypes";
import {
  InlineConfirm,
  PaneHead,
  SettingsNotice,
  SettingsRow,
  SettingsSection,
  type NoticeTone,
} from "./shared";

type Field = "username" | "password" | "confirm" | "login" | "code" | "email" | "current" | "new";

function fieldOf(code: string | undefined): Field | null {
  if (code === "USERNAME_TAKEN" || code === "INVALID_USERNAME") return "username";
  if (code === "WEAK_PASSWORD") return "password";
  if (code === "CODE_INVALID" || code === "CODE_EXPIRED") return "code";
  if (code === "INVALID_EMAIL" || code === "EMAIL_TAKEN") return "email";
  return null;
}

export default function AccountPane({
  status,
  onStatus,
  initialNotice,
  onClearInitialNotice,
}: {
  status: CommercialStatus | null;
  onStatus: (s: CommercialStatus) => void;
  initialNotice?: { tone: NoticeTone; text: string } | null;
  onClearInitialNotice?: () => void;
}) {
  const t = useT();
  const signedIn = Boolean(status?.account.signedIn);
  const [mode, setMode] = useState<"login" | "register" | "reset">("login");
  const [busy, setBusy] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ tone: NoticeTone; text: string } | null>(null);
  const [invalid, setInvalid] = useState<Field | null>(null);

  // Logged-out auth fields
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [limitDevices, setLimitDevices] = useState<AccountDevice[] | null>(null);
  const [resetLogin, setResetLogin] = useState("");
  const [resetSent, setResetSent] = useState(false);
  const [resetCode, setResetCode] = useState("");
  const [resetNewPassword, setResetNewPassword] = useState("");

  // Logged-in inline editors
  const [editingEmail, setEditingEmail] = useState(false);
  const [email, setEmail] = useState("");
  const [emailSentTo, setEmailSentTo] = useState("");
  const [emailCode, setEmailCode] = useState("");

  const [editingPassword, setEditingPassword] = useState(false);
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");

  // Devices
  const [devices, setDevices] = useState<AccountDevice[] | null>(null);
  const [deviceLimit, setDeviceLimit] = useState<number | null>(null);
  const [confirmDeviceId, setConfirmDeviceId] = useState<string | null>(null);

  useEffect(() => {
    if (initialNotice) {
      setNotice(initialNotice);
      onClearInitialNotice?.();
    }
  }, [initialNotice, onClearInitialNotice]);

  async function run<T>(key: string, fn: () => Promise<T>, done?: (r: T) => void) {
    setBusy(key);
    setNotice(null);
    setInvalid(null);
    try {
      const result = await fn();
      done?.(result);
    } catch (err) {
      const code = errorCode(err);
      if (code === "DEVICE_LIMIT") {
        const listed = (err as { payload?: { devices?: AccountDevice[] } }).payload?.devices ?? [];
        setLimitDevices(listed);
        setNotice({
          tone: "warning",
          text: t("这个账号已在 {n} 台设备上登录。移除一台设备后即可在本机登录。", { n: listed.length }),
        });
      } else {
        setInvalid(fieldOf(code));
        setNotice({ tone: "error", text: accountErrorText(err) });
      }
      if (code === "AUTH_REQUIRED") {
        onStatus(await apiJson<CommercialStatus>("/production/commercial/status"));
      }
    } finally {
      setBusy(null);
    }
  }

  async function loadDevices(guard?: { cancelled: boolean }) {
    const res = await apiJson<{ devices: AccountDevice[]; limit: number }>("/production/commercial/account/devices");
    if (guard?.cancelled) return;
    setDevices(res.devices);
    setDeviceLimit(res.limit);
  }

  useEffect(() => {
    if (!signedIn) {
      setDevices(null);
      setDeviceLimit(null);
      setConfirmDeviceId(null);
      setEditingEmail(false);
      setEditingPassword(false);
      return;
    }
    const guard = { cancelled: false };
    void loadDevices(guard).catch((err) => {
      if (!guard.cancelled) {
        setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
      }
    });
    return () => {
      guard.cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [signedIn, status?.account.accountId]);

  function signedInNow(s: CommercialStatus, dev?: { devices: AccountDevice[]; limit: number } | null) {
    setPassword("");
    setConfirm("");
    setLimitDevices(null);
    if (dev) {
      setDevices(dev.devices);
      setDeviceLimit(dev.limit);
    }
    onStatus(s);
    setNotice({ tone: "success", text: t("已登录：{name}", { name: s.account.username || s.account.displayName }) });
  }

  function submitAuth(replaceDeviceId?: string) {
    if (mode === "register" && password !== confirm) {
      setInvalid("confirm");
      setNotice({ tone: "error", text: t("两次输入的密码不一致") });
      return;
    }
    const route = mode === "register" ? "/production/commercial/account/register" : "/production/commercial/account/login";
    void run(
      "auth",
      async () => {
        const s = await apiJson<CommercialStatus>(route, post({ username: username.trim(), password, replaceDeviceId }));
        // Fetch devices before switching so the current device appears without flashing an empty list.
        const dev = await apiJson<{ devices: AccountDevice[]; limit: number }>("/production/commercial/account/devices").catch(() => null);
        return { s, dev };
      },
      ({ s, dev }) => signedInNow(s, dev),
    );
  }

  function switchMode(next: "login" | "register" | "reset") {
    setMode(next);
    setNotice(null);
    setInvalid(null);
    setLimitDevices(null);
  }

  if (!status) {
    return (
      <div className="sw-pane">
        <PaneHead title={t("账号")} state={t("加载中…")} />
        <div className="sw-pane-body">
          <p className="sw-muted">{t("正在读取账号状态…")}</p>
        </div>
      </div>
    );
  }

  if (!signedIn) {
    const cloud = status.cloud;
    const canSubmitAuth = mode === "register"
      ? Boolean(username.trim() && password && confirm)
      : Boolean(username.trim() && password);
    const canSubmitReset = resetSent
      ? Boolean(resetLogin.trim() && resetCode.trim() && resetNewPassword)
      : Boolean(resetLogin.trim());

    return (
      <div className="sw-pane">
        <PaneHead
          title={t("账号")}
          state={cloud && !cloud.configured ? t("没有配置账号服务地址") : t("未登录")}
        />
        <div className="sw-pane-body">
          {cloud && !cloud.configured && (
            <SettingsNotice tone="warning" text={t("没有配置账号服务地址")} />
          )}
          {notice && <SettingsNotice tone={notice.tone} text={notice.text} onClose={() => setNotice(null)} />}

          {mode !== "reset" ? (
            <form
              id="sw-account-form"
              onSubmit={(e) => {
                e.preventDefault();
                submitAuth();
              }}
            >
              <SettingsSection title={mode === "register" ? t("注册账号") : t("登录账号")}>
                <SettingsRow
                  label={t("用户名")}
                  htmlFor="acct-username"
                  help={mode === "register" ? t("3–32 个字符：字母、数字、_ . -") : undefined}
                >
                  <span className={"input sw-field-md" + (invalid === "username" ? " is-invalid" : "")}>
                    <input
                      id="acct-username"
                      type="text"
                      value={username}
                      autoComplete="username"
                      maxLength={32}
                      spellCheck={false}
                      aria-invalid={invalid === "username" || undefined}
                      onChange={(e) => setUsername(e.target.value)}
                    />
                  </span>
                </SettingsRow>
                <SettingsRow
                  label={t("密码")}
                  htmlFor="acct-password"
                  help={mode === "register" ? t("至少 8 个字符") : undefined}
                >
                  <span className={"input sw-field-md" + (invalid === "password" ? " is-invalid" : "")}>
                    <input
                      id="acct-password"
                      type="password"
                      value={password}
                      autoComplete={mode === "register" ? "new-password" : "current-password"}
                      maxLength={256}
                      spellCheck={false}
                      aria-invalid={invalid === "password" || undefined}
                      onChange={(e) => setPassword(e.target.value)}
                    />
                  </span>
                </SettingsRow>
                {mode === "register" && (
                  <SettingsRow label={t("确认密码")} htmlFor="acct-confirm">
                    <span className={"input sw-field-md" + (invalid === "confirm" ? " is-invalid" : "")}>
                      <input
                        id="acct-confirm"
                        type="password"
                        value={confirm}
                        autoComplete="new-password"
                        maxLength={256}
                        spellCheck={false}
                        aria-invalid={invalid === "confirm" || undefined}
                        onChange={(e) => setConfirm(e.target.value)}
                      />
                    </span>
                  </SettingsRow>
                )}
              </SettingsSection>
              <div className="sw-text-links">
                {mode === "login" ? (
                  <>
                    <button type="button" className="btn btn-quiet" onClick={() => switchMode("register")}>
                      {t("没有账号？注册")}
                    </button>
                    <button type="button" className="btn btn-quiet" onClick={() => switchMode("reset")}>
                      {t("忘记密码")}
                    </button>
                  </>
                ) : (
                  <button type="button" className="btn btn-quiet" onClick={() => switchMode("login")}>
                    {t("已有账号？返回登录")}
                  </button>
                )}
              </div>
            </form>
          ) : (
            <form
              id="sw-account-form"
              onSubmit={(e) => {
                e.preventDefault();
                if (!resetSent) {
                  void run(
                    "reset",
                    () => apiJson<{ message: string }>("/production/commercial/account/password/reset/start", post({ login: resetLogin.trim() })),
                    () => {
                      setResetSent(true);
                      setNotice({ tone: "info", text: t("如果该账号绑定了邮箱，验证码已发送到绑定的邮箱") });
                    },
                  );
                } else {
                  void run(
                    "reset",
                    () =>
                      apiJson(
                        "/production/commercial/account/password/reset/confirm",
                        post({ login: resetLogin.trim(), code: resetCode.trim(), newPassword: resetNewPassword }),
                      ),
                    () => {
                      setResetSent(false);
                      setResetCode("");
                      setResetNewPassword("");
                      setMode("login");
                      setUsername(resetLogin.includes("@") ? "" : resetLogin.trim());
                      setNotice({ tone: "success", text: t("密码已重置，请用新密码登录") });
                    },
                  );
                }
              }}
            >
              <SettingsSection title={t("重置密码")}>
                <SettingsRow
                  label={t("用户名或绑定的邮箱")}
                  htmlFor="acct-reset-login"
                  help={t("只有绑定了邮箱的账号可以自助重置密码；没有绑定邮箱请联系客服。")}
                >
                  <span className={"input sw-field-md" + (invalid === "login" ? " is-invalid" : "")}>
                    <input
                      id="acct-reset-login"
                      type="text"
                      value={resetLogin}
                      autoComplete="username"
                      maxLength={254}
                      spellCheck={false}
                      aria-invalid={invalid === "login" || undefined}
                      onChange={(e) => setResetLogin(e.target.value)}
                    />
                  </span>
                </SettingsRow>
                {resetSent && (
                  <>
                    <SettingsRow label={t("邮箱验证码")} htmlFor="acct-reset-code">
                      <span className={"input sw-field-sm" + (invalid === "code" ? " is-invalid" : "")}>
                        <input
                          id="acct-reset-code"
                          type="text"
                          value={resetCode}
                          inputMode="numeric"
                          autoComplete="one-time-code"
                          maxLength={6}
                          spellCheck={false}
                          aria-invalid={invalid === "code" || undefined}
                          onChange={(e) => setResetCode(e.target.value)}
                        />
                      </span>
                      <button
                        type="button"
                        className="btn btn-quiet"
                        onClick={() => {
                          setResetSent(false);
                          setResetCode("");
                        }}
                      >
                        {t("重新获取验证码")}
                      </button>
                    </SettingsRow>
                    <SettingsRow label={t("新密码")} htmlFor="acct-reset-new" help={t("至少 8 个字符")}>
                      <span className={"input sw-field-md" + (invalid === "password" ? " is-invalid" : "")}>
                        <input
                          id="acct-reset-new"
                          type="password"
                          value={resetNewPassword}
                          autoComplete="new-password"
                          maxLength={256}
                          spellCheck={false}
                          aria-invalid={invalid === "password" || undefined}
                          onChange={(e) => setResetNewPassword(e.target.value)}
                        />
                      </span>
                    </SettingsRow>
                  </>
                )}
              </SettingsSection>
              <div className="sw-text-links">
                <button type="button" className="btn btn-quiet" onClick={() => switchMode("login")}>
                  {t("返回登录")}
                </button>
              </div>
            </form>
          )}

          {limitDevices && (
            <SettingsSection title={t("已登录的设备")} count={limitDevices.length}>
              <div className="sw-list" aria-label={t("已登录的设备")}>
                {limitDevices.map((d) => (
                  <div key={d.id} className="sw-list-row">
                    <Monitor className="i sm sw-row-ico" aria-hidden="true" />
                    <span className="sw-list-main">
                      <span className="trunc">{d.name || t("未命名设备")}</span>
                      {d.platform && <span className="sw-list-meta">{d.platform}</span>}
                    </span>
                    <span className="sw-list-trail">
                      <span className="sw-list-meta">{formatDate(d.lastSeenAt * 1000, { dateStyle: "medium" })}</span>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        disabled={busy === "auth"}
                        onClick={() => submitAuth(d.id)}
                      >
                        {t("移除并在本机登录")}
                      </button>
                    </span>
                  </div>
                ))}
              </div>
            </SettingsSection>
          )}
        </div>

        <div className="sw-pane-foot">
          {mode !== "reset" ? (
            <button
              type="submit"
              form="sw-account-form"
              className="btn btn-primary"
              disabled={busy === "auth" || !canSubmitAuth}
            >
              {busy === "auth" && <span className="spinner sm is-spinning" aria-hidden="true" />}
              {mode === "register" ? t("注册并登录") : t("登录")}
            </button>
          ) : (
            <button
              type="submit"
              form="sw-account-form"
              className="btn btn-primary"
              disabled={busy === "reset" || !canSubmitReset}
            >
              {busy === "reset" && <span className="spinner sm is-spinning" aria-hidden="true" />}
              {resetSent ? t("重置密码") : t("发送验证码")}
            </button>
          )}
        </div>
      </div>
    );
  }

  const acct = status.account;
  const licence = status.cloud?.licence;
  const offline = status.cloud?.offline;
  const stateLine = [
    acct.username || acct.displayName,
    acct.emailVerified ? t("邮箱已验证") : t("未绑定邮箱"),
    offline ? t("离线") : "",
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <div className="sw-pane">
      <PaneHead
        title={t("账号")}
        state={stateLine}
        actions={
          <button
            type="button"
            className="btn btn-quiet has-icon"
            disabled={busy === "sync"}
            onClick={() =>
              void run("sync", () => apiJson<CommercialStatus>("/production/commercial/account/me"), (s) => {
                onStatus(s);
                setNotice(
                  s.sessionEnded
                    ? { tone: "error", text: t("登录已失效，请重新登录") }
                    : s.cloud?.offline
                      ? { tone: "warning", text: t("无法连接账号服务，请检查网络后重试") }
                      : { tone: "success", text: t("已同步账号状态") },
                );
                void loadDevices().catch((err) => {
                  setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
                });
              })
            }
          >
            <RefreshCw className="i sm" />
            {t("同步")}
          </button>
        }
      />

      <div className="sw-pane-body">
        {offline && licence?.valid && licence.notAfter && (
          <div className="banner warning sw-notice">
            <WifiOff className="i sm" />
            <span className="sw-notice-text">
              {t("离线中：商业授权按本机凭证使用，有效期至 {date}。联网后自动续期。", {
                date: formatDate(licence.notAfter * 1000, { dateStyle: "medium" }),
              })}
            </span>
          </div>
        )}
        {licence && !licence.valid && (
          <div className="banner error sw-notice">
            <ShieldCheck className="i sm" />
            <span className="sw-notice-text">
              {licence.problem === "expired"
                ? t("本机授权已过期，请联网后点击「同步」。期间按免费版使用。")
                : licence.problem === "clock"
                  ? t("系统时间早于上次使用时间，本机授权暂不可用。请校准系统时间后同步。")
                  : t("本机授权无效，请联网后点击「同步」。期间按免费版使用。")}
            </span>
          </div>
        )}
        {notice && <SettingsNotice tone={notice.tone} text={notice.text} onClose={() => setNotice(null)} />}

        <SettingsSection title={t("账号信息")}>
          <SettingsRow label={t("用户名")}>
            <span>{acct.username || acct.displayName}</span>
          </SettingsRow>

          <SettingsRow
            label={t("邮箱")}
            top={editingEmail}
            help={
              editingEmail
                ? status?.subscriptionOpen ? t("绑定邮箱后可以自助重置密码，首次绑定赠送 50 点。") : t("绑定邮箱后可以自助重置密码。")
                : undefined
            }
          >
            {!editingEmail ? (
              <div className="sw-inline-pair">
                {acct.emailVerified ? (
                  <>
                    <span className="trunc" title={acct.email}>{acct.email}</span>
                    <span className="tag ok">{t("已验证")}</span>
                  </>
                ) : (
                  <span className="dim">{t("未绑定")}</span>
                )}
                <span className="spacer" />
                <button
                  type="button"
                  className="btn btn-quiet"
                  onClick={() => {
                    setEditingEmail(true);
                    setEmail(acct.emailVerified ? acct.email : "");
                    setEmailSentTo("");
                    setEmailCode("");
                  }}
                >
                  {acct.emailVerified ? t("更换") : t("绑定", { _: "account" })}
                </button>
              </div>
            ) : (
              <form
                className="sw-expand-form"
                onSubmit={(e) => {
                  e.preventDefault();
                  if (!emailSentTo) {
                    void run(
                      "email",
                      () => apiJson<{ sentTo: string }>("/production/commercial/account/email/bind/start", post({ email: email.trim() })),
                      (r) => {
                        setEmailSentTo(r.sentTo);
                        setNotice({ tone: "info", text: t("验证码已发送到 {email}，10 分钟内有效", { email: r.sentTo }) });
                      },
                    );
                  } else {
                    void run(
                      "email",
                      () => apiJson<CommercialStatus>("/production/commercial/account/email/bind/confirm", post({ code: emailCode.trim() })),
                      (s) => {
                        onStatus(s);
                        setEmailSentTo("");
                        setEmailCode("");
                        setEditingEmail(false);
                        setNotice({ tone: "success", text: t("邮箱已绑定") });
                      },
                    );
                  }
                }}
              >
                <div className="sw-expand-line">
                  <span className={"input fill" + (invalid === "email" ? " is-invalid" : "")}>
                    <input
                      id="acct-email"
                      type="email"
                      value={email}
                      placeholder={t("输入邮箱地址")}
                      autoComplete="email"
                      inputMode="email"
                      maxLength={254}
                      spellCheck={false}
                      aria-label={t("邮箱")}
                      aria-invalid={invalid === "email" || undefined}
                      onChange={(e) => {
                        setEmail(e.target.value);
                        setEmailSentTo("");
                      }}
                    />
                  </span>
                  {!emailSentTo && (
                    <>
                      <button
                        type="submit"
                        className="btn btn-secondary"
                        disabled={busy === "email" || !email.trim()}
                      >
                        {busy === "email" && <span className="spinner sm is-spinning" aria-hidden="true" />}
                        {t("发送验证码")}
                      </button>
                      <button
                        type="button"
                        className="btn btn-quiet"
                        onClick={() => {
                          setEditingEmail(false);
                          setEmailSentTo("");
                          setEmailCode("");
                        }}
                      >
                        {t("取消")}
                      </button>
                    </>
                  )}
                </div>
                {emailSentTo && (
                  <div className="sw-expand-line">
                    <span className={"input sw-field-sm" + (invalid === "code" ? " is-invalid" : "")}>
                      <input
                        id="acct-email-code"
                        type="text"
                        value={emailCode}
                        placeholder={t("6 位验证码")}
                        inputMode="numeric"
                        autoComplete="one-time-code"
                        maxLength={6}
                        spellCheck={false}
                        aria-label={t("邮箱验证码")}
                        aria-invalid={invalid === "code" || undefined}
                        onChange={(e) => setEmailCode(e.target.value)}
                      />
                    </span>
                    <button
                      type="submit"
                      className="btn btn-secondary"
                      disabled={busy === "email" || emailCode.trim().length < 6}
                    >
                      {busy === "email" && <span className="spinner sm is-spinning" aria-hidden="true" />}
                      {t("确认")}
                    </button>
                    <button
                      type="button"
                      className="btn btn-quiet"
                      disabled={busy === "email"}
                      onClick={() => {
                        setEmailSentTo("");
                        setEmailCode("");
                      }}
                    >
                      {t("重新获取验证码")}
                    </button>
                    <button
                      type="button"
                      className="btn btn-quiet"
                      onClick={() => {
                        setEditingEmail(false);
                        setEmailSentTo("");
                        setEmailCode("");
                      }}
                    >
                      {t("取消")}
                    </button>
                  </div>
                )}
              </form>
            )}
          </SettingsRow>

          <SettingsRow label={t("密码")} top={editingPassword}>
            {!editingPassword ? (
              <div className="sw-inline-pair">
                <span className="dim">••••••••</span>
                <span className="spacer" />
                <button
                  type="button"
                  className="btn btn-quiet"
                  onClick={() => {
                    setEditingPassword(true);
                    setCurrentPassword("");
                    setNewPassword("");
                  }}
                >
                  {t("修改")}
                </button>
              </div>
            ) : (
              <form
                className="sw-expand-form"
                onSubmit={(e) => {
                  e.preventDefault();
                  void run(
                    "password",
                    () =>
                      apiJson<CommercialStatus>(
                        "/production/commercial/account/password/change",
                        post({ currentPassword, newPassword }),
                      ),
                    (s) => {
                      onStatus(s);
                      setCurrentPassword("");
                      setNewPassword("");
                      setEditingPassword(false);
                      setNotice({ tone: "success", text: t("密码已修改，其他设备需要重新登录") });
                    },
                  );
                }}
              >
                <span className="input sw-field-md">
                  <input
                    id="acct-current"
                    type="password"
                    value={currentPassword}
                    placeholder={t("当前密码")}
                    autoComplete="current-password"
                    aria-label={t("当前密码")}
                    onChange={(e) => setCurrentPassword(e.target.value)}
                  />
                </span>
                <span className={"input sw-field-md" + (invalid === "password" ? " is-invalid" : "")}>
                  <input
                    id="acct-new"
                    type="password"
                    value={newPassword}
                    placeholder={t("新密码（至少 8 个字符）")}
                    autoComplete="new-password"
                    aria-label={t("新密码")}
                    aria-invalid={invalid === "password" || undefined}
                    onChange={(e) => setNewPassword(e.target.value)}
                  />
                </span>
                <div className="sw-expand-actions">
                  <button
                    type="submit"
                    className="btn btn-secondary"
                    disabled={busy === "password" || !currentPassword || !newPassword}
                  >
                    {busy === "password" && <span className="spinner sm is-spinning" aria-hidden="true" />}
                    {t("确认")}
                  </button>
                  <button
                    type="button"
                    className="btn btn-quiet"
                    onClick={() => {
                      setEditingPassword(false);
                      setCurrentPassword("");
                      setNewPassword("");
                    }}
                  >
                    {t("取消")}
                  </button>
                </div>
              </form>
            )}
          </SettingsRow>
        </SettingsSection>

        <SettingsSection
          title={t("设备")}
          count={deviceLimit !== null && devices !== null ? `${devices.length}/${deviceLimit}` : undefined}
        >
          <div className="sw-list sw-devices" aria-label={t("设备")}>
            {devices !== null && devices.length === 0 && (
              <div className="sw-empty-line">{t("暂无设备信息")}</div>
            )}
            {(devices ?? []).map((d) => {
              const confirming = confirmDeviceId === d.id;
              return (
                <div key={d.id} className="sw-list-row">
                  <Monitor className="i sm sw-row-ico" aria-hidden="true" />
                  <span className="sw-list-main">
                    <span className="trunc" title={d.name || t("未命名设备")}>
                      {d.name || t("未命名设备")}
                    </span>
                    {d.platform && <span className="sw-list-meta">{d.platform}</span>}
                    <span className="sw-list-meta">
                      {formatDate(d.lastSeenAt * 1000, { dateStyle: "medium" })}
                    </span>
                  </span>
                  <span className="sw-list-trail">
                    {d.current ? (
                      <span className="tag ok">{t("本机")}</span>
                    ) : confirming ? (
                      <InlineConfirm
                        message={t("移除后该设备需要重新登录")}
                        confirmLabel={t("确认")}
                        busy={busy === "device:" + d.id}
                        onCancel={() => setConfirmDeviceId(null)}
                        onConfirm={() =>
                          void run(
                            "device:" + d.id,
                            () =>
                              apiJson<{ current: boolean; status: CommercialStatus }>(
                                "/production/commercial/account/devices/" + encodeURIComponent(d.id),
                                { method: "DELETE" },
                              ),
                            (r) => {
                              setConfirmDeviceId(null);
                              if (r.current) onStatus(r.status);
                              else void loadDevices();
                              setNotice({ tone: "success", text: t("设备已移除") });
                            },
                          )
                        }
                      />
                    ) : (
                      <button
                        type="button"
                        className="btn sw-btn-danger-quiet"
                        disabled={busy === "device:" + d.id}
                        onClick={() => setConfirmDeviceId(d.id)}
                      >
                        {t("移除")}
                      </button>
                    )}
                  </span>
                </div>
              );
            })}
          </div>
        </SettingsSection>

        <div className="sw-logout-bar">
          <button
            type="button"
            className="btn btn-quiet has-icon"
            disabled={busy === "logout"}
            onClick={() =>
              void run("logout", () => apiJson<CommercialStatus>("/production/commercial/account/logout", post({})), (s) => {
                setMode("login");
                onStatus(s);
                setNotice({ tone: "info", text: t("已退出登录。本地作品和设置不受影响。") });
              })
            }
          >
            <LogOut className="i sm" />
            {t("退出登录")}
          </button>
        </div>
      </div>
    </div>
  );
}
