"""Tests for monthly credit allowance grants (monthly, yearly, late sync, concurrency, refunds, stacking, plan edits).

All tests use a controllable clock — no sleeping.
"""
from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
from pathlib import Path

from core_daemon import cloud_accounts, cloud_client, cloud_db, commercial
from core_daemon.store import Store
from cloud_fixture import cloud, served_cloud, sign_in  # noqa: F401


def _utc(year: int, month: int, day: int, hour: int = 12) -> int:
    return int(datetime(year, month, day, hour, 0, 0, tzinfo=timezone.utc).timestamp())


def _install_clock(monkeypatch, start_ts: int):
    now = [int(start_ts)]
    monkeypatch.setattr(cloud_accounts, "_now", lambda: now[0])
    return now


def _order_and_pay(cloud_inst, user: dict, product: str) -> dict:
    order = cloud_inst.client.post("/cloud/account/orders", json={"product": product}, headers=cloud_inst.auth(user)).json()["order"]
    res = cloud_inst.client.post(f"/ops/orders/{order['orderNo']}/status", json={"status": "paid"}, headers=cloud_inst.ops)
    assert res.status_code == 200, res.text
    return res.json()["order"]


def _allowance_entries(cloud_inst, account_id: str) -> list[dict]:
    rows = cloud_db.read(cloud_inst.store).execute(
        "SELECT * FROM ledger WHERE account_id = ? AND ref LIKE 'allowance:%' ORDER BY rowid ASC",
        (account_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def test_monthly_order_grants_once_and_operator_grant_gives_nothing(cloud, monkeypatch) -> None:
    clock = _install_clock(monkeypatch, _utc(2026, 1, 15))
    user = cloud.register("monthly_u")
    account_id = user["account"]["id"]

    # Free user has no nextAllowanceAt
    me0 = cloud.client.get("/cloud/account/me", headers=cloud.auth(user)).json()
    assert me0["account"]["credits"] == 0
    assert me0["account"]["nextAllowanceAt"] is None

    # Operator-granted commercial plan without an order grants nothing even as months pass
    r_op = cloud.client.post(
        f"/ops/accounts/{account_id}/adjust",
        headers=cloud.ops,
        json={"plan": "commercial", "planExpiresAt": _utc(2027, 1, 15), "reason": "manual comp"},
    )
    assert r_op.status_code == 200
    clock[0] = _utc(2026, 3, 20)
    me_op = cloud.login("monthly_u").json()
    assert me_op["account"]["credits"] == 0
    assert me_op["account"]["nextAllowanceAt"] is None
    assert _allowance_entries(cloud, account_id) == []

    # Reset to free and pay one monthly order
    cloud.client.post(f"/ops/accounts/{account_id}/adjust", headers=cloud.ops, json={"plan": "free", "planExpiresAt": None})
    clock[0] = _utc(2026, 4, 10)
    order = _order_and_pay(cloud, me_op, "commercial_monthly")
    assert order["monthlyCredits"] == 150

    detail = cloud.client.get(f"/ops/accounts/{account_id}", headers=cloud.ops).json()
    assert detail["account"]["credits"] == 150
    assert detail["account"]["commercialPaidMonths"] == 1
    assert detail["account"]["nextAllowanceAt"] is None
    entries = _allowance_entries(cloud, account_id)
    assert len(entries) == 1
    assert entries[0]["ref"] == f"allowance:{order['orderNo']}:0"
    assert entries[0]["delta"] == 150

    # Advancing two months later never grants a second time for a 1-month order
    clock[0] = _utc(2026, 6, 15)
    detail2 = cloud.client.get(f"/ops/accounts/{account_id}", headers=cloud.ops).json()
    assert detail2["account"]["credits"] == 150
    assert len(_allowance_entries(cloud, account_id)) == 1


def test_yearly_order_grants_monthly_up_to_twelve_and_late_sync_catches_up(cloud, monkeypatch) -> None:
    clock = _install_clock(monkeypatch, _utc(2026, 1, 31))
    user = cloud.register("yearly_u")
    account_id = user["account"]["id"]

    order = _order_and_pay(cloud, user, "commercial_yearly")
    order_no = order["orderNo"]

    # Immediately on payment: 1st grant (150), next grant on Feb 28 (month-end clamped)
    me0 = cloud.client.get("/cloud/account/me", headers=cloud.auth(user)).json()
    assert me0["account"]["credits"] == 150
    assert me0["account"]["commercialPaidMonths"] == 12
    assert me0["account"]["nextAllowanceAt"] == _utc(2026, 2, 28)
    assert me0["account"]["nextAllowanceCredits"] == 150

    # Just before the first anniversary: still 150
    clock[0] = _utc(2026, 2, 28) - 1
    me_pre = cloud.client.get("/cloud/account/me", headers=cloud.auth(user)).json()
    assert me_pre["account"]["credits"] == 150
    assert me_pre["account"]["nextAllowanceAt"] == _utc(2026, 2, 28)

    # Skip three months (Feb 28, Mar 31, Apr 30) and sync late on May 1 -> receives 3 grants at once (total 600)
    clock[0] = _utc(2026, 5, 1)
    # Re-login because 30d session expired; login triggers lazy grants
    rel = cloud.login("yearly_u").json()
    assert rel["account"]["credits"] == 600
    assert rel["account"]["nextAllowanceAt"] == _utc(2026, 5, 31)
    assert [e["ref"] for e in _allowance_entries(cloud, account_id)] == [
        f"allowance:{order_no}:0",
        f"allowance:{order_no}:1",
        f"allowance:{order_no}:2",
        f"allowance:{order_no}:3",
    ]

    # Repeated calls at the same time never double-grant
    for _ in range(3):
        again = cloud.client.get("/cloud/account/me", headers=cloud.auth(rel)).json()
        assert again["account"]["credits"] == 600

    # Jump to 14 months later (past yearly expiry): remaining 8 grants (indices 4..11) are granted, unused credits stay,
    # total is capped at 12 * 150 = 1,800, and nextAllowanceAt is None.
    clock[0] = _utc(2027, 4, 1)
    rel_end = cloud.login("yearly_u").json()
    assert rel_end["account"]["credits"] == 1800
    assert rel_end["account"]["plan"] == "free"
    assert rel_end["account"]["nextAllowanceAt"] is None
    entries = _allowance_entries(cloud, account_id)
    assert len(entries) == 12
    assert [e["ref"] for e in entries] == [f"allowance:{order_no}:{i}" for i in range(12)]

    # Console account detail lists all 12 grants in its ledger
    detail = cloud.client.get(f"/ops/accounts/{account_id}", headers=cloud.ops).json()
    allowance_in_console = [row for row in detail["ledger"] if str(row.get("ref") or "").startswith(f"allowance:{order_no}:")]
    assert len(allowance_in_console) == 12
    assert detail["account"]["credits"] == 1800


def test_concurrent_and_repeated_touches_never_double_grant(cloud, monkeypatch) -> None:
    clock = _install_clock(monkeypatch, _utc(2026, 1, 10))
    user = cloud.register("race_u")
    account_id = user["account"]["id"]

    order = _order_and_pay(cloud, user, "commercial_yearly")
    assert len(_allowance_entries(cloud, account_id)) == 1

    # Advance 3 months so 3 grants (months 1, 2, 3) are simultaneously due
    clock[0] = _utc(2026, 4, 15)

    def _touch(_i: int) -> int:
        return cloud_accounts.ensure_monthly_allowances(cloud.store, account_id)

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(_touch, range(24)))

    # Across 24 concurrent calls, exactly 3 new grants were written in total
    assert sum(results) == 3
    entries = _allowance_entries(cloud, account_id)
    assert len(entries) == 4
    assert [e["ref"] for e in entries] == [f"allowance:{order['orderNo']}:{i}" for i in range(4)]
    acct = cloud_db.read(cloud.store).execute("SELECT credits FROM accounts WHERE id = ?", (account_id,)).fetchone()
    assert int(acct["credits"]) == 600


def test_refund_in_month_four_takes_back_four_grants_and_stops_future_grants(cloud, monkeypatch) -> None:
    clock = _install_clock(monkeypatch, _utc(2026, 1, 15))
    user = cloud.register("refund_u")
    account_id = user["account"]["id"]

    # Credit packs require an active Commercial subscription first
    r_free_pack = cloud.client.post("/cloud/account/orders", json={"product": "pack_100"}, headers=cloud.auth(user))
    assert r_free_pack.status_code == 403 and r_free_pack.json()["code"] == "NOT_ENTITLED"

    # Subscribe yearly, then add 100 credits from a separate credit pack to verify exact take-back math
    yr = _order_and_pay(cloud, user, "commercial_yearly")
    pack = _order_and_pay(cloud, user, "pack_100")
    assert pack["status"] == "paid"

    # Sync in month 4 (Jan 15, Feb 15, Mar 15, Apr 15 -> 4 grants = 600 + 100 pack = 700)
    clock[0] = _utc(2026, 4, 20)
    rel = cloud.login("refund_u").json()
    assert rel["account"]["credits"] == 700
    assert len(_allowance_entries(cloud, account_id)) == 4

    # Refund the yearly order in month 4
    r_ref = cloud.client.post(f"/ops/orders/{yr['orderNo']}/status", json={"status": "refunded"}, headers=cloud.ops)
    assert r_ref.status_code == 200, r_ref.text

    # Takes back all 4 grants (-600), leaving only the 100 pack credits; plan -> free; commercialPaidMonths -> 0
    me_after = cloud.client.get("/cloud/account/me", headers=cloud.auth(rel)).json()
    assert me_after["account"]["credits"] == 100
    assert me_after["account"]["plan"] == "free"
    assert me_after["account"]["commercialPaidMonths"] == 0
    assert me_after["account"]["nextAllowanceAt"] is None

    # Advancing to month 8 grants nothing more
    clock[0] = _utc(2026, 9, 20)
    rel2 = cloud.login("refund_u").json()
    assert rel2["account"]["credits"] == 100
    assert len(_allowance_entries(cloud, account_id)) == 4

    # Clamp check: if a user already spent part of their credits, refund never pushes balance below zero
    user2 = cloud.register("clamp_u")
    acc2 = user2["account"]["id"]
    clock[0] = _utc(2026, 1, 15)
    yr2 = _order_and_pay(cloud, user2, "commercial_yearly")
    clock[0] = _utc(2026, 4, 20)
    rel_c = cloud.login("clamp_u").json()
    assert rel_c["account"]["credits"] == 600
    # Spend 250 credits -> 350 remaining
    cloud_accounts.adjust_account(cloud.store, acc2, credits_delta=-250, reason="spent")
    cloud.client.post(f"/ops/orders/{yr2['orderNo']}/status", json={"status": "cancelled"}, headers=cloud.ops)
    detail2 = cloud.client.get(f"/ops/accounts/{acc2}", headers=cloud.ops).json()
    assert detail2["account"]["credits"] == 0
    # Advancing further grants nothing
    clock[0] = _utc(2026, 10, 1)
    assert cloud_accounts.ensure_monthly_allowances(cloud.store, acc2) == 0
    detail2b = cloud.client.get(f"/ops/accounts/{acc2}", headers=cloud.ops).json()
    assert detail2b["account"]["credits"] == 0


def test_stacked_monthly_then_yearly_grant_sequentially_never_double_in_same_month(cloud, monkeypatch) -> None:
    clock = _install_clock(monkeypatch, _utc(2026, 1, 15))
    user = cloud.register("stack_u")
    account_id = user["account"]["id"]

    # Pay monthly order on Jan 15 -> grants immediately for Jan 15..Feb 15 (150)
    m_order = _order_and_pay(cloud, user, "commercial_monthly")
    me1 = cloud.client.get("/cloud/account/me", headers=cloud.auth(user)).json()
    assert me1["account"]["credits"] == 150
    assert me1["account"]["commercialPaidMonths"] == 1
    assert me1["account"]["nextAllowanceAt"] is None

    # Five days later (Jan 20), stack a yearly order while monthly is active:
    # must NOT grant a second allowance for Jan-Feb; yearly period starts Feb 15.
    clock[0] = _utc(2026, 1, 20)
    y_order = _order_and_pay(cloud, user, "commercial_yearly")
    assert y_order["periodStart"] == _utc(2026, 2, 15)
    assert y_order["periodEnd"] == _utc(2027, 2, 15)

    me2 = cloud.client.get("/cloud/account/me", headers=cloud.auth(user)).json()
    assert me2["account"]["credits"] == 150
    assert me2["account"]["commercialPaidMonths"] == 13
    assert me2["account"]["nextAllowanceAt"] == _utc(2026, 2, 15)
    assert me2["account"]["nextAllowanceCredits"] == 150

    # On Feb 15 -> yearly order's month 0 arrives (balance 300), next is Mar 15
    clock[0] = _utc(2026, 2, 15)
    rel_feb = cloud.login("stack_u").json()
    assert rel_feb["account"]["credits"] == 300
    assert rel_feb["account"]["nextAllowanceAt"] == _utc(2026, 3, 15)

    # On Jan 15 next year (12 months after start = month 11 of yearly order):
    # all 1 + 12 = 13 grants received (1,950 credits), no further grants
    clock[0] = _utc(2027, 1, 15)
    rel_last = cloud.login("stack_u").json()
    assert rel_last["account"]["credits"] == 13 * 150
    assert rel_last["account"]["nextAllowanceAt"] is None
    entries = _allowance_entries(cloud, account_id)
    assert len(entries) == 13
    assert entries[0]["ref"] == f"allowance:{m_order['orderNo']}:0"
    assert [e["ref"] for e in entries[1:]] == [f"allowance:{y_order['orderNo']}:{i}" for i in range(12)]


def test_stored_per_order_amount_survives_plan_edit(cloud, monkeypatch) -> None:
    clock = _install_clock(monkeypatch, _utc(2026, 1, 15))
    user = cloud.register("locked_u")
    account_id = user["account"]["id"]

    # Pay yearly order while plan monthlyCredits = 150
    yr = _order_and_pay(cloud, user, "commercial_yearly")
    assert yr["monthlyCredits"] == 150
    assert cloud.client.get("/cloud/account/me", headers=cloud.auth(user)).json()["account"]["credits"] == 150

    # Operator edits commercial plan monthlyCredits to 300
    comm_plan = next(p for p in cloud.client.get("/public/catalog/metrics").json()["plans"] if p["id"] == "commercial")
    r_edit = cloud.client.post("/ops/plans", headers=cloud.ops, json={**comm_plan, "monthlyCredits": 300})
    assert r_edit.status_code == 200 and r_edit.json()["plan"]["monthlyCredits"] == 300

    # Next month arrives: the existing yearly order STILL grants 150 (not 300), and reports nextAllowanceCredits = 150
    clock[0] = _utc(2026, 2, 16)
    rel = cloud.login("locked_u").json()
    assert rel["account"]["credits"] == 300
    assert rel["account"]["nextAllowanceCredits"] == 150
    entries = _allowance_entries(cloud, account_id)
    assert [e["delta"] for e in entries] == [150, 150]

    # A NEW subscriber paying after the edit gets 300 per month
    user2 = cloud.register("newprice_u")
    yr2 = _order_and_pay(cloud, user2, "commercial_yearly")
    assert yr2["monthlyCredits"] == 300
    assert cloud.client.get("/cloud/account/me", headers=cloud.auth(user2)).json()["account"]["credits"] == 300


def test_licence_refresh_path_triggers_grant_and_exposes_next_allowance_to_client(served_cloud, tmp_path: Path, monkeypatch) -> None:
    # Keep real-ish time for client verify_licence, then test both direct sign_licence and client cloud_client.refresh
    store = Store(tmp_path / "client_refresh")
    acc_id = sign_in(served_cloud, store, "refresh_u")

    # Free account on client has nextAllowanceAt = None
    st_free = commercial.get_commercial_status(store)
    assert st_free["commercial"] is False
    assert st_free["nextAllowanceAt"] is None

    # Pay yearly order at T0 under a scoped clock override
    base_ts = int(datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp())
    with monkeypatch.context() as mp:
        _install_clock(mp, base_ts)
        order = cloud_client.call(store, "POST", "/cloud/account/orders", {"product": "commercial_yearly"})["order"]
        r_paid = served_cloud.client.post(f"/ops/orders/{order['orderNo']}/status", json={"status": "paid"}, headers=served_cloud.ops)
        assert r_paid.status_code == 200, r_paid.text

        # Direct sign_licence path with future `now` triggers the due allowance grants
        token = cloud_client.session_token(store)
        sess = cloud_accounts.session_from_token(served_cloud.store, token)
        assert sess.credits == 150
        doc_m2 = cloud_accounts.sign_licence(sess, store=served_cloud.store, now=_utc(2026, 8, 2))
        assert doc_m2["v"] == 1
        assert len(_allowance_entries(served_cloud, acc_id)) == 3  # Jun 1, Jul 1, Aug 1

    # Also test client refresh path via /cloud/account/me with dev-mode clock offset (client keeps real wall clock)
    store2 = Store(tmp_path / "client_dev_hook")
    acc2 = sign_in(served_cloud, store2, "devhook_u")
    order2 = cloud_client.call(store2, "POST", "/cloud/account/orders", {"product": "commercial_yearly"})["order"]
    served_cloud.client.post(f"/ops/orders/{order2['orderNo']}/status", json={"status": "paid"}, headers=served_cloud.ops)

    st1 = cloud_client.refresh(store2)
    assert st1["commercial"] is True
    assert st1["credits"] == 150
    assert st1["commercialPaidMonths"] == 12
    assert st1["commercialPerpetual"] is True
    assert st1["nextAllowanceAt"] is not None
    assert st1["nextAllowanceCredits"] == 150
    assert commercial.licence_info(store2)["licenceUntil"] == "perpetual"

    # Without ASSET_STUDIO_CLOUD_DEV=1 (real cloud mode), ASSET_STUDIO_DEV_CLOCK_OFFSET MUST be ignored!
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_MODE", "1")
    monkeypatch.delenv("ASSET_STUDIO_CLOUD_DEV", raising=False)
    monkeypatch.setenv("ASSET_STUDIO_DEV_CLOCK_OFFSET", str(65 * 86400))
    st_real_cloud = cloud_client.refresh(store2)
    assert st_real_cloud["credits"] == 150  # offset had zero effect in real cloud mode

    # With ASSET_STUDIO_CLOUD_DEV=1 (local dev cloud), the offset advances the allowance clock by ~2 months -> 450 credits
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_DEV", "1")
    st_dev_2m = cloud_client.refresh(store2)
    assert st_dev_2m["credits"] == 450
    assert st_dev_2m["commercial"] is True
    assert st_dev_2m["nextAllowanceAt"] is not None and st_dev_2m["nextAllowanceAt"] > st1["nextAllowanceAt"]
    assert len(_allowance_entries(served_cloud, acc2)) == 3
