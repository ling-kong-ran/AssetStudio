'use strict';

const {randomUUID} = require('node:crypto');

// The desktop worker claims only provider jobs. It keeps the lease while the
// user signs in and retries the receipt without replaying a billable action.
function startProviderCommands({gateway, run, available}) {
  const clientId = randomUUID();
  let stopped = false, timer, heartbeat, receipt;

  async function send(route, body) {
    const response = body
      ? await gateway.request(route, 'POST', JSON.stringify(body))
      : await gateway.request(route);
    if (!response.ok) {
      await response.body?.cancel();
      throw Object.assign(Error('命令服务请求失败'), {status: response.status}); // i18n-ignore: caught inside the poll loop, never shown
    }
    return response.json();
  }

  async function poll() {
    let delay = 400;
    try {
      if (!receipt && available()) {
        const {job} = await send('/commands/next?consumer=provider&clientId=' + clientId);
        if (job && !stopped) {
          const path = '/commands/' + encodeURIComponent(job.id);
          const owner = {clientId, lease: job.lease};
          let renewing = false;
          heartbeat = setInterval(async () => {
            if (renewing) return;
            renewing = true;
            try { await send(path + '/renew', owner); }
            catch { /* Retry with the same lease on the next heartbeat. */ }
            finally { renewing = false; }
          }, 15000);
          let result;
          try {
            result = {ok: true, ...await run(job.command, job.id)};
          } catch (error) {
            result = {ok: false, jobId: job.id, code: error.code || 'AUTOMATION_FAILED', error: error.message};
          }
          receipt = {path, body: {...owner, result}};
        }
      }
      if (receipt && !stopped) {
        try {
          await send(receipt.path + '/complete', receipt.body);
        } catch (error) {
          // A 404/409 means this store no longer owns the receipt.
          if (error.status !== 404 && error.status !== 409) throw error;
        }
        clearInterval(heartbeat);
        receipt = undefined;
        delay = 20;
      }
    } catch {
      delay = 4500;
    } finally {
      if (!stopped) timer = setTimeout(poll, delay);
    }
  }

  timer = setTimeout(poll, 300);
  return {stop() { stopped = true; clearTimeout(timer); clearInterval(heartbeat); }};
}

module.exports = {startProviderCommands};
