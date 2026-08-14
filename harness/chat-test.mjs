/**
 * One real agent turn against deepseek-v4-flash through the dsh web UI:
 * adopt a workspace, select the model, send a prompt that forces a bash tool
 * call, approve it, and capture what came back (reasoning + tool result).
 *
 * The bash call doubles as the sandbox probe: this kernel has no Landlock
 * (CONFIG_SECURITY_LANDLOCK unset), so dsh-sandbox-local must select bwrap
 * 0.4.1 or fail closed with SANDBOX_UNAVAILABLE.
 */

import { createRequire } from 'node:module'
import { mkdirSync, writeFileSync } from 'node:fs'

const ROOT = '/project/inniang/inference/harness'
const require = createRequire(`${ROOT}/deepseek-harness/apps/web/package.json`)
const { chromium } = require('playwright')

const SHOTS = `${ROOT}/shots`
const WORKSPACE = `${ROOT}/workspace`
mkdirSync(SHOTS, { recursive: true })
mkdirSync(WORKSPACE, { recursive: true })
writeFileSync(`${WORKSPACE}/README.md`, '# dsh spike workspace\n')

const BASE = 'http://127.0.0.1:3080'
const PROMPT = 'Use the bash tool to run `hostname && uname -r`, then tell me which kernel this machine runs.'

let shotN = 10
async function shot(page, name) {
  const file = `${SHOTS}/${String(++shotN)}-${name}.png`
  await page.screenshot({ path: file })
  console.log(`[shot] ${file}`)
}

const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1680, height: 1100 }, locale: 'en-US' })
page.on('console', (m) => { if (m.type() === 'error') console.log(`[console.error] ${m.text()}`) })

try {
  await page.goto(BASE, { waitUntil: 'load' })
  await page.waitForSelector('[class*="frame"]', { timeout: 60_000 })
  await page.waitForTimeout(2000)

  for (const label of ['Continue', 'Configure later']) {
    const b = page.getByRole('button', { name: label, exact: true })
    if (await b.count() && await b.first().isVisible()) { await b.first().click(); await page.waitForTimeout(800) }
  }

  // Adopt a workspace: header button -> directory dialog -> typed path -> Open.
  const addWs = page.getByRole('button', { name: 'Add workspace' })
  if (await addWs.count()) {
    await addWs.first().click()
    const dlg = page.getByRole('dialog', { name: 'Select Workspace Directory' })
    await dlg.waitFor({ timeout: 15_000 })
    await dlg.getByRole('button', { name: 'Edit path' }).click()
    await dlg.getByLabel('Edit path').fill(WORKSPACE)
    await dlg.getByLabel('Edit path').press('Enter')
    await page.waitForTimeout(1500)
    await dlg.getByRole('button', { name: 'Open', exact: true }).click()
    await dlg.waitFor({ state: 'hidden', timeout: 15_000 })
    await page.waitForTimeout(2500)
  }
  await shot(page, 'workspace-adopted')

  // Model selection is not optional: startup auto-selection lands on the
  // deepseek-official catalog route, which has no key here, so the seat must be
  // driven to our own route explicitly.
  const seat = page.getByRole('button', { name: /Select model|DeepSeek|V4-Flash|itiger/ })
  await seat.first().waitFor({ timeout: 20_000 })
  console.log(`[model] seat reads: ${(await seat.first().innerText()).replace(/\n/g, ' | ')}`)
  await seat.first().click()
  await page.waitForTimeout(1000)
  const modelMenu = page.getByRole('menuitem', { name: /Model/ })
  if (await modelMenu.count()) { await modelMenu.first().click(); await page.waitForTimeout(800) }
  const choices = page.getByRole('menuitemradio')
  console.log(`[model] menu offers: ${JSON.stringify(await choices.allTextContents())}`)
  await choices.filter({ hasText: 'V4-Flash on itiger' }).first().click()
  await page.waitForTimeout(1500)
  console.log(`[model] seat now reads: ${(await seat.first().innerText()).replace(/\n/g, ' | ')}`)
  await shot(page, 'model-selected')

  const composer = page.locator('textarea:enabled').last()
  await composer.waitFor({ timeout: 20_000 })
  await composer.fill(PROMPT)
  await page.getByRole('button', { name: 'Send message', exact: true }).click()
  console.log('[turn] sent')

  // Poll: approve the bash call when asked, stop when the kernel string lands.
  const deadline = Date.now() + 420_000
  let approved = false
  let text = ''
  while (Date.now() < deadline) {
    const allow = page.getByRole('button', { name: 'Allow once', exact: true })
    if (await allow.count() && await allow.first().isVisible()) {
      await shot(page, 'approval-prompt')
      console.log('[turn] approval requested -> Allow once')
      await allow.first().click()
      approved = true
      await page.waitForTimeout(1000)
    }
    text = await page.locator('body').innerText()
    if (/5\.14\.0|SANDBOX_UNAVAILABLE|sandbox/i.test(text) && approved) break
    await page.waitForTimeout(2500)
  }

  await page.waitForTimeout(4000)
  await shot(page, 'turn-complete')
  console.log('=== conversation text ===')
  console.log(text.slice(0, 6000))
  console.log('CHAT-TEST-DONE')
} catch (err) {
  console.error('CHAT-TEST-FAILED:', err.message)
  await shot(page, 'chat-failure')
  try { console.error((await page.locator('body').innerText()).slice(0, 4000)) } catch { /* gone */ }
  process.exitCode = 1
} finally {
  await browser.close()
}
