/**
 * Verify a model is offered by the picker and can complete one turn.
 * Usage: DSH_MODEL='GLM-5.2 on itiger' node model-check.mjs
 */

import { createRequire } from 'node:module'
import { mkdirSync } from 'node:fs'

const ROOT = '/project/inniang/inference/harness'
const require = createRequire(`${ROOT}/deepseek-harness/apps/web/package.json`)
const { chromium } = require('playwright')

const WANT = process.env.DSH_MODEL ?? 'GLM-5.2 on itiger'
const PROMPT = process.env.DSH_PROMPT
  ?? 'Use the bash tool to run `nproc`, then say in one sentence how many cores this box has.'
const SHOTS = `${ROOT}/shots`
mkdirSync(SHOTS, { recursive: true })

const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1680, height: 1100 }, locale: 'en-US' })
page.on('console', (m) => { if (m.type() === 'error') console.log(`[console.error] ${m.text()}`) })

try {
  await page.goto('http://127.0.0.1:3080', { waitUntil: 'load' })
  await page.waitForSelector('[class*="frame"]', { timeout: 60_000 })
  await page.waitForTimeout(2500)

  const ws = page.getByText('workspace', { exact: true })
  if (await ws.count()) { await ws.first().click(); await page.waitForTimeout(2000) }
  await page.getByRole('button', { name: 'New Session' }).first().click()
  await page.waitForTimeout(2500)

  const seat = page.getByRole('button', { name: /Select model|DeepSeek|V4-Flash|GLM|itiger/ })
  await seat.first().waitFor({ timeout: 20_000 })
  await seat.first().click()
  await page.waitForTimeout(1000)
  const menu = page.getByRole('menuitem', { name: /Model/ })
  if (await menu.count()) { await menu.first().click(); await page.waitForTimeout(800) }
  const choices = page.getByRole('menuitemradio')
  console.log(`[picker] ${JSON.stringify(await choices.allTextContents())}`)
  await choices.filter({ hasText: WANT }).first().click()
  await page.waitForTimeout(1500)
  console.log(`[model] seat: ${(await seat.first().innerText()).replace(/\n/g, ' | ')}`)

  const composer = page.locator('textarea:enabled').last()
  await composer.fill(PROMPT)
  await page.getByRole('button', { name: 'Send message', exact: true }).click()
  console.log('[turn] sent')

  const deadline = Date.now() + 600_000
  while (Date.now() < deadline) {
    const allow = page.getByRole('button', { name: 'Allow once', exact: true })
    if (await allow.count() && await allow.first().isVisible()) {
      console.log('[turn] Allow once')
      await allow.first().click()
      await page.waitForTimeout(1200)
    }
    if (/Ran for/.test(await page.locator('body').innerText())) break
    await page.waitForTimeout(3000)
  }
  await page.waitForTimeout(4000)

  const think = page.locator('[data-variant="think"]')
  console.log(`[turn] Think rows: ${await think.count()}`)
  const file = `${SHOTS}/30-${WANT.replace(/[^a-z0-9]+/gi, '-').toLowerCase()}.png`
  await page.screenshot({ path: file })
  console.log(`[shot] ${file}`)
  console.log('=== conversation ===')
  console.log((await page.locator('body').innerText()).slice(0, 3500))
  console.log('MODEL-CHECK-DONE')
} catch (err) {
  console.error('MODEL-CHECK-FAILED:', err.message)
  await page.screenshot({ path: `${SHOTS}/30-failure.png` })
  try { console.error((await page.locator('body').innerText()).slice(0, 3000)) } catch { /* gone */ }
  process.exitCode = 1
} finally {
  await browser.close()
}
