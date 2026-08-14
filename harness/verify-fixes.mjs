/**
 * Verify the two deployment fixes in the real UI, headlessly, inside the
 * serve.sh namespace:
 *
 *   1. the model picker offers only our itiger routes — the unreachable
 *      `deepseek-official` twin (DeepSeek-V4-Flash / DeepSeek-V4-Pro) is gone,
 *      and no "add a DeepSeek API key" onboarding dialog appears;
 *   2. a real reply containing dollar amounts renders them literally, with no
 *      KaTeX span anywhere on the page.
 *
 * Run: ./serve.sh node ../verify-fixes.mjs   (paths are absolute, cwd-free)
 */

import { createRequire } from 'node:module'
import { mkdirSync } from 'node:fs'

const ROOT = '/project/inniang/inference/harness'
const require = createRequire(`${ROOT}/deepseek-harness/apps/web/package.json`)
const { chromium } = require('playwright')

const SHOTS = `${ROOT}/shots`
mkdirSync(SHOTS, { recursive: true })

const BASE = 'http://127.0.0.1:3080'
const MODEL = 'V4-Flash on itiger'
const SENTENCE = 'Total revenue was $9.4 billion, up from $7.1 billion.'
const PROMPT = `Reply with exactly this sentence and nothing else, as plain text: ${SENTENCE}`

const failures = []
function check(ok, label, detail) {
  console.log(`${ok ? '[PASS]' : '[FAIL]'} ${label}${detail === undefined ? '' : ` — ${detail}`}`)
  if (!ok) failures.push(label)
}

let shotN = 50
async function shot(page, name) {
  const file = `${SHOTS}/${++shotN}-${name}.png`
  await page.screenshot({ path: file })
  console.log(`[shot] ${file}`)
}

const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1680, height: 1100 }, locale: 'en-US' })
page.on('console', (m) => { if (m.type() === 'error') console.log(`[console.error] ${m.text()}`) })

try {
  await page.goto(BASE, { waitUntil: 'load' })
  await page.waitForSelector('[class*="frame"]', { timeout: 60_000 })
  await page.waitForTimeout(3000)
  await shot(page, 'boot')

  // Fix 1a: the DeepSeek key dialog is derived from the deepseek-official row.
  const keyDialog = await page.getByText('DeepSeek API key', { exact: false }).count()
  check(keyDialog === 0, 'no DeepSeek API-key onboarding dialog', `matches: ${keyDialog}`)
  for (const label of ['Continue', 'Get started', 'Configure later']) {
    const b = page.getByRole('button', { name: label, exact: true })
    if (await b.count() && await b.first().isVisible()) {
      console.log(`[onboarding] clicking "${label}"`)
      await b.first().click()
      await page.waitForTimeout(800)
    }
  }

  // Fix 1b: what the picker offers.
  const seat = page.getByRole('button', { name: /Select model|DeepSeek|V4-Flash|GLM|itiger/ })
  await seat.first().waitFor({ timeout: 20_000 })
  const seatText = (await seat.first().innerText()).replace(/\n/g, ' | ')
  console.log(`[model] seat reads: ${seatText}`)
  await seat.first().click()
  await page.waitForTimeout(1000)
  const modelMenu = page.getByRole('menuitem', { name: /Model/ })
  if (await modelMenu.count()) { await modelMenu.first().click(); await page.waitForTimeout(800) }
  const offered = await page.getByRole('menuitemradio').allTextContents()
  console.log(`[model] menu offers: ${JSON.stringify(offered)}`)
  await shot(page, 'model-menu')

  const flat = offered.join(' | ')
  check(!/DeepSeek-V4-Pro/.test(flat), 'no DeepSeek-V4-Pro in the picker')
  check(!/DeepSeek-V4-Flash/.test(flat), 'no colliding DeepSeek-V4-Flash entry')
  check(offered.some(o => o.includes(MODEL)), `picker offers "${MODEL}"`)
  check(offered.some(o => o.includes('GLM-5.2 on itiger')), 'picker offers "GLM-5.2 on itiger"')

  await page.getByRole('menuitemradio').filter({ hasText: MODEL }).first().click()
  await page.waitForTimeout(1500)

  // Fix 2: a real turn whose text carries two dollar amounts.
  const composer = page.locator('textarea:enabled').last()
  await composer.waitFor({ timeout: 20_000 })
  await composer.fill(PROMPT)
  await page.getByRole('button', { name: 'Send message', exact: true }).click()
  console.log('[turn] sent')

  // The prompt echo already carries both amounts, so the reply has landed only
  // once each appears twice — user message plus assistant message.
  const occurrences = (haystack, needle) => haystack.split(needle).length - 1
  const deadline = Date.now() + 300_000
  let text = ''
  while (Date.now() < deadline) {
    text = await page.locator('body').innerText()
    if (occurrences(text, '$9.4 billion') >= 2 && occurrences(text, '$7.1 billion') >= 2) break
    await page.waitForTimeout(2500)
  }
  await page.waitForTimeout(3000)
  text = await page.locator('body').innerText()
  await shot(page, 'dollar-reply')

  const katex = await page.locator('.katex').count()
  console.log(`[page] "$9.4 billion" x${occurrences(text, '$9.4 billion')}, `
    + `"$7.1 billion" x${occurrences(text, '$7.1 billion')}, `
    + `bare "9.4 billion, up from" x${occurrences(text, '9.4 billion, up from')}`)
  check(katex === 0, 'no KaTeX span rendered', `.katex nodes: ${katex}`)
  check(occurrences(text, '$9.4 billion') >= 2, 'first amount rendered literally in the reply')
  check(occurrences(text, '$7.1 billion') >= 2, 'second amount rendered literally in the reply')

  console.log(failures.length === 0 ? 'VERIFY-OK' : `VERIFY-FAILED: ${failures.join('; ')}`)
  process.exitCode = failures.length === 0 ? 0 : 1
} catch (err) {
  console.error('VERIFY-ERROR:', err.message)
  await shot(page, 'verify-failure')
  try { console.error((await page.locator('body').innerText()).slice(0, 4000)) } catch { /* page gone */ }
  process.exitCode = 1
} finally {
  await browser.close()
}
