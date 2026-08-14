/**
 * Headless drive of the real dsh web UI: add our LiteLLM router as a custom
 * provider through Settings -> Models, then use the page's own "Fetch available
 * models" button to interrogate `GET http://127.0.0.1:4000/v1/models`.
 *
 * Runs inside the serve.sh network namespace, so 127.0.0.1:3080 is the UI and
 * 127.0.0.1:4000 is the router bridged in over a UNIX socket.
 */

import { createRequire } from 'node:module'
import { mkdirSync } from 'node:fs'

const ROOT = '/project/inniang/inference/harness'
const require = createRequire(`${ROOT}/deepseek-harness/apps/web/package.json`)
const { chromium } = require('playwright')

const SHOTS = `${ROOT}/shots`
mkdirSync(SHOTS, { recursive: true })

const BASE = 'http://127.0.0.1:3080'
const ROUTE_ID = 'itiger'
const BASE_URL = 'http://127.0.0.1:4000/v1'

let shotN = 0
async function shot(page, name) {
  const file = `${SHOTS}/${String(++shotN).padStart(2, '0')}-${name}.png`
  await page.screenshot({ path: file, fullPage: false })
  console.log(`[shot] ${file}`)
}

const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1680, height: 1000 }, locale: 'en-US' })
page.on('console', (m) => { if (m.type() === 'error') console.log(`[console.error] ${m.text()}`) })

try {
  await page.goto(BASE, { waitUntil: 'load' })
  await page.waitForSelector('[class*="frame"]', { timeout: 60_000 })
  await page.waitForTimeout(2000)
  await shot(page, 'first-boot')

  // First run shows a welcome notice and a DeepSeek-key onboarding dialog.
  for (const label of ['Continue', 'Get started', 'Configure later']) {
    const b = page.getByRole('button', { name: label, exact: true })
    if (await b.count() && await b.first().isVisible()) {
      console.log(`[onboarding] clicking "${label}"`)
      await b.first().click()
      await page.waitForTimeout(1000)
    }
  }
  await shot(page, 'after-onboarding')

  // Settings -> Models
  await page.getByRole('button', { name: 'Settings', exact: true }).first().click()
  const dialog = page.getByRole('dialog', { name: 'Settings' })
  await dialog.waitFor({ timeout: 15_000 })
  await dialog.getByRole('button', { name: 'Models', exact: true }).click()
  await page.waitForTimeout(1500)
  await shot(page, 'models-page')

  // Add a custom provider
  const addCustom = dialog.getByRole('button', { name: 'Add a custom provider', exact: true })
  await addCustom.waitFor({ timeout: 15_000 })
  await addCustom.click()
  await page.waitForTimeout(1000)
  await shot(page, 'custom-card-open')

  // Scope every field to the custom-provider card: the DeepSeek card on the
  // same page carries its own "API key" and a collapsed "Base URL", and the
  // shared model-list editor contributes indexed "Display name N" inputs.
  const card = dialog.locator('[class*="editor"]').filter({ hasText: 'Custom provider' }).first()
  await card.getByLabel('Provider ID', { exact: true }).fill(ROUTE_ID)
  await card.getByLabel('Display name', { exact: true }).fill('itiger (llama.cpp via LiteLLM)')
  await card.getByLabel('Base URL', { exact: true }).fill(BASE_URL)
  await card.getByLabel('API protocol', { exact: true }).selectOption('openai-completions')
  await card.getByRole('textbox', { name: 'API key', exact: true }).fill('local')
  await shot(page, 'custom-card-filled')

  // The whole point: the page interrogates the endpoint currently in the form.
  const fetchBtn = card.getByRole('button', { name: 'Fetch available models', exact: true })
  await fetchBtn.waitFor({ timeout: 10_000 })
  await fetchBtn.click()

  const picker = page.getByText('These are the models this provider has available. Choose the ones to add.')
  await picker.waitFor({ timeout: 30_000 })
  await page.waitForTimeout(500)
  await shot(page, 'fetch-result')

  const bodyText = await page.locator('[role="dialog"]').last().innerText()
  console.log('=== picker contents ===')
  console.log(bodyText.slice(0, 1200))

  await page.getByRole('button', { name: 'Add selected', exact: true }).click()
  await page.waitForTimeout(1000)
  await shot(page, 'models-adopted')

  await card.getByRole('button', { name: 'Create provider', exact: true }).click()
  await page.waitForTimeout(2500)
  await shot(page, 'provider-created')

  console.log('=== models page after create ===')
  console.log((await dialog.innerText()).slice(0, 1500))
  console.log('UI-TEST-OK')
} catch (err) {
  console.error('UI-TEST-FAILED:', err.message)
  await shot(page, 'failure')
  try {
    console.error('--- visible text ---')
    console.error((await page.locator('body').innerText()).slice(0, 3000))
  } catch { /* page may be gone */ }
  process.exitCode = 1
} finally {
  await browser.close()
}
