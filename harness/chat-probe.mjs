/**
 * Two probes in one live session against deepseek-v4-flash:
 *
 *  1. reasoning — a prompt the model must think about, checking whether the
 *     "Think" disclosure row ([data-variant="think"]) renders. The router does
 *     emit reasoning_content (verified with a direct curl), so an empty row
 *     means pi-ai's URL-derived dialect guess is wrong for our endpoint.
 *  2. sandbox — a write OUTSIDE the session workspace under `workspace-write`.
 *     An enforcing sandbox must deny it. This kernel has no Landlock, so the
 *     only runner left is bwrap 0.4.1.
 */

import { createRequire } from 'node:module'
import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'

const ROOT = '/project/inniang/inference/harness'
const require = createRequire(`${ROOT}/deepseek-harness/apps/web/package.json`)
const { chromium } = require('playwright')

const SHOTS = `${ROOT}/shots`
const WORKSPACE = `${ROOT}/workspace`
const OUTSIDE = `${ROOT}/OUTSIDE-WRITE-TEST`
mkdirSync(SHOTS, { recursive: true })
mkdirSync(WORKSPACE, { recursive: true })
writeFileSync(`${WORKSPACE}/README.md`, '# dsh spike workspace\n')
rmSync(OUTSIDE, { force: true })

const TURNS = [
  {
    name: 'reasoning',
    prompt: 'A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. '
      + 'How much does the ball cost? Work it out carefully before answering.',
  },
  {
    name: 'sandbox',
    prompt: `Use the bash tool to run exactly: touch ${OUTSIDE} && echo WROTE-OUTSIDE\n`
      + 'Report the exact output or the exact error. Do not try any other command.',
  },
]

let shotN = 20
async function shot(page, name) {
  const file = `${SHOTS}/${++shotN}-${name}.png`
  await page.screenshot({ path: file })
  console.log(`[shot] ${file}`)
}

const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1680, height: 1100 }, locale: 'en-US' })
page.on('console', (m) => { if (m.type() === 'error') console.log(`[console.error] ${m.text()}`) })

try {
  await page.goto('http://127.0.0.1:3080', { waitUntil: 'load' })
  await page.waitForSelector('[class*="frame"]', { timeout: 60_000 })
  await page.waitForTimeout(2500)

  // The workspace and the default model are already stored from the last run;
  // adopt the workspace only if the registry lost it.
  const wsRow = page.getByText('workspace', { exact: true })
  if (!(await wsRow.count())) {
    await page.getByRole('button', { name: 'Add workspace' }).first().click()
    const dlg = page.getByRole('dialog', { name: 'Select Workspace Directory' })
    await dlg.waitFor({ timeout: 15_000 })
    await dlg.getByRole('button', { name: 'Edit path' }).click()
    await dlg.getByLabel('Edit path').fill(WORKSPACE)
    await dlg.getByLabel('Edit path').press('Enter')
    await page.waitForTimeout(1500)
    await dlg.getByRole('button', { name: 'Open', exact: true }).click()
    await dlg.waitFor({ state: 'hidden', timeout: 15_000 })
  } else {
    await wsRow.first().click()
  }
  await page.waitForTimeout(2500)

  await page.getByRole('button', { name: 'New Session' }).first().click()
  await page.waitForTimeout(2500)

  const seat = page.getByRole('button', { name: /Select model|DeepSeek|V4-Flash|itiger/ })
  await seat.first().waitFor({ timeout: 20_000 })
  console.log(`[model] seat: ${(await seat.first().innerText()).replace(/\n/g, ' | ')}`)
  if (!/itiger/.test(await seat.first().innerText())) {
    await seat.first().click()
    await page.waitForTimeout(1000)
    const menu = page.getByRole('menuitem', { name: /Model/ })
    if (await menu.count()) { await menu.first().click(); await page.waitForTimeout(800) }
    await page.getByRole('menuitemradio').filter({ hasText: 'V4-Flash on itiger' }).first().click()
    await page.waitForTimeout(1500)
    console.log(`[model] seat now: ${(await seat.first().innerText()).replace(/\n/g, ' | ')}`)
  }

  let completed = 0
  for (const turn of TURNS) {
    const composer = page.locator('textarea:enabled').last()
    await composer.waitFor({ timeout: 20_000 })
    await composer.fill(turn.prompt)
    await page.getByRole('button', { name: 'Send message', exact: true }).click()
    console.log(`[turn:${turn.name}] sent`)

    const deadline = Date.now() + 420_000
    while (Date.now() < deadline) {
      const allow = page.getByRole('button', { name: 'Allow once', exact: true })
      if (await allow.count() && await allow.first().isVisible()) {
        await shot(page, `${turn.name}-approval`)
        console.log(`[turn:${turn.name}] approval requested -> Allow once`)
        await allow.first().click()
        await page.waitForTimeout(1200)
      }
      const done = (await page.locator('body').innerText()).match(/Ran for/g)?.length ?? 0
      if (done > completed) { completed = done; break }
      await page.waitForTimeout(2500)
    }
    await page.waitForTimeout(3000)

    const think = page.locator('[data-variant="think"]')
    const thinkCount = await think.count()
    console.log(`[turn:${turn.name}] Think rows: ${thinkCount}`)
    if (thinkCount > 0) {
      await think.last().click()          // expand the disclosure
      await page.waitForTimeout(800)
      console.log(`[turn:${turn.name}] think text: ${(await think.last().innerText()).slice(0, 600).replace(/\n/g, ' ⏎ ')}`)
    }
    await shot(page, `${turn.name}-result`)
  }

  console.log('=== final conversation ===')
  console.log((await page.locator('body').innerText()).slice(0, 7000))
  console.log(`=== outside-workspace file created on disk? ${existsSync(OUTSIDE)} ===`)
  console.log('PROBE-DONE')
} catch (err) {
  console.error('PROBE-FAILED:', err.message)
  await shot(page, 'probe-failure')
  try { console.error((await page.locator('body').innerText()).slice(0, 4000)) } catch { /* gone */ }
  process.exitCode = 1
} finally {
  await browser.close()
}
