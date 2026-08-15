/** Keep prose currency amounts out of upstream's single-dollar text math. */

import { asciiDigit } from 'micromark-util-character'
import { math } from 'micromark-extension-math'
import { codes, types } from 'micromark-util-symbol'
import type { Construct, Extension, State, Tokenizer } from 'micromark-util-types'

const tokenizeDollarAmount: Tokenizer = function (effects, ok, nok) {
  return start

  function start(code: number | null): State | undefined {
    /* v8 ignore next -- this partial construct is checked only at a dollar sign. */
    if (code !== codes.dollarSign) return nok(code)
    effects.enter(types.chunkString)
    effects.consume(code)
    return amount
  }

  function amount(code: number | null): State | undefined {
    if (!asciiDigit(code)) return nok(code)
    effects.consume(code)
    effects.exit(types.chunkString)
    return ok(code)
  }
}

const dollarAmount: Construct = {
  partial: true,
  tokenize: tokenizeDollarAmount,
}

/**
 * Refuse the wrapped construct wherever a dollar amount starts, before it can
 * consume anything.
 */
function withoutDollarAmounts(construct: Construct): Construct {
  const tokenize: Tokenizer = function (effects, ok, nok) {
    const upstream = construct.tokenize.call(this, effects, ok, nok)
    return code => effects.check(dollarAmount, nok, upstream)(code)
  }
  return { ...construct, tokenize }
}

/**
 * `micromark-extension-math` with one narrowing: a `$` directly followed by a
 * digit is a price, not an opening text-math delimiter. Two amounts in one
 * paragraph otherwise open and close a span over the prose between them, so
 * `revenue was $9.4 billion, up from $7.1 billion` renders `9.4 billion, up
 * from` as math — the single most common way model output garbles. Math that
 * genuinely starts on a digit keeps every other delimiter: `$$5x$$`,
 * `\(5x\)`, and display blocks are untouched, and lettered inline math
 * (`$E = mc^2$`) is unaffected.
 * @returns The micromark syntax extension, math flow unchanged.
 */
export function mathWithoutDollarAmounts(): Extension {
  const extension = math()
  // micromark-extension-math registers exactly one text construct, under `$`.
  const text = extension.text?.[codes.dollarSign] as Construct
  return { ...extension, text: { [codes.dollarSign]: withoutDollarAmounts(text) } }
}
