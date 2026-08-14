#!/usr/bin/env node
/**
 * Bidirectional stream relay between a UNIX domain socket and a TCP endpoint.
 *
 * Why: `dsh web` has no authentication layer (its /api fence is a Host-header
 * reachability policy, not auth), and this login node is shared — `who` shows
 * other users. A port on 127.0.0.1 is reachable by every local user, and the
 * harness ships bash + filesystem tools, so that port is remote code execution
 * as us.
 *
 * The fix: run dsh inside a private network namespace (`unshare -rn`), where
 * its TCP port is invisible to the rest of the host, and cross the namespace
 * boundary over UNIX sockets — which are filesystem objects, so `chmod 600`
 * is real access control, unlike a loopback port.
 *
 *   unix-listen <sock> <host> <port>   listen on <sock>, forward to TCP host:port
 *   tcp-listen  <host> <port> <sock>   listen on TCP host:port, forward to <sock>
 */

import net from 'node:net'
import fs from 'node:fs'

const [mode, ...rest] = process.argv.slice(2)

/** Pipe two sockets together and tear both down on any end or error. */
function couple(a, b) {
  const end = () => { a.destroy(); b.destroy() }
  a.on('error', end)
  b.on('error', end)
  a.pipe(b)
  b.pipe(a)
}

if (mode === 'unix-listen') {
  const [sockPath, host, port] = rest
  fs.rmSync(sockPath, { force: true })
  const server = net.createServer((client) => {
    couple(client, net.connect({ host, port: Number(port) }))
  })
  server.listen(sockPath, () => {
    // 0600: the socket is the access boundary, so nobody else may open it.
    fs.chmodSync(sockPath, 0o600)
    console.log(`[bridge] ${sockPath} (0600) -> tcp ${host}:${port}`)
  })
  const cleanup = () => { fs.rmSync(sockPath, { force: true }); process.exit(0) }
  process.on('SIGINT', cleanup)
  process.on('SIGTERM', cleanup)
} else if (mode === 'tcp-listen') {
  const [host, port, sockPath] = rest
  const server = net.createServer((client) => {
    couple(client, net.connect(sockPath))
  })
  server.listen(Number(port), host, () => {
    console.log(`[bridge] tcp ${host}:${port} -> ${sockPath}`)
  })
} else {
  console.error('usage: bridge.mjs unix-listen <sock> <host> <port>')
  console.error('       bridge.mjs tcp-listen <host> <port> <sock>')
  process.exit(2)
}
