// Vitest loads itself twice, and fails, when a Windows terminal reports the drive as "d:" instead of "D:".
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('.', import.meta.url)).replace(/^[a-z]:/, drive => drive.toUpperCase())
const { status } = spawnSync(process.execPath, [root + 'node_modules/vitest/vitest.mjs', 'run', ...process.argv.slice(2)],
  { cwd: root, stdio: 'inherit' })
process.exit(status ?? 1)
