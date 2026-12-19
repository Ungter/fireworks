// Copy repo docs into the web app's public dir so the demo can link to them.
import { copyFileSync, mkdirSync } from 'node:fs'

mkdirSync('web/public/docs', { recursive: true })
for (const f of [
  'proposal-04-certhead.md',
  'rattle-proof-status.md',
  'certified-greedy-report.md',
  'contract.md',
  'prior-work.md',
]) {
  copyFileSync(`docs/${f}`, `web/public/docs/${f}`)
}
