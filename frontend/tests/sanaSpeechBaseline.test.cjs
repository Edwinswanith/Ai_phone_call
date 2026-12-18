const assert = require('node:assert/strict')
const path = require('node:path')
const { before, test } = require('node:test')

let compareWords, decodeTelephone, finalTranscript
before(async () => {
  const { createServer } = await import('vite')
  const root = path.join(__dirname, '..')
  const server = await createServer({ root, configFile: false,
    cacheDir: path.join(root, 'node_modules/.vite-speech-tests'),
    optimizeDeps: { noDiscovery: true, include: [] },
    resolve: { alias: { '@': path.join(root, 'src') } },
    server: { middlewareMode: true, ws: false, watch: null },
  })
  try {
    ({ compareWords, decodeTelephone, finalTranscript } = await server.ssrLoadModule('/src/lib/sanaSpeechBaseline.ts'))
  } finally {
    await server.close()
  }
})

test('the reference score detects missing beginning and ending words', () => {
  const result = compareWords('Actually, yes, I am available now.', 'Yes, I am available.')
  assert.deepEqual(Array.from(result.missing), ['Actually', 'now'])
  assert.ok(result.firstMissing && result.lastMissing)
  assert.equal(result.rate, 100 * 2 / 6)
  assert.equal(compareWords('I have three years.', 'I have 3 years.').rate, 0)
  assert.equal(compareWords('', 'Raw provider text'), null)
})

test('the joined final keeps the provider text and ignores interim and empty results', () => {
  assert.equal(finalTranscript([
    { text: 'Second?!', start_ms: 90, is_final: true },
    { text: 'INTERIM', start_ms: 0, is_final: false },
    { text: 'rAw!?', start_ms: 0, is_final: true },
    { text: '', start_ms: 100, is_final: true },
  ]), 'rAw!? Second?!')
})

test('telephone preview decodes known G.711 codewords to little-endian PCM', () => {
  const pcm = new DataView(decodeTelephone(Uint8Array.from([0xce, 0x4e, 0x80, 0, 0xff])))
  assert.deepEqual(Array.from({ length: 5 }, (_, i) => pcm.getInt16(i * 2, true)), [988, -988, 32124, -32124, 0])
})
