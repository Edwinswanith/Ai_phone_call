const assert = require('node:assert/strict')
const { readFileSync } = require('node:fs')
const path = require('node:path')
const { test } = require('node:test')
const vm = require('node:vm')

const source = readFileSync(path.join(__dirname, '../public/sana-microphone-worklet.js'), 'utf8')

function capture(sampleRate, hz) {
  const packets = []
  let Processor
  vm.runInNewContext(source, {
    sampleRate,
    AudioWorkletProcessor: class {
      port = { postMessage: packet => packets.push(new Uint8Array(packet)) }
    },
    registerProcessor: (_name, factory) => { Processor = factory },
  })
  const processor = new Processor({ processorOptions: {} })
  for (let start = 0; start < sampleRate; start += 128) {
    const input = Float32Array.from({ length: Math.min(128, sampleRate - start) },
      (_, offset) => Math.sin(2 * Math.PI * hz * (start + offset) / sampleRate) * .8)
    processor.process([[input]])
  }
  assert.ok(packets.length >= 49 && packets.length <= 50)
  assert.ok(packets.every(packet => packet.length === 160))
  const decoded = packets.slice(4, -4).flatMap(packet => Array.from(packet, byte => {
    const value = ~byte & 0xff
    const magnitude = (((value & 15) << 3) + 132) << ((value >> 4) & 7)
    return (value & 128 ? 132 - magnitude : magnitude - 132) / 32768
  }))
  return Math.sqrt(decoded.reduce((sum, sample) => sum + sample * sample, 0) / decoded.length)
}

for (const rate of [44100, 48000, 96000]) {
  test(`filters frequencies above the telephone band at ${rate} Hz`, () => {
    const passband = capture(rate, 1000)
    const outOfBand = capture(rate, 7500)
    assert.ok(passband > .52 && passband < .61, `1 kHz RMS ${passband}`)
    assert.ok(outOfBand < .002, `7.5 kHz RMS ${outOfBand}`)
    console.log(`${rate}→8000 Hz RMS: 1 kHz ${passband.toFixed(5)}, 7.5 kHz ${outOfBand.toFixed(5)}`)
  })
}

test('the diagnostic flushes the same original capture and partial telephone packet exactly once', () => {
  const messages = []
  let Processor
  vm.runInNewContext(source, {
    sampleRate: 8000,
    AudioWorkletProcessor: class { port = { postMessage: message => messages.push(message) } },
    registerProcessor: (_name, factory) => { Processor = factory },
  })
  const processor = new Processor({ processorOptions: { diagnosticSeconds: 1 } })
  const input = Float32Array.from({ length: 171 }, (_, index) => index / 171)
  processor.process([[input]])
  processor.port.onmessage({ data: 'finish' })
  processor.port.onmessage({ data: 'finish' })
  processor.process([[input]])
  assert.deepEqual(messages.map(item => item.type ?? item.byteLength), [160, 'original', 11, 'finished'])
  assert.deepEqual(new Float32Array(messages[1].audio), input)
})

test('the diagnostic enforces the duration cap on original and processed samples', () => {
  const messages = []
  let Processor
  vm.runInNewContext(source, {
    sampleRate: 8000,
    AudioWorkletProcessor: class { port = { postMessage: message => messages.push(message) } },
    registerProcessor: (_name, factory) => { Processor = factory },
  })
  const processor = new Processor({ processorOptions: { diagnosticSeconds: .01 } })
  processor.process([[new Float32Array(128)]])
  assert.deepEqual(messages.map(item => item.type ?? item.byteLength), ['original', 80, 'finished'])
  assert.equal(messages[0].audio.byteLength, 80 * 4)
});
