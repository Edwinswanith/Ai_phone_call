class SanaMicrophoneProcessor extends AudioWorkletProcessor {
  constructor({ processorOptions }) {
    super()
    this.meter = processorOptions?.meter
    this.nativeOnly = processorOptions?.nativeOnly
    this.energy = 0
    this.peak = 0
    this.samples = 0
    this.packet = new Uint8Array(160)
    this.offset = 0
    if (processorOptions?.diagnosticSeconds) {
      this.remaining = Math.round(processorOptions.diagnosticSeconds * sampleRate)
      this.original = new Float32Array(2048)
      this.originalOffset = 0
      this.port.onmessage = ({ data }) => { if (data === 'finish') this.finishDiagnostic() }
    }
    if (!this.nativeOnly && sampleRate > 8000) {
      // Low-pass at 3.2 kHz before sampling at 8 kHz. Fractional phases retain
      // continuous timing at 44.1 kHz as well as integer multiples of 8 kHz.
      const taps = Math.max(63, Math.ceil(sampleRate / 380) | 1)
      this.history = new Float64Array(taps)
      this.cursor = 0
      this.inputSamples = 0
      this.outputAt = taps - 1
      const cutoff = 3200 / sampleRate
      const phases = 32
      this.filters = Array.from({ length: phases + 1 }, (_, phase) => {
        const weights = Float64Array.from({ length: taps }, (_, i) => {
          const x = i - (taps - 1) / 2 - phase / phases
          const sinc = x === 0 ? 2 * cutoff : Math.sin(2 * Math.PI * cutoff * x) / (Math.PI * x)
          const angle = 2 * Math.PI * i / (taps - 1)
          return sinc * (.42 - .5 * Math.cos(angle) + .08 * Math.cos(2 * angle))
        })
        const gain = weights.reduce((total, weight) => total + weight, 0)
        return weights.map(weight => weight / gain)
      })
    }
  }

  encode(sample) {
    const pcm = Math.round(Math.max(-1, Math.min(1, sample)) * 32767)
    const sign = pcm < 0 ? 0x80 : 0
    const biased = Math.min(Math.abs(pcm), 32635) + 132
    let exponent = 7
    while (exponent > 0 && (biased & (0x80 << exponent)) === 0) exponent--
    const mantissa = (biased >> (exponent + 3)) & 0x0f
    return ~(sign | (exponent << 4) | mantissa) & 0xff
  }

  process(inputs) {
    if (this.diagnosticDone) return true
    for (const value of inputs[0]?.[0] ?? []) {
      if (this.original) {
        this.original[this.originalOffset++] = value
        if (this.originalOffset === this.original.length) this.sendOriginal()
      }
      if (this.meter) {
        this.energy += value * value
        this.peak = Math.max(this.peak, Math.abs(value))
        if (++this.samples >= sampleRate / 10) {
          this.port.postMessage({ rms: Math.sqrt(this.energy / this.samples), peak: this.peak })
          this.samples = this.energy = this.peak = 0
        }
      }
      if (this.nativeOnly) continue
      this.capture(value)
      if (this.original && --this.remaining === 0) {
        this.finishDiagnostic()
        break
      }
    }
    return true
  }

  sendOriginal() {
    if (!this.originalOffset) return
    const audio = this.original.slice(0, this.originalOffset).buffer
    this.port.postMessage({ type: 'original', audio }, [audio])
    this.originalOffset = 0
  }

  finishDiagnostic() {
    if (this.diagnosticDone) return
    this.diagnosticDone = true
    this.sendOriginal()
    if (this.offset) {
      const audio = this.packet.slice(0, this.offset).buffer
      this.port.postMessage(audio, [audio])
    }
    this.port.postMessage({ type: 'finished' })
  }

  capture(value) {
    if (this.history) {
      this.history[this.cursor] = value
      const index = this.inputSamples++
      const newest = this.cursor
      this.cursor = (newest + 1) % this.history.length
      if (index < this.outputAt) return
      const phase = Math.round((index - this.outputAt) * (this.filters.length - 1))
      const weights = this.filters[phase]
      this.outputAt += sampleRate / 8000
      value = 0
      for (let i = 0, cursor = newest; i < weights.length; i++) {
        value += this.history[cursor] * weights[i]
        if (--cursor < 0) cursor = weights.length - 1
      }
    }
    this.packet[this.offset++] = this.encode(value)
    if (this.offset === this.packet.length) {
      this.port.postMessage(this.packet.buffer, [this.packet.buffer])
      this.packet = new Uint8Array(160)
      this.offset = 0
    }
  }
}

registerProcessor('sana-microphone', SanaMicrophoneProcessor)
