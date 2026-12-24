type Marker = 'playback_started' | 'playback_voiced' | 'playback_finished' | 'playback_failed'

export function streamMiraAudio(context: AudioContext, report: (marker: Marker) => void) {
  const sources = new Set<AudioBufferSourceNode>()
  let cursor = 0
  let voiced = false
  let started = false
  let closed = false

  function schedule(buffer: AudioBuffer, at: number, done?: () => void) {
    const source = context.createBufferSource()
    source.buffer = buffer
    source.connect(context.destination)
    sources.add(source)
    source.onended = () => {
      sources.delete(source)
      source.disconnect()
      if (!closed) done?.()
    }
    source.start(at)
  }

  const marker = (at: number, event: Marker) =>
    schedule(context.createBuffer(1, 1, 8000), at, () => report(event))

  return {
    packet(encoded: string) {
      if (closed) return
      const bytes = atob(encoded)
      if (bytes.length % 2 || !bytes.length || bytes.length > 3200 || cursor - context.currentTime > 28) {
        report('playback_failed')
        this.cancel()
        return
      }
      const buffer = context.createBuffer(1, bytes.length / 2, 8000)
      const channel = buffer.getChannelData(0)
      for (let index = 0; index < channel.length; index++) {
        const sample = bytes.charCodeAt(index * 2) | (bytes.charCodeAt(index * 2 + 1) << 8)
        channel[index] = (sample & 32768 ? sample - 65536 : sample) / 32768
      }
      const at = Math.max(cursor, context.currentTime + .025)
      if (!started) {
        started = true
        marker(at, 'playback_started')
      }
      if (!voiced) {
        const onset = channel.findIndex(sample => Math.abs(sample) >= .018)
        if (onset >= 0) {
          voiced = true
          marker(at + Math.max(2, onset) / 8000, 'playback_voiced')
        }
      }
      schedule(buffer, at)
      cursor = at + buffer.duration
    },
    finish() {
      if (closed) return
      if (!started || !voiced) {
        report('playback_failed')
        this.cancel()
        return
      }
      marker(Math.max(context.currentTime, cursor), 'playback_finished')
    },
    cancel() {
      closed = true
      for (const source of sources) {
        source.onended = null
        source.stop()
        source.disconnect()
      }
      sources.clear()
    },
  }
}
