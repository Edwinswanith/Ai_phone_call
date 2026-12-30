/** Hospital time is IST (UTC+05:30, no daylight saving), whatever zone this computer uses. */
const IST_OFFSET = 330 * 60_000

const inIst = (time: number) => new Date(time + IST_OFFSET).toISOString()
const utc = (date: string) => new Date(date + 'T00:00:00Z')

export const istDate = (value: string | number) => inIst(new Date(value).getTime()).slice(0, 10)
export const istToday = () => istDate(Date.now())

/** Minutes after midnight in IST. */
export const istMinutes = (value: string | number) => clockMinutes(inIst(new Date(value).getTime()).slice(11, 16))

export function clockMinutes(clock: string) {
  const [hours, minutes] = clock.split(':').map(Number)
  return hours * 60 + minutes
}

export const isDate = (value: string | null): value is string =>
  value !== null && /^\d{4}-\d{2}-\d{2}$/.test(value) && !Number.isNaN(utc(value).getTime()) &&
  utc(value).toISOString().startsWith(value)

export function addDays(date: string, days: number) {
  const next = utc(date)
  next.setUTCDate(next.getUTCDate() + days)
  return next.toISOString().slice(0, 10)
}

/** Monday is 0, matching the backend's working hours. */
export const weekday = (date: string) => (utc(date).getUTCDay() + 6) % 7
export const weekOf = (date: string) => Array.from({ length: 7 }, (_, index) => addDays(date, index - weekday(date)))
export const WEEKDAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

const formatter = (options: Intl.DateTimeFormatOptions) => {
  const format = new Intl.DateTimeFormat('en-GB', { ...options, timeZone: 'UTC' })
  return (date: string) => format.format(utc(date))
}
export const longDate = formatter({ weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' })
export const mediumDate = formatter({ weekday: 'short', day: 'numeric', month: 'short' })
/** Today, Tomorrow or Yesterday where it applies. */
export function dayLabel(date: string, short = false) {
  const today = istToday()
  if (date === today) return 'Today'
  if (date === addDays(today, 1)) return 'Tomorrow'
  if (date === addDays(today, -1)) return 'Yesterday'
  return short ? mediumDate(date) : longDate(date)
}

export function clockLabel(minutes: number) {
  const hour = Math.floor(minutes / 60)
  return `${hour % 12 || 12}:${String(minutes % 60).padStart(2, '0')} ${hour < 12 ? 'AM' : 'PM'}`
}
export function durationLabel(seconds: number) {
  const whole = Math.round(seconds)
  return whole < 60 ? `${whole} sec` : `${Math.floor(whole / 60)} min ${whole % 60} sec`
}
export const timeLabel = (value: string | number) => clockLabel(istMinutes(value))
/** Date and time together. Takes an ISO time or milliseconds. */
export const momentLabel = (value: string | number) => `${mediumDate(istDate(value))}, ${timeLabel(value)}`
