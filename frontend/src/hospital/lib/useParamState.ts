import { useSearchParams } from 'react-router'

/** Page filters live in the URL. An empty value removes the filter. */
export function useParamState() {
  const [params, setParams] = useSearchParams()
  const update = (changes: Record<string, string>, options?: { replace?: boolean }) => setParams(previous => {
    const next = new URLSearchParams(previous)
    for (const [key, value] of Object.entries(changes)) {
      if (value) next.set(key, value)
      else next.delete(key)
    }
    return next
  }, options)
  return [params, update] as const
}
