// Every number on screen comes from data/talk.json; components resolve a dotted key into it.
import talk from '../data/talk.json'

export function get<T = any>(path: string): T {
  const v = path.split('.').reduce<any>((o, k) => (o == null ? o : o[k]), talk)
  if (v === undefined)
    throw new Error(`talk.json has no key "${path}"`)
  return v as T
}

// Semantic tones map to CSS variables defined in style.css.
export const tone = (t?: string) => `var(--c-${t ?? 'accent'})`

export function fmt(v: number | null | undefined, decimals = 1, unit = '') {
  if (v == null)
    return '—'
  const s = Math.abs(v) < 1e-12 ? (0).toFixed(decimals) : v.toFixed(decimals)
  return (v < 0 ? s.replace('-', '−') : s) + unit
}

// Linear scale helper.
export const scale = (d0: number, d1: number, r0: number, r1: number) =>
  (v: number) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0)
