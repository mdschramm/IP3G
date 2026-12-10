<script setup lang="ts">
// Multi-series line chart. Spec (talk.json): { title, unit, min, max, decimals?, highlightX?,
//   xLabels?, ref?: {y, band?, label}, series: [{ name, tone, y[], err?[] }] }
// x positions come from `xk` (numeric, e.g. guidance scales) or evenly from spec.xLabels.
import { computed } from 'vue'
import { fmt, get, scale, tone } from '../utils/data'

const props = defineProps<{ k: string, xk?: string, xTitle?: string, height?: number, labelValues?: boolean }>()
const s = computed(() => get<any>(props.k))
const W = 360
const H = computed(() => props.height ?? 260)
const m = { l: 40, r: 64, t: 30, b: 40 }
const xs = computed<number[]>(() => props.xk ? get<number[]>(props.xk) : s.value.xLabels.map((_: any, i: number) => i))
const xl = computed<string[]>(() => s.value.xLabels ?? xs.value.map(String))
const X = computed(() => scale(xs.value[0], xs.value.at(-1)!, m.l, W - m.r))
const Y = computed(() => scale(s.value.min, s.value.max, H.value - m.b, m.t))
const ticks = computed(() => {
  const n = 4, out: number[] = []
  for (let i = 0; i <= n; i++) out.push(s.value.min + (i * (s.value.max - s.value.min)) / n)
  return out
})
const d = (v: number) => fmt(v, s.value.decimals ?? 0, s.value.unit)
const hx = computed(() => s.value.highlightX)
// End-of-line series labels, pushed apart so they never overlap (min 12px).
const endY = computed(() => {
  const ys = s.value.series.map((ser: any, i: number) => ({ i, y: Y.value(ser.y.at(-1)) }))
    .sort((a: any, b: any) => a.y - b.y)
  for (let j = 1; j < ys.length; j++) ys[j].y = Math.max(ys[j].y, ys[j - 1].y + 12)
  const out: number[] = []
  ys.forEach((o: any) => { out[o.i] = o.y })
  return out
})
</script>

<template>
  <svg :viewBox="`0 0 ${W} ${H}`" class="chart" role="img" :aria-label="s.title">
    <text :x="m.l" y="16" class="c-title">{{ s.title }}</text>
    <rect v-if="hx != null" :x="X(hx) - 10" :y="m.t" width="20" :height="H - m.t - m.b" class="c-highlight" />
    <g v-for="t in ticks" :key="t">
      <line :x1="m.l" :x2="W - m.r" :y1="Y(t)" :y2="Y(t)" class="c-grid" />
      <text :x="m.l - 6" :y="Y(t) + 3.5" text-anchor="end" class="c-tick">{{ d(t) }}</text>
    </g>
    <text v-for="(x, i) in xs" :key="x" :x="X(x)" :y="H - m.b + 14" text-anchor="middle" class="c-tick">{{ xl[i] }}</text>
    <text v-if="xTitle" :x="(m.l + W - m.r) / 2" :y="H - 6" text-anchor="middle" class="c-tick">{{ xTitle }}</text>
    <g v-if="s.ref">
      <rect v-if="s.ref.band" :x="m.l" :width="W - m.l - m.r" :y="Y(s.ref.y + s.ref.band)"
            :height="Y(s.ref.y - s.ref.band) - Y(s.ref.y + s.ref.band)" class="c-band" />
      <line :x1="m.l" :x2="W - m.r" :y1="Y(s.ref.y)" :y2="Y(s.ref.y)" class="c-ref" />
      <text :x="W - m.r" :y="Y(s.ref.y) - 5" text-anchor="end" class="c-ref-label">{{ s.ref.label }}</text>
    </g>
    <g v-for="(ser, si) in s.series" :key="ser.name" :style="{ '--c': tone(ser.tone) }">
      <template v-if="ser.err">
        <line v-for="(y, i) in ser.y" :key="`e${i}`" :x1="X(xs[i])" :x2="X(xs[i])"
              :y1="Y(y - ser.err[i])" :y2="Y(y + ser.err[i])" class="c-err" />
      </template>
      <polyline :points="ser.y.map((y: number, i: number) => `${X(xs[i])},${Y(y)}`).join(' ')" class="c-line" />
      <circle v-for="(y, i) in ser.y" :key="i" :cx="X(xs[i])" :cy="Y(y)" r="3.4" class="c-dot">
        <title>{{ ser.name }} · {{ xl[i] }}: {{ d(y) }}</title>
      </circle>
      <template v-if="labelValues">
        <text v-for="(y, i) in ser.y" :key="`v${i}`" :x="X(xs[i])" :y="Y(y) - 8"
              text-anchor="middle" class="c-val">{{ fmt(y, s.decimals ?? 1) }}</text>
      </template>
      <text :x="W - m.r + 6" :y="endY[si] + 4" class="c-series">{{ ser.name }}</text>
    </g>
  </svg>
</template>
