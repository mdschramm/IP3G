<script setup lang="ts">
// Single-series horizontal bars; handles a negative domain (gaps), drawn from 0.
// Spec: { title, unit?, min, max, decimals?, rows: [{label, v, us?, tone?}] }
import { computed } from 'vue'
import { fmt, get, scale, tone } from '../utils/data'

const props = defineProps<{ k: string, labelW?: number }>()
const s = computed(() => get<any>(props.k))
const W = 640, rowH = 30, m = { t: 30, r: 70 }
const lw = computed(() => props.labelW ?? 250)
const H = computed(() => m.t + s.value.rows.length * rowH + 4)
const X = computed(() => scale(s.value.min, s.value.max, lw.value, W - m.r))
const zero = computed(() => X.value(Math.min(Math.max(0, s.value.min), s.value.max)))
const col = (r: any) => tone(r.us ? 'accent' : r.tone ?? 'muted')
</script>

<template>
  <svg :viewBox="`0 0 ${W} ${H}`" class="chart" role="img" :aria-label="s.title">
    <text x="0" y="14" class="c-title">{{ s.title }}</text>
    <line :x1="zero" :x2="zero" :y1="m.t - 4" :y2="H" class="c-axis" />
    <g v-for="(r, i) in s.rows" :key="r.label" :transform="`translate(0, ${m.t + i * rowH})`">
      <text :x="lw - 10" y="17" text-anchor="end" class="c-label" :class="r.us && 'strong'">{{ r.label }}</text>
      <rect :x="Math.min(zero, X(r.v))" y="5" :width="Math.max(Math.abs(X(r.v) - zero), 2)" height="18" rx="2"
            :style="{ fill: col(r) }" />
      <text :x="r.v < 0 ? zero + 6 : X(r.v) + 6" y="18" text-anchor="start"
            class="c-val" :class="r.us && 'strong'">{{ fmt(r.v, s.decimals ?? 4, s.unit ?? '') }}</text>
    </g>
  </svg>
</template>
