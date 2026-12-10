<script setup lang="ts">
// S36: each attribute's TSTR gap moving from the Viñas split to the leak-free donor split.
import { computed } from 'vue'
import { get, scale } from '../utils/data'

const props = defineProps<{ k: string, field: 'cnn' | 'mlp', title: string, min?: number }>()
const rows = computed(() => get<any[]>(props.k))
const W = 340, rowH = 30, lw = 74, m = { t: 34, r: 20 }
const H = computed(() => m.t + rows.value.length * rowH + 22)
const X = computed(() => scale(props.min ?? -0.14, 0, lw, W - m.r))
const ticks = computed(() => [props.min ?? -0.14, (props.min ?? -0.14) / 2, 0])
</script>

<template>
  <svg :viewBox="`0 0 ${W} ${H}`" class="chart" role="img" :aria-label="title">
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
        <path d="M0 0 L10 5 L0 10 z" style="fill: var(--c-ink)" />
      </marker>
    </defs>
    <text x="0" y="14" class="c-title">{{ title }}</text>
    <text :x="W - m.r" y="28" text-anchor="end" class="c-tick">○ Viñas split → ● donor split</text>
    <g v-for="t in ticks" :key="t">
      <line :x1="X(t)" :x2="X(t)" :y1="m.t" :y2="H - 18" class="c-grid" />
      <text :x="X(t)" :y="H - 4" text-anchor="middle" class="c-tick">{{ t === 0 ? '0' : t.toFixed(2).replace('-', '−') }}</text>
    </g>
    <g v-for="(r, i) in rows" :key="r.a" :transform="`translate(0, ${m.t + i * rowH + 15})`">
      <text :x="lw - 10" y="4" text-anchor="end" class="c-label" :class="r.us && 'strong'">{{ r.a }}</text>
      <line :x1="X(r[field][0])" :x2="X(r[field][1])" y1="0" y2="0" class="c-arrow"
            :marker-end="Math.abs(X(r[field][0]) - X(r[field][1])) > 6 ? 'url(#arrow)' : undefined" />
      <circle :cx="X(r[field][0])" cy="0" r="4.5" class="c-dot" style="--c: var(--c-muted)" />
      <circle :cx="X(r[field][1])" cy="0" r="4.5" class="c-dot filled" :style="{ '--c': r.us ? 'var(--c-accent)' : 'var(--c-ink-2)' }" />
    </g>
  </svg>
</template>
