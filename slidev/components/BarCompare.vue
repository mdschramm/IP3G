<script setup lang="ts">
// Grouped horizontal bars. Spec: { title, unit, min, max, series: [names], groups: [{label, v: [..]}] }
// First series is "ours" (accent); null values render as "not produced".
import { computed } from 'vue'
import { fmt, get, scale } from '../utils/data'

const props = defineProps<{ k: string, decimals?: number }>()
const s = computed(() => get<any>(props.k))
const W = 640, rowH = 15, gap = 14, labelW = 210, m = { t: 34, r: 56 }
const n = computed(() => s.value.series.length)
const groupH = computed(() => n.value * rowH + gap)
const H = computed(() => m.t + s.value.groups.length * groupH.value + 6)
const X = computed(() => scale(s.value.min, s.value.max, labelW, W - m.r))
const tones = ['accent', 'muted', 'muted-2']
</script>

<template>
  <svg :viewBox="`0 0 ${W} ${H}`" class="chart" role="img" :aria-label="s.title">
    <text x="0" y="14" class="c-title">{{ s.title }}</text>
    <g v-for="(name, j) in s.series" :key="name" :transform="`translate(${W - m.r - (n - j) * 90}, 14)`">
      <rect width="10" height="10" y="-8" :style="{ fill: `var(--c-${tones[j]})` }" rx="2" />
      <text x="14" y="1" class="c-tick">{{ name }}</text>
    </g>
    <g v-for="(g, i) in s.groups" :key="g.label" :transform="`translate(0, ${m.t + i * groupH})`">
      <text :x="labelW - 10" :y="(n * rowH) / 2 + 4" text-anchor="end" class="c-label">{{ g.label }}</text>
      <g v-for="(v, j) in g.v" :key="j">
        <template v-if="v != null">
          <rect :x="labelW" :y="j * rowH + 1" :width="Math.max(X(v) - labelW, 1)" :height="rowH - 3" rx="2"
                :style="{ fill: `var(--c-${tones[j]})` }" />
          <text :x="X(v) + 5" :y="j * rowH + rowH - 4" class="c-val" :class="j === 0 && 'strong'">{{ fmt(v, decimals ?? 1, s.unit) }}</text>
        </template>
        <text v-else :x="labelW + 4" :y="j * rowH + rowH - 4" class="c-val dim">not produced</text>
      </g>
    </g>
  </svg>
</template>
