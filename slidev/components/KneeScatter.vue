<script setup lang="ts">
// Fidelity (x) vs TSTR macro-F1 (y), one point per guidance scale; the knee slide (S28c).
import { computed } from 'vue'
import { get, scale } from '../utils/data'

const props = defineProps<{ k: string }>()
const pts = computed(() => get<{ w: string, x: number, y: number, us?: boolean }[]>(props.k))
const W = 520, H = 320, m = { l: 52, r: 24, t: 16, b: 46 }
const X = scale(78, 93, m.l, W - m.r)
const Y = scale(0.6, 0.8, H - m.b, m.t)
</script>

<template>
  <svg :viewBox="`0 0 ${W} ${H}`" class="chart" role="img" aria-label="TSTR macro-F1 against fidelity">
    <rect :x="m.l" :y="m.t" :width="X(86.2) - m.l" :height="H - m.t - m.b" class="c-zone-good" />
    <text :x="m.l + 8" :y="H - m.b - 10" class="c-zone-label">almost free</text>
    <rect :x="X(88.9)" :y="m.t" :width="W - m.r - X(88.9)" :height="H - m.t - m.b" class="c-zone-bad" />
    <text :x="W - m.r - 8" :y="m.t + 16" text-anchor="end" class="c-zone-label bad">≈0.04 F1 per point</text>
    <g v-for="t in [80, 83, 86, 89, 92]" :key="`x${t}`">
      <line :x1="X(t)" :x2="X(t)" :y1="m.t" :y2="H - m.b" class="c-grid" />
      <text :x="X(t)" :y="H - m.b + 15" text-anchor="middle" class="c-tick">{{ t }}%</text>
    </g>
    <g v-for="t in [0.6, 0.65, 0.7, 0.75, 0.8]" :key="`y${t}`">
      <line :x1="m.l" :x2="W - m.r" :y1="Y(t)" :y2="Y(t)" class="c-grid" />
      <text :x="m.l - 6" :y="Y(t) + 3.5" text-anchor="end" class="c-tick">{{ t.toFixed(2) }}</text>
    </g>
    <text :x="(m.l + W - m.r) / 2" :y="H - 8" text-anchor="middle" class="c-tick">per-sample fidelity, all 54 tissues →</text>
    <text :transform="`translate(13 ${(m.t + H - m.b) / 2}) rotate(-90)`" text-anchor="middle" class="c-tick">TSTR macro-F1 →</text>
    <polyline :points="pts.map(p => `${X(p.x)},${Y(p.y)}`).join(' ')" class="c-line" style="--c: var(--c-accent)" />
    <g v-for="(p, i) in pts" :key="p.w">
      <circle :cx="X(p.x)" :cy="Y(p.y)" :r="p.us ? 7 : 5" class="c-dot" :class="p.us && 'filled'" style="--c: var(--c-accent)" />
      <text :x="X(p.x) + (i >= 4 ? -11 : 11)" :y="Y(p.y) + 4" :text-anchor="i >= 4 ? 'end' : 'start'"
            class="c-label" :class="p.us && 'strong'">w={{ p.w }}</text>
    </g>
  </svg>
</template>
