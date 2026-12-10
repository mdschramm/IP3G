<script setup lang="ts">
// Every class as one thin column, sorted high → low; brain / fine-tuned classes coloured.
// k: a {className: fidelity%} map. hl: keys of class-name arrays to highlight (tone per key).
import { computed } from 'vue'
import { get, scale, tone } from '../utils/data'

const props = defineProps<{ k: string, groups?: { k: string, tone: string, name: string }[], title?: string, annotate?: number }>()
const W = 860, H = 230, m = { l: 34, r: 8, t: 30, b: 6 }
const rows = computed(() => {
  const fid = get<Record<string, number>>(props.k)
  const groupOf = (name: string) => props.groups?.find(g => get<string[]>(g.k).includes(name))
  return Object.entries(fid).map(([name, v]) => ({ name, v, g: groupOf(name) }))
    .sort((a, b) => b.v - a.v || a.name.localeCompare(b.name))
})
const cw = computed(() => (W - m.l - m.r) / rows.value.length)
const Y = scale(0, 100, H - m.b, m.t)
const mean = computed(() => rows.value.reduce((a, r) => a + r.v, 0) / rows.value.length)
const low = computed(() => rows.value.slice(-(props.annotate ?? 0)))
const short = (n: string) => n.replace(/^Brain - /, '').replace(/ \(.*\)$/, '').replace(' adenocarcinoma', '').replace(' carcinoma', '')
</script>

<template>
  <div><svg :viewBox="`0 0 ${W} ${H}`" class="chart" role="img" :aria-label="title ?? 'sorted fidelity'">
    <text :x="m.l" y="14" class="c-title">{{ title }}</text>
    <g :transform="`translate(${W - m.r - 150 * ((groups?.length ?? 0) + 1) + 40}, 4)`">
      <template v-for="(g, i) in groups" :key="g.k">
        <rect :x="i * 150" y="2" width="10" height="10" rx="2" :style="{ fill: tone(g.tone) }" />
        <text :x="i * 150 + 14" y="11" class="c-tick">{{ g.name }}</text>
      </template>
      <rect :x="(groups?.length ?? 0) * 150" y="2" width="10" height="10" rx="2" style="fill: var(--c-muted)" />
      <text :x="(groups?.length ?? 0) * 150 + 14" y="11" class="c-tick">other</text>
    </g>
    <g v-for="t in [0, 50, 100]" :key="t">
      <line :x1="m.l" :x2="W - m.r" :y1="Y(t)" :y2="Y(t)" class="c-grid" />
      <text :x="m.l - 6" :y="Y(t) + 3.5" text-anchor="end" class="c-tick">{{ t }}%</text>
    </g>
    <rect v-for="(r, i) in rows" :key="r.name" :x="m.l + i * cw + 1" :y="Y(r.v)" :width="cw - 2"
          :height="Math.max(Y(0) - Y(r.v), 1.5)" rx="1" :style="{ fill: tone(r.g?.tone ?? 'muted') }">
      <title>{{ r.name }}: {{ r.v }}%</title>
    </rect>
    <line :x1="m.l" :x2="W - m.r" :y1="Y(mean)" :y2="Y(mean)" class="c-ref" />
    <text :x="m.l + 6" :y="Y(mean) - 5" class="c-ref-label strong-bg">mean {{ mean.toFixed(1) }}%</text>
  </svg>
  <div v-if="low.length" class="lowest">Lowest: <span v-for="(r, i) in [...low].reverse()" :key="r.name"><b>{{ short(r.name) }}</b> {{ r.v }}%<span v-if="i < low.length - 1"> · </span></span></div>
  </div>
</template>
