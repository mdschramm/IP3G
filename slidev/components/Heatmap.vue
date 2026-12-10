<script setup lang="ts">
// Grouped heatmap table. Spec: { cols: [...], groups: [{ name, rows: [[label, ...values]] }] }
// or a flat { cols, rows }. Values are % (0–100) unless `max` says otherwise; delta column optional.
import { computed } from 'vue'
import { get } from '../utils/data'

const props = defineProps<{ k: string, max?: number, decimals?: number, delta?: boolean, colPrefix?: string, dense?: boolean, only?: string }>()
const s = computed(() => get<any>(props.k))
const groups = computed(() => {
  const all = s.value.groups ?? [{ name: '', rows: s.value.rows }]
  return props.only ? props.only.split(',').map(i => all[Number(i)]) : all
})
const mx = computed(() => props.max ?? 100)
const bg = (v: number) => `color-mix(in srgb, var(--c-accent) ${Math.round(Math.min(Math.max(v / mx.value, 0), 1) * 88)}%, var(--c-surface))`
const ink = (v: number) => (v / mx.value > 0.55 ? 'var(--c-surface)' : 'var(--c-ink)')
const f = (v: number) => (props.decimals ? v.toFixed(props.decimals) : String(v))
const dl = (r: any[]) => r.at(-1) - r[1]
</script>

<template>
  <table class="heatmap" :class="dense && 'dense'">
    <thead>
      <tr>
        <th />
        <th v-for="c in s.cols" :key="c" class="hm-h">{{ colPrefix ?? '' }}{{ c }}</th>
        <th v-if="delta" class="hm-h">Δ</th>
      </tr>
    </thead>
    <tbody>
      <template v-for="g in groups" :key="g.name">
        <tr v-if="g.name"><td :colspan="s.cols.length + 2" class="hm-group">{{ g.name }}</td></tr>
        <tr v-for="r in g.rows" :key="r[0]">
          <td class="hm-label">{{ r[0] }}</td>
          <td v-for="(v, i) in r.slice(1)" :key="i" class="hm-cell" :style="{ background: bg(v), color: ink(v) }">{{ f(v) }}</td>
          <td v-if="delta" class="hm-delta" :class="dl(r) >= 0 ? 'pos' : 'neg'">{{ dl(r) >= 0 ? '+' : '−' }}{{ Math.abs(dl(r)) }}</td>
        </tr>
      </template>
    </tbody>
  </table>
</template>
