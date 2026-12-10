<script setup lang="ts">
// Table from a talk.json array of objects.
// cols: "key:Label" pairs separated by "|"; prefix label with ">" to right-align (numeric).
// Rows with `us: true` are emphasised.
import { computed } from 'vue'
import { get } from '../utils/data'
const props = defineProps<{ k: string, cols: string, dense?: boolean }>()
const rows = computed(() => get<Record<string, any>[]>(props.k))
const spec = computed(() => props.cols.split('|').map((c) => {
  const [key, raw] = c.split(':')
  const num = raw.startsWith('>')
  return { key: key.trim(), label: (num ? raw.slice(1) : raw).trim(), num }
}))
</script>

<template>
  <table class="dtable" :class="dense && 'dense'">
    <thead><tr><th v-for="c in spec" :key="c.key" :class="c.num && 'n'">{{ c.label }}</th></tr></thead>
    <tbody>
      <tr v-for="(r, i) in rows" :key="i" :class="r.us && 'us'">
        <td v-for="c in spec" :key="c.key" :class="c.num && 'n'">{{ r[c.key] }}</td>
      </tr>
    </tbody>
  </table>
</template>
