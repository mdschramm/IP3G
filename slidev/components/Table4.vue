<script setup lang="ts">
// Paper Table 4 tissues ([name, IP3G, WGAN-GP, ours]) in two side-by-side columns.
import { computed } from 'vue'
import { get } from '../utils/data'
const props = defineProps<{ k: string }>()
const rows = computed(() => get<[string, number, number, number][]>(props.k))
const halves = computed(() => [rows.value.slice(0, 15), rows.value.slice(15)])
const d = (r: [string, number, number, number]) => r[3] - r[1]
</script>

<template>
  <div class="grid grid-cols-2 gap-6">
    <table v-for="(h, i) in halves" :key="i" class="dtable dense">
      <thead><tr><th>Tissue</th><th class="n">IP3G</th><th class="n">WGAN-GP</th><th class="n">Ours</th><th class="n">Ours − IP3G</th></tr></thead>
      <tbody>
        <tr v-for="r in h" :key="r[0]">
          <td>{{ r[0] }}</td><td class="n">{{ r[1].toFixed(1) }}</td><td class="n">{{ r[2].toFixed(1) }}</td><td class="n">{{ r[3] }}</td>
          <td class="n" :class="d(r) > 0 ? 'pos' : d(r) < 0 ? 'neg' : ''">{{ d(r) > 0 ? '+' : d(r) < 0 ? '−' : '' }}{{ Math.abs(d(r)).toFixed(1) }}</td>
        </tr>
      </tbody>
    </table>
  </div>
</template>
