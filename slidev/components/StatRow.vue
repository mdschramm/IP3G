<script setup lang="ts">
// Row of big-number tiles: <StatRow k="S28b.stats" />  (array of {v, l, tone?})
import { computed } from 'vue'
import { get } from '../utils/data'
const props = defineProps<{ k: string, cols?: number, small?: boolean }>()
const items = computed(() => get<{ v: string, l: string, tone?: string }[]>(props.k))
</script>

<template>
  <div class="stat-row" :style="{ gridTemplateColumns: `repeat(${cols ?? items.length}, minmax(0, 1fr))` }">
    <div v-for="(s, i) in items" :key="i" class="stat" :class="[s.tone && `tone-${s.tone}`, small && 'small']">
      <div class="stat-v" v-html="s.v" />
      <div class="stat-l" v-html="s.l" />
    </div>
  </div>
</template>
