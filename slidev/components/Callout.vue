<script setup lang="ts">
// Short on-slide note. type: expect | caveat | source | todo
defineProps<{ type?: 'expect' | 'caveat' | 'source' | 'todo', title?: string }>()
const labels = { expect: 'Expect', caveat: 'Caveat', source: 'Source', todo: 'Before presenting' }
</script>

<template>
  <div class="callout" :class="`callout-${type ?? 'expect'}`">
    <span class="callout-tag">{{ title ?? labels[type ?? 'expect'] }}</span>
    <div class="callout-body"><slot /></div>
  </div>
</template>
