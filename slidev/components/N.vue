<script setup lang="ts">
// Inline number from talk.json: <N k="S23.stats.0.v" />
import { get } from '../utils/data'
const props = defineProps<{ k: string }>()
</script>

<template><span class="num-inline">{{ get(props.k) }}</span></template>
