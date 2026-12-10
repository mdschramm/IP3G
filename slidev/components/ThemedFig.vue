<script setup lang="ts">
// Image with a dark-slide variant: pass the path without extension; expects <src>.png and <src>_dark.png.
defineProps<{ src: string, imgStyle?: string }>()
</script>

<template>
  <span class="themed-fig">
    <img :src="`${src}.png`" class="fig only-light" :style="imgStyle" />
    <img :src="`${src}_dark.png`" class="fig only-dark" :style="imgStyle" />
  </span>
</template>
