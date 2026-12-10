<script setup lang="ts">
// S11: the metric ladder, bottom rung first. Each rung is read against the ones below it.
const rungs = [
  { n: 'Encoding ceiling', q: 'What does the image format lose?', m: 'M3.5 round trip', ceil: true },
  { n: 'Label ceiling', q: 'How much covariate signal does real data carry?', m: 'M7 ceiling', ceil: true },
  { n: 'Class fidelity', q: 'Does a "kidney" prompt produce kidney?', m: 'CNN · IP3G protocol' },
  { n: 'Distributional fidelity', q: 'Are gene–gene relationships preserved?', m: 'γ S_dist · Viñas §5.2' },
  { n: 'Usefulness', q: 'Can synthetic replace real training data?', m: 'TSTR · Viñas §5.2.2' },
  { n: 'Realism & safety', q: 'Expression-like? Diverse? Memorized?', m: 'decoded stats · NN' },
  { n: 'Counterfactual', q: 'Does flipping one covariate move expression like real data?', m: 'M7 counterfactual' },
]
</script>

<template>
  <div class="ladder">
    <div v-for="r in rungs" :key="r.n" class="rung" :class="r.ceil && 'ceil'">
      <b>{{ r.n }}</b><span>{{ r.q }}</span><span class="m">{{ r.m }}</span>
    </div>
  </div>
</template>
